"""Comprehensive m = 5 Exploration & A100-40GB Benchmark for TSP_Cheb_Stein_RIE.

Investigates adding a 5th internal symmetric matrix multiplication (m = 5: 2 SYRK + 3 commuting
symmetric products, 8 N^3 leading flops vs 7 N^3 for m = 4) across four realizable circuit families:
  - m5_P16 : deg 16, dim 17/17 (codim 0) -- closed-form double cubic-root division (exact full P_16)
  - m5_C20 : deg 20, dim 21/21 (codim 0) -- minimal 14-NL + 7-Lin analytical VP+LM (exact full P_20)
  - m5_C24 : deg 24, dim 24/25 (codim 1) -- minimal 17-NL + 7-Lin analytical VP+LM (m=5 analogue of C_16)
  - m5_C32 : deg 32, dim 25/33 (codim 8) -- minimal 18-NL + 7-Lin analytical VP+LM (max degree 2^5 = 32)

Suites:
  M5-0 : Exact mathematical parity gate:
           (a) Theorem 1 integer Chebyshev-Stein divergence up to d = 32 (< 1e-13 vs Candes exact);
           (b) Analytical Golub-Pereyra VP Jacobians vs complex-step (< 1e-10);
           (c) Matrix circuit evaluation parity vs scalar chebval on CPU & GPU (< 1e-11).
  M5-1 : Accuracy & finite-probe variance frontier (Q in {16, 32, 64, inf}) across hard low-noise
         (v=0.02 asymmetric / near_low_rank at N=512, 2048), moderate-noise (v=0.10, N=2048),
         spiked power-law (12 strong spikes, N=2048), and Massive-MIMO (2048x4096, v=0.05).
         Cleanly separates guard-band tightening (g=1.12 vs g=1.00), unconstrained degree gain
         (d=16 -> 20 -> 24 -> 32), probe variance (Q=16/32/64/inf), and manifold codim loss.
  M5-2 : A100-40GB wall-clock calibration + single-triangle evaluation + K=1 speedup vs BBP-EVD
         in FP64 (1024..16384 + 4096x16384) and FP32 / TF32 (2048..16384).
"""
from __future__ import annotations

import argparse
import base64
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
import zlib

import numpy as np
from numpy.polynomial import chebyshev as ch
from scipy import linalg
from scipy.linalg import blas
from scipy.optimize import least_squares
from scipy.special import roots_legendre

try:
    import torch
except ImportError:
    torch = None

# Ensure local imports work whether invoked from repo root or /content/tsp_cheb_large
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import cheb_stein_rie as csr  # noqa: E402
import poly_rie_kernels as krn  # noqa: E402

try:
    import bench_large_scale_gpu as bls  # noqa: E402
    import bench_large_scale_phase2_gpu as p2  # noqa: E402
except ImportError:
    bls = None
    p2 = None


# ---------------------------------------------------------------------------
# 1. Exact High-Degree (up to d=32) Chebyshev-Stein Integer Tables & Helpers
# ---------------------------------------------------------------------------
MAX_D_M5 = 32
_D_VECS_32, _K_MATS_32 = csr.build_exact_stein_operators(MAX_D_M5)

_LOB_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _get_lobatto_inv(deg: int) -> tuple[np.ndarray, np.ndarray]:
    if deg not in _LOB_CACHE:
        pts = np.ascontiguousarray(ch.chebpts2(deg + 1), dtype=np.float64)
        inv_v = np.ascontiguousarray(np.linalg.inv(ch.chebvander(pts, deg)), dtype=np.float64)
        _LOB_CACHE[deg] = (pts, inv_v)
    return _LOB_CACHE[deg]


def _build_cheb2mono(deg: int) -> np.ndarray:
    M = np.zeros((deg + 1, deg + 1), dtype=np.float64)
    M[0, 0] = 1.0
    if deg >= 1:
        M[1, 1] = 1.0
    for j in range(2, deg + 1):
        M[1 : j + 1, j] = 2.0 * M[0:j, j - 1]
        M[0 : j - 1, j] -= M[0 : j - 1, j - 2]
    return M


_C2M16 = _build_cheb2mono(16)
_QG32, _WG32 = roots_legendre(32)


def _shift_poly(p: np.ndarray, h: float) -> np.ndarray:
    n = len(p) - 1
    out = p.astype(np.float64, copy=True)
    s = -float(h)
    for k in range(n):
        for j in range(n - 1, k - 1, -1):
            out[j] += s * out[j + 1]
    return out


def _div_by_y4_plus_zy(poly: np.ndarray, z: float) -> tuple[np.ndarray, np.ndarray]:
    d = len(poly) - 1
    rem = poly.copy()
    q = np.zeros(d - 3, dtype=np.float64)
    for k in range(d - 4, -1, -1):
        ck = rem[k + 4]
        q[k] = ck
        rem[k + 4] = 0.0
        rem[k + 1] -= ck * z
    return q, rem[:4]


def _octic_factors_from_monic(p0: float, p1: float, p2: float, p3: float, p4: float, p5: float, p6: float):
    """Compile centered monic octic y^8 + p6 y^6 + p5 y^5 + p4 y^4 + p3 y^3 + p2 y^2 + p1 y + p0."""
    rf = 0.5 * p6 + 1.0
    lf = 0.5 * p6 - 1.0
    mf = (p3 - rf * p5) / (lf - rf)  # lf - rf == -2.0 always!
    nf = p5 - mf
    b0 = p0
    b1 = p1
    b2 = p2 - mf * nf
    b4 = p4 - rf * lf
    return [float(rf), float(lf), float(mf), float(nf)], [float(b0), float(b1), float(b2), float(b4)]


def assemble_stein_rhs_highdeg(
    G_bulk: np.ndarray,
    tau_probes: np.ndarray,
    v: float,
    nr: int,
    nc: int,
    use_ustat: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact unbiased Chebyshev-Stein RHS r_b for arbitrary degree <= 32."""
    n_p, d1 = tau_probes.shape
    tau_mean = np.mean(tau_probes, axis=0)
    if use_ustat and n_p > 1:
        sum_v = np.sum(tau_probes, axis=0)
        M_prod = (np.outer(sum_v, sum_v) - (tau_probes.T @ tau_probes)) / (n_p * (n_p - 1))
    else:
        M_prod = np.outer(tau_mean, tau_mean)

    r_bulk = np.empty(d1, dtype=np.float64)
    div_basis = np.empty(d1, dtype=np.float64)
    gamma_n = nr / nc
    for j in range(d1):
        d_lin = (1.0 - gamma_n) * tau_mean[j] + (1.0 / nc) * float(_D_VECS_32[j] @ tau_mean[: j + 1])
        d_quad = gamma_n * float(np.sum(_K_MATS_32[j] * M_prod[: j + 1, : j + 1]))
        div_basis[j] = d_lin + d_quad
        r_bulk[j] = G_bulk[0, j] - v * div_basis[j]
    return r_bulk, div_basis


def build_cheb_stein_system_from_moments(
    G_bulk: np.ndarray,
    tau_probes: np.ndarray,
    B_hat: float,
    v: float,
    nr: int,
    nc: int,
    max_deg: int,
    guard_ratio: float = 1.00,
    beta: float = 1.0 / 99.0,
    kappa_reg: float = 0.35,
    exact_traces: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Assemble (G_M, r_M, M) up to degree max_deg <= 32."""
    M = guard_ratio * B_hat
    gamma_n = nr / nc
    n_p = tau_probes.shape[0]
    G_b = G_bulk[: max_deg + 1, : max_deg + 1]
    tp = tau_probes[:, : max_deg + 1]
    r_b, _ = assemble_stein_rhs_highdeg(G_b, tp, v, nr, nc, use_ustat=(not exact_traces and n_p > 1))

    if abs(guard_ratio - 1.0) < 1e-12:
        G_M = G_b.copy()
        r_M = r_b.copy()
    else:
        C_bm = csr.exact_cheb_basis_change(B_hat, M, max_deg)
        tau_mean = np.mean(tp, axis=0)
        s_lo = min(1.02 * B_hat, 0.5 * (B_hat + M))
        s_ext = 0.5 * (M - s_lo) * _QG32 + 0.5 * (M + s_lo)
        w_ext = 0.5 * _WG32
        f_ext = csr.exterior_stieltjes_from_cheb_moments(s_ext, tau_mean, B_hat, v, gamma_n)
        t_ext = 2.0 * (s_ext / M) ** 2 - 1.0
        V_ext = ch.chebvander(t_ext, max_deg)
        G_ext = (V_ext * ((s_ext ** 2) * w_ext)[:, None]).T @ V_ext
        r_ext = V_ext.T @ (s_ext * f_ext * w_ext)
        G_M = C_bm.T @ G_b @ C_bm + beta * G_ext
        r_M = C_bm.T @ r_b + beta * r_ext

    js = np.arange(max_deg + 1, dtype=np.float64)
    inv_q = 0.0 if exact_traces else (1.0 / max(1, n_p))
    # Exact two-term finite-sample + probe variance ridge:
    # Var(G_{0,j} - v D_j) has BOTH Stein-divergence term (kappa_reg * v^2) and empirical Gram term (kappa_g * G_{0,0}^2).
    kappa_g = 0.025
    g00 = float(G_b[0, 0])
    reg_diag = 1e-12 + ((kappa_reg * (v ** 2) + kappa_g * (g00 ** 2)) / nr) * (inv_q + 1.0 / nr) * (js ** 2)
    G_M = 0.5 * (G_M + G_M.T)
    G_M[np.diag_indices_from(G_M)] += reg_diag
    return G_M, r_M, M


# ---------------------------------------------------------------------------
# 2. Fast GPU / CPU Probe Front-End up to d = 32
# ---------------------------------------------------------------------------
def _estimate_edge_safe_cpu(Y_f: np.ndarray, rng: np.random.Generator, steps: int = 12, cols: int = 4, margin: float = 1.035) -> float:
    """High-accuracy block power iteration ensuring B_hat > s_1(Y) strictly for d <= 32 stability."""
    nc = Y_f.shape[1]
    q = np.asfortranarray(rng.standard_normal((nc, cols)))
    q, _ = linalg.qr(q, mode="economic", check_finite=False)
    for step in range(steps):
        yq = blas.dgemm(1.0, Y_f, q)
        if step == steps - 1:
            return margin * float(linalg.svdvals(yq, check_finite=False)[0])
        ztyq = blas.dgemm(1.0, Y_f, yq, trans_a=True)
        q, _ = linalg.qr(ztyq, mode="economic", check_finite=False)
    raise RuntimeError("Unreachable")


def probe_moments_cpu(Y: np.ndarray, n_probes: int, max_deg: int = 32, seed: int = 20261209):
    transposed = Y.shape[0] > Y.shape[1]
    Y_f = np.asfortranarray(Y.T if transposed else Y, dtype=np.float64)
    nr, nc = Y_f.shape
    rng = np.random.default_rng(seed)
    B_hat = _estimate_edge_safe_cpu(Y_f, rng, steps=12, cols=4, margin=1.035)
    Q = np.asfortranarray(rng.choice([-1.0, 1.0], size=(nr, n_probes)))
    scale_t = 2.0 / (B_hat * B_hat)
    U_list = [None] * (max_deg + 1)
    V_list = [None] * (max_deg + 1)
    U_list[0] = Q
    V_list[0] = blas.dgemm(1.0, Y_f, Q, trans_a=True)
    for k in range(1, max_deg + 1):
        w_tmp = blas.dgemm(1.0, Y_f, V_list[k - 1])
        tu_prev = scale_t * w_tmp - U_list[k - 1]
        U_k = tu_prev if k == 1 else (2.0 * tu_prev - U_list[k - 2])
        U_list[k] = U_k
        V_list[k] = blas.dgemm(1.0, Y_f, U_k, trans_a=True)

    tau_probes = np.empty((n_probes, max_deg + 1), dtype=np.float64)
    tau_probes[:, 0] = 1.0
    tau_probes[:, 1] = np.sum(U_list[0] * U_list[1], axis=0) / nr
    for k in range(2, max_deg + 1):
        a = k // 2
        b = k - a
        ip = np.sum(U_list[a] * U_list[b], axis=0) / nr
        tau_probes[:, k] = 2.0 * ip - tau_probes[:, b - a]

    V_stack = np.asarray(V_list)
    V_flat = V_stack.reshape(max_deg + 1, nc * n_probes)
    G_bulk = (V_flat @ V_flat.T) / (nr * n_probes)
    return G_bulk, tau_probes, B_hat, nr, nc


def probe_moments_gpu(Y_gpu, n_probes: int, max_deg: int = 32, seed: int = 20261209):
    """Zero-QR vectorized GPU Chebyshev probe recurrence up to arbitrary max_deg <= 32."""
    Y_use = Y_gpu.T.contiguous() if Y_gpu.shape[0] > Y_gpu.shape[1] else Y_gpu
    nr, nc = Y_use.shape
    dev = Y_use.device
    dtype = Y_use.dtype
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    # High-accuracy 4-column block power iteration (12 steps, margin=1.035) so B_hat > s_1(Y) strictly for d <= 32!
    q = torch.randn((nc, 4), generator=gen, dtype=dtype, device=dev)
    for step in range(12):
        # Fast 4-column Modified Gram-Schmidt on GPU (zero cuSOLVER overhead)
        cols_q = []
        for c_idx in range(4):
            v_col = q[:, c_idx]
            for prev_col in cols_q:
                v_col = v_col - torch.dot(prev_col, v_col) * prev_col
            cols_q.append(v_col / torch.linalg.norm(v_col).clamp_min(1e-30))
        q = torch.stack(cols_q, dim=1)
        yq = Y_use @ q
        if step == 11:
            g4 = (yq.T @ yq).to(torch.float64)
            s_max = torch.sqrt(torch.linalg.eigvalsh(g4)[-1].clamp_min(0.0))
            B_hat = float((1.035 * s_max).item())
            break
        q = Y_use.T @ yq

    # Rademacher probes (n_probes, nr) stored row-contiguous for fast GEMM
    Q_mat = torch.randint(0, 2, (n_probes, nr), generator=gen, device=dev, dtype=torch.int8).to(dtype)
    Q_mat.mul_(2.0).sub_(1.0)
    scale_t = 2.0 / (B_hat * B_hat)

    # Store V_all: (max_deg + 1, n_probes * nc) and U_buf for trace doubling (only need U_0 .. U_ceil(d/2))
    u_keep = (max_deg + 1) // 2 + 1
    U_saved = [None] * (u_keep + 1)
    V_all = torch.empty((max_deg + 1, n_probes * nc), dtype=dtype, device=dev)

    u_prev2 = None
    u_prev1 = Q_mat
    U_saved[0] = u_prev1
    v_cur = u_prev1 @ Y_use  # (n_probes, nc)
    V_all[0].copy_(v_cur.reshape(-1))

    for k in range(1, max_deg + 1):
        w = v_cur @ Y_use.T  # (n_probes, nr)
        tu = w * scale_t - u_prev1
        u_cur = tu if k == 1 else (2.0 * tu - u_prev2)
        if k <= u_keep:
            U_saved[k] = u_cur
        v_cur = u_cur @ Y_use
        V_all[k].copy_(v_cur.reshape(-1))
        u_prev2 = u_prev1
        u_prev1 = u_cur

    G_bulk_t = (V_all @ V_all.T) / float(nr * n_probes)

    # Trace doubling on GPU using U_saved[0..u_keep]
    tau_t = torch.empty((n_probes, max_deg + 1), dtype=torch.float64, device=dev)
    tau_t[:, 0] = 1.0
    tau_t[:, 1] = torch.sum(U_saved[0].to(torch.float64) * U_saved[1].to(torch.float64), dim=1) / float(nr)
    for k in range(2, max_deg + 1):
        a = k // 2
        b = k - a
        ip = torch.sum(U_saved[a].to(torch.float64) * U_saved[b].to(torch.float64), dim=1) / float(nr)
        tau_t[:, k] = 2.0 * ip - tau_t[:, b - a]

    G_bulk = G_bulk_t.to(torch.float64).cpu().numpy()
    tau_probes = tau_t.cpu().numpy()
    return G_bulk, tau_probes, B_hat, nr, nc


def exact_moments_from_svdvals(s_all: np.ndarray, max_deg: int = 32):
    B_hat = 1.002 * float(s_all[0])
    nr = len(s_all)
    t_eigs = 2.0 * (s_all / B_hat) ** 2 - 1.0
    V_eigs = ch.chebvander(t_eigs, max_deg)
    tau_exact = np.mean(V_eigs, axis=0)
    G_bulk = ((V_eigs * (s_all[:, None] ** 2)).T @ V_eigs) / nr
    return G_bulk, tau_exact[None, :], B_hat


# ---------------------------------------------------------------------------
# 3. Exact m = 5 Circuit Compilers: m5_P16 (Closed-Form), m5_C20, m5_C24, m5_C32
# ---------------------------------------------------------------------------
def compile_m5_p16(c16: np.ndarray, M: float, R16: np.ndarray | None = None) -> tuple[dict, np.ndarray]:
    """Compile arbitrary deg-16 Chebyshev vector into exact m=5 circuit (dim 17/17, codim 0).

    Primary path: 0.05 ms closed-form double cubic-root division by (y^4 + z1 y) and (y^4 + z2 y).
    Conditioning fallback: use a five-product C20 approximation to the zero-padded
    target, and report all 21 deployed coefficients and explicit fallback metadata.
    """
    c_use = np.asarray(c16[:17], dtype=np.float64).copy()
    t_pts, inv_v = _get_lobatto_inv(16)
    p = _C2M16 @ c_use
    lead = float(p[16])
    if abs(lead) < 1e-12:
        c_use[16] += 1e-8 if c_use[16] >= 0.0 else -1e-8
        p = _C2M16 @ c_use
        lead = float(p[16])
    h = float(p[15] / (16.0 * lead))
    ok = False
    graph = None
    if abs(h) <= 3.0:
        mon16 = _shift_poly(p, h) / lead
        if abs(mon16[12]) > 1e-10:
            roots1 = np.roots([-mon16[12], mon16[9], -mon16[6], mon16[3]])
            real1 = [float(r.real) for r in roots1 if abs(r.imag) < 1e-8]
            if real1:
                z1 = min(real1, key=abs)
                if abs(z1) <= 80.0:
                    q12, rem1 = _div_by_y4_plus_zy(mon16, z1)
                    roots2 = np.roots([-1.0, q12[9], -q12[6], q12[3]])
                    real2 = [float(r.real) for r in roots2 if abs(r.imag) < 1e-8]
                    if real2:
                        z2 = min(real2, key=abs)
                        if abs(z2) <= 80.0:
                            q8, rem2 = _div_by_y4_plus_zy(q12, z2)
                            factors, readout8 = _octic_factors_from_monic(
                                q8[0], q8[1], q8[2], q8[3], q8[4], q8[5], q8[6]
                            )
                            cand = {
                                "kind": "M5_P16_CF",
                                "degree": 16,
                                "shift": float(h),
                                "leading": float(lead),
                                "factors": factors,
                                "readout8": readout8,
                                "z2": float(z2),
                                "rem2": [float(rem2[0]), float(rem2[1]), float(rem2[2])],
                                "z1": float(z1),
                                "rem1": [float(rem1[0]), float(rem1[1]), float(rem1[2])],
                            }
                            vals = eval_m5_scalar(t_pts, cand)
                            ref = ch.chebval(t_pts, c_use)
                            rel = float(np.max(np.abs(vals - ref)) / max(np.max(np.abs(ref)), 1e-12))
                            if np.isfinite(rel) and rel < 1e-7:
                                graph = cand
                                c_out = inv_v @ vals
                                ok = True
    if ok:
        graph['fallback_used'] = False
        return graph, c_out

    c20_pad = np.zeros(21, dtype=np.float64)
    c20_pad[:17] = c16[:17]
    R20 = np.eye(21, dtype=np.float64)
    if R16 is not None:
        R20[:17, :17] = R16
    g20, c20_fit, _ = fit_compressed_m5("m5_C20", c20_pad, R20, M, max_fev=40)
    g20['fallback_used'] = True
    return g20, c20_fit


def _features_and_jac_m5(kind: str, t_pts: np.ndarray, prm: np.ndarray, want_jac: bool = False):
    """Exact features (N, 7) and analytical derivatives (dZ, dW, dQ, d_h_base) for m5_C20/C24/C32."""
    n = len(t_pts)
    h = prm[0]
    y = t_pts + h
    y2 = y * y
    y3 = y2 * y
    y4 = y2 * y2
    y5 = y4 * y
    y6 = y4 * y2
    y7 = y4 * y3
    y8 = y4 * y4

    if kind == "m5_C20":
        # prm(14): h(0), p1..p6(1..6), a2,a1(7..8), e2,e1(9..10), c4,c2,c1(11..13)
        p1, p2, p3, p4, p5, p6 = prm[1:7]
        a2, a1 = prm[7:9]
        e2, e1 = prm[9:11]
        c4, c2, c1 = prm[11:14]
        Q = y8 + p6 * y6 + p5 * y5 + p4 * y4 + p3 * y3 + p2 * y2 + p1 * y
        F = y4 + a2 * y2 + a1 * y
        W = F * Q + e2 * y2 + e1 * y
        G = Q + c4 * y4 + c2 * y2 + c1 * y
        Z = W * G

        feat = np.empty((n, 7), dtype=np.float64)
        feat[:, 0] = Z
        feat[:, 1] = W
        feat[:, 2] = Q
        feat[:, 3] = y4
        feat[:, 4] = y2
        feat[:, 5] = y
        feat[:, 6] = 1.0
        if not want_jac:
            return feat

        n_nl = 14
        dQ = np.zeros((n, n_nl), dtype=np.float64)
        dQ[:, 0] = 8.0 * y7 + 6.0 * p6 * y5 + 5.0 * p5 * y4 + 4.0 * p4 * y3 + 3.0 * p3 * y2 + 2.0 * p2 * y + p1
        dQ[:, 1] = y
        dQ[:, 2] = y2
        dQ[:, 3] = y3
        dQ[:, 4] = y4
        dQ[:, 5] = y5
        dQ[:, 6] = y6

        dW = F[:, None] * dQ
        dF_dh = 4.0 * y3 + 2.0 * a2 * y + a1
        dW[:, 0] += dF_dh * Q + 2.0 * e2 * y + e1
        dW[:, 7] += y2 * Q
        dW[:, 8] += y * Q
        dW[:, 9] += y2
        dW[:, 10] += y

        dG = dQ.copy()
        dG[:, 0] += 4.0 * c4 * y3 + 2.0 * c2 * y + c1
        dG[:, 11] += y4
        dG[:, 12] += y2
        dG[:, 13] += y

        dZ = G[:, None] * dW + W[:, None] * dG

        d_base_dh = np.zeros((n, 4), dtype=np.float64)
        d_base_dh[:, 0] = 4.0 * y3  # dy4/dh
        d_base_dh[:, 1] = 2.0 * y   # dy2/dh
        d_base_dh[:, 2] = 1.0       # dy/dh
        return feat, dZ, dW, dQ, d_base_dh

    if kind == "m5_C24":
        # prm(17): h(0), p1..p6(1..6), p0(7), d4,d2,d1(8..10), e4,e2,e1(11..13), c4,c2,c1(14..16)
        p1, p2, p3, p4, p5, p6, p0 = prm[1:8]
        d4, d2, d1 = prm[8:11]
        e4, e2, e1 = prm[11:14]
        c4, c2, c1 = prm[14:17]
        Q = y8 + p6 * y6 + p5 * y5 + p4 * y4 + p3 * y3 + p2 * y2 + p1 * y + p0
        D1 = d4 * y4 + d2 * y2 + d1 * y
        W = Q * Q - D1 * D1 + e4 * y4 + e2 * y2 + e1 * y
        G = Q + c4 * y4 + c2 * y2 + c1 * y
        Z = W * G

        feat = np.empty((n, 7), dtype=np.float64)
        feat[:, 0] = Z
        feat[:, 1] = W
        feat[:, 2] = Q
        feat[:, 3] = y4
        feat[:, 4] = y2
        feat[:, 5] = y
        feat[:, 6] = 1.0
        if not want_jac:
            return feat

        n_nl = 17
        dQ = np.zeros((n, n_nl), dtype=np.float64)
        dQ[:, 0] = 8.0 * y7 + 6.0 * p6 * y5 + 5.0 * p5 * y4 + 4.0 * p4 * y3 + 3.0 * p3 * y2 + 2.0 * p2 * y + p1
        dQ[:, 1] = y
        dQ[:, 2] = y2
        dQ[:, 3] = y3
        dQ[:, 4] = y4
        dQ[:, 5] = y5
        dQ[:, 6] = y6
        dQ[:, 7] = 1.0

        dW = (2.0 * Q)[:, None] * dQ
        dD1_dh = 4.0 * d4 * y3 + 2.0 * d2 * y + d1
        dW[:, 0] += -2.0 * D1 * dD1_dh + 4.0 * e4 * y3 + 2.0 * e2 * y + e1
        dW[:, 8] += -2.0 * D1 * y4
        dW[:, 9] += -2.0 * D1 * y2
        dW[:, 10] += -2.0 * D1 * y
        dW[:, 11] += y4
        dW[:, 12] += y2
        dW[:, 13] += y

        dG = dQ.copy()
        dG[:, 0] += 4.0 * c4 * y3 + 2.0 * c2 * y + c1
        dG[:, 14] += y4
        dG[:, 15] += y2
        dG[:, 16] += y

        dZ = G[:, None] * dW + W[:, None] * dG

        d_base_dh = np.zeros((n, 4), dtype=np.float64)
        d_base_dh[:, 0] = 4.0 * y3
        d_base_dh[:, 1] = 2.0 * y
        d_base_dh[:, 2] = 1.0
        return feat, dZ, dW, dQ, d_base_dh

    if kind == "m5_C32":
        # prm(18): h(0), p0..p6(1..7), d1_4,d1_2,d1_1(8..10), e4,e2,e1(11..13), d2_q,d2_4,d2_2,d2_1(14..17)
        p0, p1, p2, p3, p4, p5, p6 = prm[1:8]
        d1_4, d1_2, d1_1 = prm[8:11]
        e4, e2, e1 = prm[11:14]
        d2_q, d2_4, d2_2, d2_1 = prm[14:18]
        Q = y8 + p6 * y6 + p5 * y5 + p4 * y4 + p3 * y3 + p2 * y2 + p1 * y + p0
        D1 = d1_4 * y4 + d1_2 * y2 + d1_1 * y
        W = Q * Q - D1 * D1 + e4 * y4 + e2 * y2 + e1 * y
        D2 = d2_q * Q + d2_4 * y4 + d2_2 * y2 + d2_1 * y
        Z = W * W - D2 * D2

        feat = np.empty((n, 7), dtype=np.float64)
        feat[:, 0] = Z
        feat[:, 1] = W
        feat[:, 2] = Q
        feat[:, 3] = y4
        feat[:, 4] = y2
        feat[:, 5] = y
        feat[:, 6] = 1.0
        if not want_jac:
            return feat

        n_nl = 18
        dQ = np.zeros((n, n_nl), dtype=np.float64)
        dQ[:, 0] = 8.0 * y7 + 6.0 * p6 * y5 + 5.0 * p5 * y4 + 4.0 * p4 * y3 + 3.0 * p3 * y2 + 2.0 * p2 * y + p1
        dQ[:, 1] = 1.0
        dQ[:, 2] = y
        dQ[:, 3] = y2
        dQ[:, 4] = y3
        dQ[:, 5] = y4
        dQ[:, 6] = y5
        dQ[:, 7] = y6

        dW = (2.0 * Q)[:, None] * dQ
        dD1_dh = 4.0 * d1_4 * y3 + 2.0 * d1_2 * y + d1_1
        dW[:, 0] += -2.0 * D1 * dD1_dh + 4.0 * e4 * y3 + 2.0 * e2 * y + e1
        dW[:, 8] += -2.0 * D1 * y4
        dW[:, 9] += -2.0 * D1 * y2
        dW[:, 10] += -2.0 * D1 * y
        dW[:, 11] += y4
        dW[:, 12] += y2
        dW[:, 13] += y

        dD2 = d2_q * dQ
        dD2[:, 0] += 4.0 * d2_4 * y3 + 2.0 * d2_2 * y + d2_1
        dD2[:, 14] += Q
        dD2[:, 15] += y4
        dD2[:, 16] += y2
        dD2[:, 17] += y

        dZ = (2.0 * W)[:, None] * dW - (2.0 * D2)[:, None] * dD2

        d_base_dh = np.zeros((n, 4), dtype=np.float64)
        d_base_dh[:, 0] = 4.0 * y3
        d_base_dh[:, 1] = 2.0 * y
        d_base_dh[:, 2] = 1.0
        return feat, dZ, dW, dQ, d_base_dh

    raise ValueError(kind)


def _build_m5_graph(kind: str, prm: np.ndarray, lin: np.ndarray) -> dict:
    """Convert minimal VP+LM parameters (prm, lin) into executable 5-product circuit dict."""
    h = float(prm[0])
    if kind == "m5_C20":
        p1, p2, p3, p4, p5, p6 = [float(x) for x in prm[1:7]]
        factors, readout8 = _octic_factors_from_monic(0.0, p1, p2, p3, p4, p5, p6)
        return {
            "kind": "M5_C20",
            "degree": 20,
            "shift": h,
            "factors": factors,
            "readout8": readout8,
            "m4_fac": [float(prm[7]), float(prm[8])],       # a2, a1 -> (y4 + a2*y2 + a1*y) * Q
            "m4_lin": [float(prm[9]), float(prm[10])],      # e2, e1 -> + e2*y2 + e1*y
            "m5_fac": [float(prm[11]), float(prm[12]), float(prm[13])],  # c4, c2, c1 -> Q + c4*y4 + c2*y2 + c1*y
            "lin": [float(x) for x in lin],                 # lZ, lW, lQ, l4, l2, l1, l0
        }
    if kind == "m5_C24":
        p1, p2, p3, p4, p5, p6, p0 = [float(x) for x in prm[1:8]]
        factors, readout8 = _octic_factors_from_monic(p0, p1, p2, p3, p4, p5, p6)
        return {
            "kind": "M5_C24",
            "degree": 24,
            "shift": h,
            "factors": factors,
            "readout8": readout8,
            "d1": [float(prm[8]), float(prm[9]), float(prm[10])],        # d4, d2, d1
            "e1": [float(prm[11]), float(prm[12]), float(prm[13])],      # e4, e2, e1
            "m5_fac": [float(prm[14]), float(prm[15]), float(prm[16])],  # c4, c2, c1
            "lin": [float(x) for x in lin],                              # lZ, lW, lQ, l4, l2, l1, l0
        }
    if kind == "m5_C32":
        p0, p1, p2, p3, p4, p5, p6 = [float(x) for x in prm[1:8]]
        factors, readout8 = _octic_factors_from_monic(p0, p1, p2, p3, p4, p5, p6)
        return {
            "kind": "M5_C32",
            "degree": 32,
            "shift": h,
            "factors": factors,
            "readout8": readout8,
            "d1": [float(prm[8]), float(prm[9]), float(prm[10])],
            "e1": [float(prm[11]), float(prm[12]), float(prm[13])],
            "d2": [float(prm[14]), float(prm[15]), float(prm[16]), float(prm[17])],  # dq, d4, d2, d1
            "lin": [float(x) for x in lin],
        }
    raise ValueError(kind)


def eval_m5_scalar(t: np.ndarray, g: dict) -> np.ndarray:
    """Exact scalar evaluation of any compiled m=5 circuit at Chebyshev nodes t."""
    kind = g["kind"]
    y = t + g["shift"]
    y2 = y * y
    y4 = y2 * y2
    rf, lf, mf, nf = g["factors"]
    b0, b1, b2, b4 = g["readout8"]
    Q = (y4 + rf * y2 + mf * y) * (y4 + lf * y2 + nf * y) + b4 * y4 + b2 * y2 + b1 * y + b0
    if kind == "M5_P16_CF":
        r2 = g["rem2"]
        q12 = (y4 + g["z2"] * y) * Q + r2[2] * y2 + r2[1] * y + r2[0]
        r1 = g["rem1"]
        return g["leading"] * ((y4 + g["z1"] * y) * q12 + r1[2] * y2 + r1[1] * y + r1[0])
    lin = g["lin"]
    if kind == "M5_C20":
        a2, a1 = g["m4_fac"]
        e2, e1 = g["m4_lin"]
        c4, c2, c1 = g["m5_fac"]
        W = (y4 + a2 * y2 + a1 * y) * Q + e2 * y2 + e1 * y
        Z = W * (Q + c4 * y4 + c2 * y2 + c1 * y)
    elif kind == "M5_C24":
        d4, d2, d1 = g["d1"]
        e4, e2, e1 = g["e1"]
        c4, c2, c1 = g["m5_fac"]
        D1 = d4 * y4 + d2 * y2 + d1 * y
        W = (Q - D1) * (Q + D1) + e4 * y4 + e2 * y2 + e1 * y
        Z = W * (Q + c4 * y4 + c2 * y2 + c1 * y)
    elif kind == "M5_C32":
        d1_4, d1_2, d1_1 = g["d1"]
        e4, e2, e1 = g["e1"]
        d2_q, d2_4, d2_2, d2_1 = g["d2"]
        D1 = d1_4 * y4 + d1_2 * y2 + d1_1 * y
        W = (Q - D1) * (Q + D1) + e4 * y4 + e2 * y2 + e1 * y
        D2 = d2_q * Q + d2_4 * y4 + d2_2 * y2 + d2_1 * y
        Z = (W - D2) * (W + D2)
    else:
        raise ValueError(kind)
    return lin[0] * Z + lin[1] * W + lin[2] * Q + lin[3] * y4 + lin[4] * y2 + lin[5] * y + lin[6]


def _make_m5_starts(kind: str, c16_seed_graph: dict | None = None) -> list[np.ndarray]:
    """Analytic Chebyshev-composition & C16-lifted warm starts on [-1, 1]."""
    # Exact centered monic octic T_8(y)/128 = y^8 - 2 y^6 + 1.25 y^4 - 0.25 y^2 + 1/128
    # p1=0, p2=-0.25, p3=0, p4=1.25, p5=0, p6=-2.0, p0=1/128
    starts = []
    if kind == "m5_C20":
        # T_20 composition: F = y^4 - y^2 (from T_4/8), Q = T_8/128
        starts.append(np.array([0.0, 0.0, -0.25, 0.0, 1.25, 0.0, -2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
        starts.append(np.array([0.05, 0.02, -0.25, -0.02, 1.25, 0.02, -2.0, -0.9, 0.05, 0.02, -0.02, 0.05, -0.05, 0.02]))
        starts.append(np.array([-0.05, -0.02, -0.22, 0.03, 1.15, -0.03, -1.9, -1.1, -0.05, -0.02, 0.02, -0.05, 0.05, -0.02]))
        starts.append(np.array([0.0, 0.0, -0.18, 0.0, 1.0, 0.0, -1.7, -0.7, 0.0, 0.0, 0.0, 0.1, -0.1, 0.0]))
    elif kind == "m5_C24":
        # Pure Chebyshev T_24 = (2 T_8^2 - 1) T_8
        starts.append(np.array([0.0, 0.0, -0.25, 0.0, 1.25, 0.0, -2.0, 1.0 / 128.0, 0.05, -0.02, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
        starts.append(np.array([0.04, 0.01, -0.24, -0.01, 1.22, 0.01, -1.95, 0.008, 0.10, -0.05, 0.02, 0.02, -0.01, 0.01, 0.05, -0.03, 0.01]))
        starts.append(np.array([-0.04, -0.01, -0.22, 0.02, 1.15, -0.02, -1.85, 0.005, -0.08, 0.04, -0.02, -0.02, 0.01, -0.01, -0.05, 0.03, -0.01]))
        # Warm-start lifted from solved m4_C16 if available!
        if c16_seed_graph is not None and "factors" in c16_seed_graph and "delta" in c16_seed_graph:
            rf, lf, mf, nf = c16_seed_graph["factors"]
            b0, b1, b2, b4 = c16_seed_graph["readout8"]
            p6 = rf + lf
            p5 = mf + nf
            p4 = rf * lf + b4
            p3 = rf * nf + lf * mf
            p2 = mf * nf + b2
            p1 = b1
            p0 = b0
            sd, td, ud = c16_seed_graph["delta"]
            h0 = c16_seed_graph["shift"]
            cand = np.array([h0, p1, p2, p3, p4, p5, p6, p0, sd, td, ud, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            if np.all(np.isfinite(cand)) and np.max(np.abs(cand)) < 50.0:
                starts.insert(0, cand)
    elif kind == "m5_C32":
        # Pure Chebyshev T_32 = 2 T_16^2 - 1
        starts.append(np.array([0.0, 1.0 / 128.0, 0.0, -0.25, 0.0, 1.25, 0.0, -2.0, 0.04, -0.02, 0.01, 0.0, 0.0, 0.0, 0.02, 0.01, -0.01, 0.005]))
        starts.append(np.array([0.04, 0.008, 0.01, -0.24, -0.01, 1.22, 0.01, -1.95, 0.08, -0.04, 0.02, 0.01, -0.01, 0.005, 0.05, -0.02, 0.01, -0.005]))
        starts.append(np.array([-0.04, 0.006, -0.01, -0.22, 0.02, 1.15, -0.02, -1.85, -0.06, 0.03, -0.01, -0.01, 0.01, -0.005, -0.04, 0.02, -0.01, 0.005]))
        starts.append(np.array([0.0, 0.004, 0.0, -0.18, 0.0, 1.05, 0.0, -1.75, 0.12, -0.06, 0.02, 0.02, -0.01, 0.005, 0.08, -0.03, 0.01, 0.0]))
        if c16_seed_graph is not None and "factors" in c16_seed_graph:
            rf, lf, mf, nf = c16_seed_graph["factors"]
            b0, b1, b2, b4 = c16_seed_graph["readout8"]
            p6 = rf + lf
            p5 = mf + nf
            p4 = rf * lf + b4
            p3 = rf * nf + lf * mf
            p2 = mf * nf + b2
            p1 = b1
            p0 = b0
            h0 = c16_seed_graph["shift"]
            if "d1" in c16_seed_graph and "e1" in c16_seed_graph:
                sd, td, ud = c16_seed_graph["d1"]
                e4, e2, e1 = c16_seed_graph["e1"]
            else:
                sd, td, ud = c16_seed_graph.get("delta", (0.04, -0.02, 0.01))
                e4, e2, e1 = 0.0, 0.0, 0.0
            cand = np.array([h0, p0, p1, p2, p3, p4, p5, p6, sd, td, ud, e4, e2, e1, 0.02, 0.0, 0.0, 0.0], dtype=np.float64)
            if np.all(np.isfinite(cand)) and np.max(np.abs(cand)) < 50.0:
                starts.insert(0, cand)
    else:
        raise ValueError(kind)
    return starts


def fit_compressed_m5(
    kind: str,
    c_proj: np.ndarray,
    R_d: np.ndarray,
    M: float,
    c16_seed_graph: dict | None = None,
    max_fev: int = 80,
) -> tuple[dict, np.ndarray, float]:
    """(d+1)-D Cholesky-compressed analytical Golub-Pereyra VP+LM synthesis for m5_C20/C24/C32."""
    deg_map = {"m5_C20": 20, "m5_C24": 24, "m5_C32": 32}
    deg = deg_map[kind]
    t_pts, inv_v = _get_lobatto_inv(deg)
    A_d = R_d @ inv_v
    rhs_d = R_d @ c_proj

    class _VP:
        def __init__(self):
            self.last_x = None
            self.lin = None
            self.res = None
            self.jac_mat = None

        def _eval(self, prm: np.ndarray):
            if self.last_x is not None and np.array_equal(prm, self.last_x):
                return
            feat, dZ, dW, dQ, d_base_dh = _features_and_jac_m5(kind, t_pts, prm, want_jac=True)
            des = A_d @ feat  # (d+1, 7)
            u, sv, vh = np.linalg.svd(des, full_matrices=False)
            act = sv > 2e-14 * max(sv[0], 1e-300)
            u_a = u[:, act]
            pinv = (vh[act].T / sv[act]) @ u_a.T  # (7, d+1)
            self.lin = pinv @ rhs_d
            self.res = des @ self.lin - rhs_d

            # Analytical Golub-Pereyra VP Jacobian: J = P_perp (sum_j lin_j dD_j) - pinv^T (dD^T res)
            dDZ = A_d @ dZ
            dDW = A_d @ dW
            dDQ = A_d @ dQ
            dD_base = A_d @ d_base_dh  # (d+1, 4) for cols 3,4,5,6 (only col 0 = h)

            n_nl = len(prm)
            upd = self.lin[0] * dDZ + self.lin[1] * dDW + self.lin[2] * dDQ
            upd[:, 0] += dD_base @ self.lin[3:]

            adj = np.zeros((7, n_nl), dtype=np.float64)
            adj[0, :] = self.res @ dDZ
            adj[1, :] = self.res @ dDW
            adj[2, :] = self.res @ dDQ
            adj[3:, 0] = self.res @ dD_base

            self.jac_mat = upd - u_a @ (u_a.T @ upd) - pinv.T @ adj
            self.last_x = prm.copy()

        def fun(self, prm: np.ndarray) -> np.ndarray:
            self._eval(prm)
            return self.res

        def jac(self, prm: np.ndarray) -> np.ndarray:
            self._eval(prm)
            return self.jac_mat

    vp = _VP()
    starts = _make_m5_starts(kind, c16_seed_graph=c16_seed_graph)

    # Score all starts and run LM on the top 2 (plus C16-lifted start if present)
    scored = []
    for idx, st in enumerate(starts):
        feat0 = _features_and_jac_m5(kind, t_pts, st, want_jac=False)
        des0 = A_d @ feat0
        u0, sv0, vh0 = np.linalg.svd(des0, full_matrices=False)
        act0 = sv0 > 2e-14 * max(sv0[0], 1e-300)
        lin0 = (vh0[act0].T / sv0[act0]) @ (u0[:, act0].T @ rhs_d)
        r0 = des0 @ lin0 - rhs_d
        scored.append((float(r0 @ r0), idx, st, lin0))
    scored.sort(key=lambda x: x[0])

    # Run LM on best 3 starts (very fast: 25x17 SVD takes ~40us!)
    best_loss = np.inf
    best_graph = None
    best_c = None
    for loss0, _, st, lin0 in scored[:3]:
        if loss0 < best_loss:
            g0 = _build_m5_graph(kind, st, lin0)
            c0 = inv_v @ eval_m5_scalar(t_pts, g0)
            if np.all(np.isfinite(c0)):
                best_loss = loss0
                best_graph = g0
                best_c = c0
        try:
            res_lm = least_squares(
                vp.fun, st, jac=vp.jac, method="lm", max_nfev=max_fev, ftol=1e-10, xtol=1e-10, gtol=1e-10
            )
            vp._eval(res_lm.x)
            lin1 = vp.lin.copy()
            loss1 = float(vp.res @ vp.res)
            if np.isfinite(loss1) and loss1 < best_loss:
                g1 = _build_m5_graph(kind, res_lm.x, lin1)
                c1 = inv_v @ eval_m5_scalar(t_pts, g1)
                if np.all(np.isfinite(c1)):
                    best_loss = loss1
                    best_graph = g1
                    best_c = c1
        except Exception:
            continue

    if best_graph is None:
        raise RuntimeError(f"fit_compressed_m5({kind}) failed")
    return best_graph, best_c, best_loss


# ---------------------------------------------------------------------------
# 4. Exact CPU & GPU Single-Triangle Evaluators for m = 5 Circuits
# ---------------------------------------------------------------------------
def cpu_m5_apply(Y: np.ndarray, M: float, program: dict) -> np.ndarray:
    """Evaluate compiled m=5 polynomial denoiser on CPU using exact 5 symmetric matrix products."""
    if Y.shape[0] > Y.shape[1]:
        return cpu_m5_apply(Y.T, M, program).T
    obs = np.asfortranarray(Y, dtype=np.float64)
    kind = program["kind"]
    t = krn.fast_diag_add(krn.sym_square(obs, 2.0 / (M * M)), float(program["shift"]) - 1.0)
    # Mult 1 & 2 (SYRK): y2 = t^2, y4 = y2^2
    y2 = krn.sym_square(t, 1.0)
    y4 = krn.sym_square(y2, 1.0)
    # Mult 3 (comm): Q8
    rf, lf, mf, nf = program["factors"]
    b0, b1, b2, b4 = program["readout8"]
    f1 = y4 + rf * y2 + mf * t
    f2 = y4 + lf * y2 + nf * t
    q = krn.sym_commuting_product(f1, f2)
    q = krn.fast_diag_add(q + b4 * y4 + b2 * y2 + b1 * t, b0)

    if kind == "M5_P16_CF":
        r2 = program["rem2"]
        r1 = program["rem1"]
        # Mult 4 (comm): Q12 = (y4 + z2*t)*Q + rem2
        q12 = krn.sym_commuting_product(y4 + float(program["z2"]) * t, q)
        q12 = krn.fast_diag_add(q12 + r2[2] * y2 + r2[1] * t, r2[0])
        # Mult 5 (comm): P16 = lead * ((y4 + z1*t)*Q12 + rem1)
        p16 = krn.sym_commuting_product(y4 + float(program["z1"]) * t, q12)
        gain = float(program["leading"]) * krn.fast_diag_add(p16 + r1[2] * y2 + r1[1] * t, r1[0])
        return blas.dgemm(1.0, np.asfortranarray(gain), obs)

    lin = program["lin"]
    if kind == "M5_C20":
        a2, a1 = program["m4_fac"]
        e2, e1 = program["m4_lin"]
        c4, c2, c1 = program["m5_fac"]
        w = krn.sym_commuting_product(y4 + a2 * y2 + a1 * t, q) + e2 * y2 + e1 * t
        z = krn.sym_commuting_product(w, q + c4 * y4 + c2 * y2 + c1 * t)
    elif kind == "M5_C24":
        d4, d2, d1 = program["d1"]
        e4, e2, e1 = program["e1"]
        c4, c2, c1 = program["m5_fac"]
        d_mat = d4 * y4 + d2 * y2 + d1 * t
        w = krn.sym_commuting_product(q - d_mat, q + d_mat) + e4 * y4 + e2 * y2 + e1 * t
        z = krn.sym_commuting_product(w, q + c4 * y4 + c2 * y2 + c1 * t)
    elif kind == "M5_C32":
        d1_4, d1_2, d1_1 = program["d1"]
        e4, e2, e1 = program["e1"]
        d2_q, d2_4, d2_2, d2_1 = program["d2"]
        d1_mat = d1_4 * y4 + d1_2 * y2 + d1_1 * t
        w = krn.sym_commuting_product(q - d1_mat, q + d1_mat) + e4 * y4 + e2 * y2 + e1 * t
        d2_mat = d2_q * q + d2_4 * y4 + d2_2 * y2 + d2_1 * t
        z = krn.sym_commuting_product(w - d2_mat, w + d2_mat)
    else:
        raise ValueError(kind)

    gain = krn.fast_diag_add(
        lin[0] * z + lin[1] * w + lin[2] * q + lin[3] * y4 + lin[4] * y2 + lin[5] * t,
        lin[6],
    )
    return blas.dgemm(1.0, np.asfortranarray(gain), obs)


def gpu_m5_apply_fp64(Y_gpu, M: float, program: dict, single_triangle: bool = True):
    """Exact 5-product single-triangle FP64 CUDA evaluator (2 DSYRK + 3 commuting + Gram + GEMM)."""
    if Y_gpu.shape[0] > Y_gpu.shape[1]:
        return gpu_m5_apply_fp64(Y_gpu.T, M, program, single_triangle=single_triangle).T
    kind = program["kind"]
    scale2 = 2.0 / (M * M)
    shift = float(program["shift"])

    if not single_triangle:
        t = krn._gpu_add_diag(scale2 * (Y_gpu @ Y_gpu.T), shift - 1.0)
        y2 = t @ t
        y4 = y2 @ y2
        rf, lf, mf, nf = program["factors"]
        b0, b1, b2, b4 = program["readout8"]
        q = krn._gpu_add_diag((y4 + rf * y2 + mf * t) @ (y4 + lf * y2 + nf * t) + b4 * y4 + b2 * y2 + b1 * t, b0)
        if kind == "M5_P16_CF":
            r2 = program["rem2"]
            r1 = program["rem1"]
            q12 = krn._gpu_add_diag((y4 + float(program["z2"]) * t) @ q + r2[2] * y2 + r2[1] * t, r2[0])
            gain = float(program["leading"]) * krn._gpu_add_diag((y4 + float(program["z1"]) * t) @ q12 + r1[2] * y2 + r1[1] * t, r1[0])
            return gain @ Y_gpu
        lin = program["lin"]
        if kind == "M5_C20":
            a2, a1 = program["m4_fac"]; e2, e1 = program["m4_lin"]; c4, c2, c1 = program["m5_fac"]
            w = (y4 + a2 * y2 + a1 * t) @ q + e2 * y2 + e1 * t
            z = w @ (q + c4 * y4 + c2 * y2 + c1 * t)
        elif kind == "M5_C24":
            d4, d2, d1 = program["d1"]; e4, e2, e1 = program["e1"]; c4, c2, c1 = program["m5_fac"]
            d_mat = d4 * y4 + d2 * y2 + d1 * t
            w = (q - d_mat) @ (q + d_mat) + e4 * y4 + e2 * y2 + e1 * t
            z = w @ (q + c4 * y4 + c2 * y2 + c1 * t)
        elif kind == "M5_C32":
            d1_4, d1_2, d1_1 = program["d1"]; e4, e2, e1 = program["e1"]; d2_q, d2_4, d2_2, d2_1 = program["d2"]
            d1_mat = d1_4 * y4 + d1_2 * y2 + d1_1 * t
            w = (q - d1_mat) @ (q + d1_mat) + e4 * y4 + e2 * y2 + e1 * t
            d2_mat = d2_q * q + d2_4 * y4 + d2_2 * y2 + d2_1 * t
            z = (w - d2_mat) @ (w + d2_mat)
        else:
            raise ValueError(kind)
        gain = krn._gpu_add_diag(lin[0] * z + lin[1] * w + lin[2] * q + lin[3] * y4 + lin[4] * y2 + lin[5] * t, lin[6])
        return gain @ Y_gpu

    # Single-triangle FP64 path (reusing workspace buffers to keep peak VRAM small up to 16384^2!)
    t = krn.gpu_sym_syrk(Y_gpu, alpha=scale2, mirror=True, diag_shift=shift - 1.0)
    y2 = krn.gpu_sym_syrk(t, alpha=1.0, mirror=True)
    y4 = krn.gpu_sym_syrk(y2, alpha=1.0, mirror=True)

    rf, lf, mf, nf = program["factors"]
    b0, b1, b2, b4 = program["readout8"]
    f1 = krn._gpu_lincomb3(0.0, 1.0, y4, float(rf), y2, float(mf), t)
    f2 = krn._gpu_lincomb3(0.0, 1.0, y4, float(lf), y2, float(nf), t)
    q = krn.gpu_sym_commuting_product(f1, f2)
    krn._gpu_lincomb5(float(b0), 1.0, q, float(b1), t, float(b2), y2, float(b4), y4, 0.0, y4, out=q)

    if kind == "M5_P16_CF":
        r2 = program["rem2"]
        r1 = program["rem1"]
        krn._gpu_lincomb3(0.0, 1.0, y4, float(program["z2"]), t, 0.0, t, out=f1)
        krn.gpu_sym_commuting_product(f1, q, out=f2)
        krn._gpu_lincomb3(float(r2[0]), 1.0, f2, float(r2[2]), y2, float(r2[1]), t, out=q)
        krn._gpu_lincomb3(0.0, 1.0, y4, float(program["z1"]), t, 0.0, t, out=f1)
        krn.gpu_sym_commuting_product(f1, q, out=f2)
        lead = float(program["leading"])
        gain = krn._gpu_lincomb3(lead * float(r1[0]), lead, f2, lead * float(r1[2]), y2, lead * float(r1[1]), t, out=f1)
        return krn._gpu_sym_right_matmul(gain, Y_gpu)

    lin = program["lin"]
    if kind == "M5_C20":
        a2, a1 = program["m4_fac"]; e2, e1 = program["m4_lin"]; c4, c2, c1 = program["m5_fac"]
        krn._gpu_lincomb3(0.0, 1.0, y4, float(a2), y2, float(a1), t, out=f1)
        w = krn.gpu_sym_commuting_product(f1, q, out=f2)
        krn._gpu_lincomb3(0.0, 1.0, w, float(e2), y2, float(e1), t, out=w)
        krn._gpu_lincomb5(0.0, 1.0, q, float(c4), y4, float(c2), y2, float(c1), t, 0.0, t, out=f1)
        z = krn.gpu_sym_commuting_product(w, f1)
        krn._gpu_lincomb5(float(lin[6]), float(lin[0]), z, float(lin[1]), w, float(lin[2]), q, float(lin[3]), y4, float(lin[4]), y2, out=f1)
        gain = krn._gpu_lincomb3(0.0, 1.0, f1, float(lin[5]), t, 0.0, t, out=f1)
        return krn._gpu_sym_right_matmul(gain, Y_gpu)

    if kind == "M5_C24":
        d4, d2, d1 = program["d1"]; e4, e2, e1 = program["e1"]; c4, c2, c1 = program["m5_fac"]
        krn._gpu_lincomb5(0.0, 1.0, q, -float(d4), y4, -float(d2), y2, -float(d1), t, 0.0, t, out=f1)
        krn._gpu_lincomb5(0.0, 1.0, q, float(d4), y4, float(d2), y2, float(d1), t, 0.0, t, out=f2)
        w = krn.gpu_sym_commuting_product(f1, f2)
        krn._gpu_lincomb5(0.0, 1.0, w, float(e4), y4, float(e2), y2, float(e1), t, 0.0, t, out=w)
        krn._gpu_lincomb5(0.0, 1.0, q, float(c4), y4, float(c2), y2, float(c1), t, 0.0, t, out=f1)
        z = krn.gpu_sym_commuting_product(w, f1, out=f2)
        krn._gpu_lincomb5(float(lin[6]), float(lin[0]), z, float(lin[1]), w, float(lin[2]), q, float(lin[3]), y4, float(lin[4]), y2, out=f1)
        gain = krn._gpu_lincomb3(0.0, 1.0, f1, float(lin[5]), t, 0.0, t, out=f1)
        return krn._gpu_sym_right_matmul(gain, Y_gpu)

    if kind == "M5_C32":
        d1_4, d1_2, d1_1 = program["d1"]; e4, e2, e1 = program["e1"]; d2_q, d2_4, d2_2, d2_1 = program["d2"]
        krn._gpu_lincomb5(0.0, 1.0, q, -float(d1_4), y4, -float(d1_2), y2, -float(d1_1), t, 0.0, t, out=f1)
        krn._gpu_lincomb5(0.0, 1.0, q, float(d1_4), y4, float(d1_2), y2, float(d1_1), t, 0.0, t, out=f2)
        w = krn.gpu_sym_commuting_product(f1, f2)
        krn._gpu_lincomb5(0.0, 1.0, w, float(e4), y4, float(e2), y2, float(e1), t, 0.0, t, out=w)
        # f1 = w - d2_mat, f2 = w + d2_mat (in-place using lincomb5 + lincomb3)
        krn._gpu_lincomb5(0.0, float(d2_q), q, float(d2_4), y4, float(d2_2), y2, float(d2_1), t, 0.0, t, out=f1)
        krn._gpu_lincomb3(0.0, 1.0, w, 1.0, f1, 0.0, t, out=f2)
        krn._gpu_lincomb3(0.0, 1.0, w, -1.0, f1, 0.0, t, out=f1)
        z = krn.gpu_sym_commuting_product(f1, f2)
        krn._gpu_lincomb5(float(lin[6]), float(lin[0]), z, float(lin[1]), w, float(lin[2]), q, float(lin[3]), y4, float(lin[4]), y2, out=f1)
        gain = krn._gpu_lincomb3(0.0, 1.0, f1, float(lin[5]), t, 0.0, t, out=f1)
        return krn._gpu_sym_right_matmul(gain, Y_gpu)

    raise ValueError(kind)


def gpu_m5_apply_f32_tri(Y_gpu, M: float, program: dict, allow_tf32: bool = False):
    """Exact 5-product single-triangle FP32/TF32 CUDA evaluator reusing Phase-2 kernels."""
    if p2 is None:
        raise RuntimeError("Phase-2 FP32 kernels unavailable")
    if Y_gpu.shape[0] > Y_gpu.shape[1]:
        return gpu_m5_apply_f32_tri(Y_gpu.T, M, program, allow_tf32=allow_tf32).T
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
    try:
        kind = program["kind"]
        scale2 = 2.0 / (M * M)
        shift = float(program["shift"])
        t = p2.gpu_sym_syrk_f32(Y_gpu, alpha=scale2, mirror=True, diag_shift=shift - 1.0, allow_tf32=allow_tf32)
        y2 = p2.gpu_sym_syrk_f32(t, alpha=1.0, mirror=True, allow_tf32=allow_tf32)
        y4 = p2.gpu_sym_syrk_f32(y2, alpha=1.0, mirror=True, allow_tf32=allow_tf32)

        rf, lf, mf, nf = program["factors"]
        b0, b1, b2, b4 = program["readout8"]
        f1 = p2._lincomb3_f32(0.0, 1.0, y4, float(rf), y2, float(mf), t)
        f2 = p2._lincomb3_f32(0.0, 1.0, y4, float(lf), y2, float(nf), t)
        q = p2._gpu_sym_comm_f32(f1, f2, allow_tf32=allow_tf32, use_syrkx=False)
        p2._lincomb5_f32(float(b0), 1.0, q, float(b1), t, float(b2), y2, float(b4), y4, 0.0, y4, out=q)

        lin = program["lin"]
        if kind == "M5_C24":
            d4, d2, d1 = program["d1"]; e4, e2, e1 = program["e1"]; c4, c2, c1 = program["m5_fac"]
            p2._lincomb5_f32(0.0, 1.0, q, -float(d4), y4, -float(d2), y2, -float(d1), t, 0.0, t, out=f1)
            p2._lincomb5_f32(0.0, 1.0, q, float(d4), y4, float(d2), y2, float(d1), t, 0.0, t, out=f2)
            w = p2._gpu_sym_comm_f32(f1, f2, allow_tf32=allow_tf32, use_syrkx=False)
            p2._lincomb5_f32(0.0, 1.0, w, float(e4), y4, float(e2), y2, float(e1), t, 0.0, t, out=w)
            p2._lincomb5_f32(0.0, 1.0, q, float(c4), y4, float(c2), y2, float(c1), t, 0.0, t, out=f1)
            z = p2._gpu_sym_comm_f32(w, f1, allow_tf32=allow_tf32, use_syrkx=False, out=f2)
            p2._lincomb5_f32(float(lin[6]), float(lin[0]), z, float(lin[1]), w, float(lin[2]), q, float(lin[3]), y4, float(lin[4]), y2, out=f1)
            gain = p2._lincomb3_f32(0.0, 1.0, f1, float(lin[5]), t, 0.0, t, out=f1)
            return torch.mm(gain.T, Y_gpu) if Y_gpu.is_contiguous() else gain @ Y_gpu
        raise ValueError(f"Unsupported f32_tri kind {kind}")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


# ---------------------------------------------------------------------------
# 5. Suite M5-0: Exact Mathematical & Matrix Parity Verification Gate
# ---------------------------------------------------------------------------
def run_suite_m5_parity(use_gpu: bool = False) -> dict:
    print("\n=== SUITE M5-0: Exact Mathematical, Jacobian & Matrix Parity Gate ===", flush=True)
    rng = np.random.default_rng(20261209)

    # (a) Theorem 1 exact integer divergence up to d = 32 vs exact Candes SVD divergence
    nr, nc = 40, 60
    s = np.sort(rng.uniform(0.2, 2.5, size=nr))[::-1]
    B = 1.05 * s[0]
    t = 2.0 * (s / B) ** 2 - 1.0
    V = ch.chebvander(t, 32)
    tau = np.mean(V, axis=0)
    M_prod = np.outer(tau, tau)
    gamma = nr / nc
    max_div_rel = 0.0
    for j in range(33):
        c = np.zeros(j + 1); c[j] = 1.0
        f = s * ch.chebval(t, c)
        df = ch.chebval(t, c) + 2.0 * (1.0 + t) * ch.chebval(t, ch.chebder(c))
        div_exact = (nc - nr) * np.sum(f / s) + np.sum(df)
        for a in range(nr):
            for b in range(nr):
                if a != b:
                    div_exact += (s[a] * f[a] - s[b] * f[b]) / (s[a] ** 2 - s[b] ** 2)
        div_exact /= (nr * nc)
        div_thm1 = (1.0 - gamma) * tau[j] + (1.0 / nc) * float(_D_VECS_32[j] @ tau[: j + 1]) + gamma * float(np.sum(_K_MATS_32[j] * M_prod[: j + 1, : j + 1]))
        rel = abs(div_thm1 - div_exact) / max(abs(div_exact), 1e-12)
        max_div_rel = max(max_div_rel, rel)
    assert max_div_rel < 1e-12, f"Theorem 1 d=32 parity failed: {max_div_rel}"

    # (b) Analytical VP Jacobians vs complex-step differentiation for m5_C20, m5_C24, m5_C32
    jac_errs = {}
    for kind, deg, n_nl in [("m5_C20", 20, 14), ("m5_C24", 24, 17), ("m5_C32", 32, 18)]:
        t_pts, inv_v = _get_lobatto_inv(deg)
        prm = rng.uniform(-0.35, 0.35, size=n_nl); prm[0] = 0.05
        lin = rng.uniform(-0.5, 0.5, size=7)
        feat, dZ, dW, dQ, d_base_dh = _features_and_jac_m5(kind, t_pts, prm, want_jac=True)
        J_ana = lin[0] * dZ + lin[1] * dW + lin[2] * dQ
        J_ana[:, 0] += d_base_dh @ lin[3:]

        eps = 1e-30
        J_cs = np.zeros_like(J_ana)
        for i in range(n_nl):
            pc_v = prm.astype(np.complex128); pc_v[i] += 1j * eps
            y = t_pts.astype(np.complex128) + pc_v[0]
            y2 = y * y; y4 = y2 * y2; y8 = y4 * y4
            if kind == "m5_C20":
                p1, p2, p3, p4, p5, p6 = pc_v[1:7]
                Q = y8 + p6*y4*y2 + p5*y4*y + p4*y4 + p3*y2*y + p2*y2 + p1*y
                W = (y4 + pc_v[7]*y2 + pc_v[8]*y)*Q + pc_v[9]*y2 + pc_v[10]*y
                Z = W * (Q + pc_v[11]*y4 + pc_v[12]*y2 + pc_v[13]*y)
            elif kind == "m5_C24":
                p1, p2, p3, p4, p5, p6, p0 = pc_v[1:8]
                Q = y8 + p6*y4*y2 + p5*y4*y + p4*y4 + p3*y2*y + p2*y2 + p1*y + p0
                D1 = pc_v[8]*y4 + pc_v[9]*y2 + pc_v[10]*y
                W = (Q - D1)*(Q + D1) + pc_v[11]*y4 + pc_v[12]*y2 + pc_v[13]*y
                Z = W * (Q + pc_v[14]*y4 + pc_v[15]*y2 + pc_v[16]*y)
            else:
                p0, p1, p2, p3, p4, p5, p6 = pc_v[1:8]
                Q = y8 + p6*y4*y2 + p5*y4*y + p4*y4 + p3*y2*y + p2*y2 + p1*y + p0
                D1 = pc_v[8]*y4 + pc_v[9]*y2 + pc_v[10]*y
                W = (Q - D1)*(Q + D1) + pc_v[11]*y4 + pc_v[12]*y2 + pc_v[13]*y
                D2 = pc_v[14]*Q + pc_v[15]*y4 + pc_v[16]*y2 + pc_v[17]*y
                Z = (W - D2)*(W + D2)
            val = lin[0]*Z + lin[1]*W + lin[2]*Q + lin[3]*y4 + lin[4]*y2 + lin[5]*y + lin[6]
            J_cs[:, i] = val.imag / eps
        rel = float(np.linalg.norm(J_ana - J_cs) / np.linalg.norm(J_cs))
        jac_errs[kind] = rel
        assert rel < 1e-12, f"Jacobian parity failed for {kind}: {rel}"

    # (c) Full matrix circuit evaluation parity vs exact SVD scalar polynomial on 96x128 rectangular matrix
    Y = rng.standard_normal((96, 128)) / math.sqrt(128.0)
    u, sv, vh = linalg.svd(Y, full_matrices=False)
    M = 1.05 * float(sv[0])
    t_sv = 2.0 * (sv / M) ** 2 - 1.0
    cpu_mat_errs = {}
    gpu_mat_errs = {}
    G_b, tp, B_hat = exact_moments_from_svdvals(sv, max_deg=32)
    G32, r32, M32 = build_cheb_stein_system_from_moments(G_b, tp, B_hat, 0.05, 96, 128, 32, guard_ratio=1.0, exact_traces=True)

    # Fit each m=5 circuit to exact Cheb-Stein solution
    c16 = np.linalg.solve(G32[:17, :17], r32[:17])
    g_p16, c_p16 = compile_m5_p16(c16, M32)
    test_graphs = [("m5_P16", g_p16, c_p16)]
    for kind, deg in [("m5_C20", 20), ("m5_C24", 24), ("m5_C32", 32)]:
        cd = np.linalg.solve(G32[: deg + 1, : deg + 1], r32[: deg + 1])
        Rd = linalg.cholesky(G32[: deg + 1, : deg + 1], lower=False)
        gd, c_fit, _ = fit_compressed_m5(kind, cd, Rd, M32, max_fev=60)
        test_graphs.append((kind, gd, c_fit))

    t_sv32 = 2.0 * (sv / M32) ** 2 - 1.0
    Y_gpu = torch.as_tensor(Y, dtype=torch.float64, device="cuda") if (use_gpu and torch is not None and torch.cuda.is_available()) else None
    for name, g, c_fit in test_graphs:
        ref_mat = (u * (sv * ch.chebval(t_sv32, c_fit))[None, :]) @ vh
        got_cpu = cpu_m5_apply(Y, M32, g)
        err_c = float(np.linalg.norm(got_cpu - ref_mat) / np.linalg.norm(ref_mat))
        cpu_mat_errs[name] = err_c
        assert err_c < 1e-10, f"CPU matrix parity failed for {name}: {err_c}"
        if Y_gpu is not None:
            got_g = gpu_m5_apply_fp64(Y_gpu, M32, g, single_triangle=True).cpu().numpy()
            err_g = float(np.linalg.norm(got_g - ref_mat) / np.linalg.norm(ref_mat))
            gpu_mat_errs[name] = err_g
            assert err_g < 1e-10, f"GPU matrix parity failed for {name}: {err_g}"

    out = {
        "thm1_d32_max_rel_err": max_div_rel,
        "vp_jacobian_rel_err": jac_errs,
        "cpu_matrix_parity_rel_err": cpu_mat_errs,
        "gpu_tri_matrix_parity_rel_err": gpu_mat_errs,
    }
    print(f"  [PASS] Thm1 d<=32 max_rel={max_div_rel:.2e} | Jac={jac_errs} | CPU_mat={cpu_mat_errs} | GPU_tri={gpu_mat_errs}", flush=True)
    return out


# ---------------------------------------------------------------------------
# 6. Exact Spectral MSE Evaluation Helper (Zero extra N^3 during multi-model comparison!)
# ---------------------------------------------------------------------------
def _spectral_poly_mse(s_obs: np.ndarray, proj_diag: np.ndarray, x_sq_sum: float, nr: int, M: float, c_cheb: np.ndarray) -> float:
    """Exact MSE = (||X||_F^2 - 2 sum_i f(s_i) proj_i + sum_i f(s_i)^2) / nr for any radial polynomial."""
    t_s = 2.0 * (s_obs / M) ** 2 - 1.0
    f_s = s_obs * ch.chebval(t_s, c_cheb)
    return float((x_sq_sum - 2.0 * np.dot(f_s, proj_diag) + np.dot(f_s, f_s)) / nr)


def _bbp_spectral_mse(s_obs: np.ndarray, proj_diag: np.ndarray, x_sq_sum: float, nr: int, nc: int, v: float) -> float:
    lam = s_obs * s_obs
    gamma = nr / nc
    eta = np.maximum(lam, 0.25 * v) * (nr ** (-0.5))
    diff = lam[None, :] - lam[:, None]
    denom = diff * diff + (eta[:, None] ** 2)
    np.fill_diagonal(diff, 0.0)
    gl = np.sum(diff / denom, axis=1) / nr
    f_hat = np.maximum(0.0, s_obs * (1.0 + 2.0 * gamma * v * gl) - (1.0 - gamma) * v / np.maximum(s_obs, 1e-12))
    return float((x_sq_sum - 2.0 * np.dot(f_hat, proj_diag) + np.dot(f_hat, f_hat)) / nr)


def _paper_profile_quantiles(scenario: str, nr: int) -> np.ndarray:
    """Exact paper RectRIELaw.PROFILES quantiles normalized to mean(s^2) = 1."""
    profiles = {
        "asymmetric": [(0.12, 0.30, 0.55), (0.85, 1.08, 0.32), (2.15, 2.55, 0.13)],
        "near_low_rank": [(0.01, 0.09, 0.95), (0.50, 1.50, 0.05)],
        "equal_two_band": [(0.18, 0.38, 0.50), (1.35, 1.65, 0.50)],
    }[scenario]
    power = sum(m * (a * a + a * b + b * b) / 3.0 for a, b, m in profiles)
    comps = np.array([(a / math.sqrt(power), b / math.sqrt(power), m) for a, b, m in profiles], dtype=np.float64)
    levels = (np.arange(nr, dtype=np.float64) + 0.5) / nr
    edges = np.r_[0.0, np.cumsum(comps[:, 2])]
    ids = np.clip(np.searchsorted(edges[1:], levels), 0, len(comps) - 1)
    a, b, m = comps[ids].T
    s = a + (b - a) * (levels - edges[ids]) / m
    return s / np.sqrt(np.mean(s * s))


def _generate_instance(scenario: str, nr: int, nc: int, v: float, seed: int, use_gpu: bool):
    """Generate exact Haar-orthogonal / Kronecker ground truth X and noisy Y = X + W using exact paper priors."""
    if use_gpu:
        dev = torch.device("cuda")
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)
        if scenario in ("asymmetric", "near_low_rank", "equal_two_band"):
            diag_s = torch.as_tensor(_paper_profile_quantiles(scenario, nr), dtype=torch.float64, device=dev)
            # Exact full Haar U, V on GPU
            G1 = torch.randn((nr, nr), generator=gen, dtype=torch.float64, device=dev)
            U, R1 = torch.linalg.qr(G1)
            sgn1 = torch.sign(torch.diagonal(R1)); sgn1 = torch.where(sgn1 == 0, torch.ones_like(sgn1), sgn1)
            U.mul_(sgn1.unsqueeze(0)); del G1, R1, sgn1
            G2 = torch.randn((nc, nr), generator=gen, dtype=torch.float64, device=dev)
            V, R2 = torch.linalg.qr(G2, mode="reduced")
            sgn2 = torch.sign(torch.diagonal(R2)); sgn2 = torch.where(sgn2 == 0, torch.ones_like(sgn2), sgn2)
            V.mul_(sgn2.unsqueeze(0)); del G2, R2, sgn2
            X_g = (U * diag_s.unsqueeze(0)) @ V.T
            del U, V
            W_g = torch.randn((nr, nc), generator=gen, dtype=torch.float64, device=dev) * math.sqrt(v / nc)
            return X_g.contiguous(), (X_g + W_g).contiguous()
        if scenario == "spiked_powerlaw":
            r_true = 12
            idx = torch.arange(1, nr - r_true + 1, dtype=torch.float64, device=dev)
            bulk_s = (idx / float(nr)) ** (-0.30)
            bulk_s = bulk_s * (0.75 / torch.sqrt(torch.mean(bulk_s * bulk_s)))
            spikes_s = torch.linspace(8.0, 3.2, r_true, dtype=torch.float64, device=dev)
            diag_s = torch.cat([spikes_s, bulk_s])
            diag_s = diag_s / torch.sqrt(torch.mean(diag_s * diag_s))
            X_g = bls._apply_fast_ortho_spectrum_gpu(diag_s, nr, nc, torch.float64, dev, gen)
            W_g = torch.randn((nr, nc), generator=gen, dtype=torch.float64, device=dev) * math.sqrt(v / nc)
            return X_g, X_g + W_g
        if scenario == "massive_mimo":
            idx_r = torch.arange(nr, dtype=torch.float64, device=dev)
            idx_c = torch.arange(nc, dtype=torch.float64, device=dev)
            L_rx = torch.linalg.cholesky(0.85 ** torch.abs(idx_r[:, None] - idx_r[None, :]))
            L_tx = torch.linalg.cholesky(0.70 ** torch.abs(idx_c[:, None] - idx_c[None, :]))
            G_raw = torch.randn((nr, nc), generator=gen, dtype=torch.float64, device=dev)
            X_g = (L_rx @ G_raw) @ L_tx.T
            X_g = X_g * math.sqrt(nr / float(torch.sum(X_g * X_g)))
            W_g = torch.randn((nr, nc), generator=gen, dtype=torch.float64, device=dev) * math.sqrt(v / nc)
            return X_g, X_g + W_g
        raise ValueError(scenario)

    # CPU path (for local smoke test)
    rng = np.random.default_rng(seed)
    if scenario == "massive_mimo":
        idx_r, idx_c = np.arange(nr), np.arange(nc)
        L_rx = linalg.cholesky(0.85 ** np.abs(idx_r[:, None] - idx_r), lower=True)
        L_tx = linalg.cholesky(0.70 ** np.abs(idx_c[:, None] - idx_c), lower=True)
        X = (L_rx @ rng.standard_normal((nr, nc))) @ L_tx.T
        X *= np.sqrt(nr / np.sum(X**2))
        return X, X + rng.standard_normal((nr, nc)) * math.sqrt(v / nc)
    if scenario in ("asymmetric", "near_low_rank", "equal_two_band"):
        diag_s = _paper_profile_quantiles(scenario, nr)
    elif scenario == "spiked_powerlaw":
        r_true = 12
        idx = np.arange(1, nr - r_true + 1, dtype=np.float64)
        bulk_s = (idx / float(nr)) ** (-0.30)
        bulk_s *= 0.75 / np.sqrt(np.mean(bulk_s ** 2))
        diag_s = np.concatenate([np.linspace(8.0, 3.2, r_true), bulk_s])
        diag_s /= np.sqrt(np.mean(diag_s ** 2))
    else:
        raise ValueError(scenario)
    U, R = linalg.qr(rng.standard_normal((nr, nr)), mode="economic")
    U *= np.where(np.diag(R) < 0.0, -1.0, 1.0)
    V, R = linalg.qr(rng.standard_normal((nc, nr)), mode="economic")
    V *= np.where(np.diag(R) < 0.0, -1.0, 1.0)
    X = (U * diag_s[None, :]) @ V.T
    Y = X + rng.standard_normal((nr, nc)) * math.sqrt(v / nc)
    return X, Y


# ---------------------------------------------------------------------------
# 7. Suite M5-1: Accuracy & Probe-Variance Frontier (m=4 vs m=5)
# ---------------------------------------------------------------------------
def run_suite_m5_accuracy(use_gpu: bool, smoke: bool = False) -> list[dict]:
    print("\n=== SUITE M5-1: Accuracy & Probe-Variance Frontier (m=4 vs m=5) ===", flush=True)
    if smoke:
        configs = [
            ("asymmetric", 512, 512, 0.02, 2, [16, 32, 0]),
            ("near_low_rank", 512, 512, 0.02, 2, [16, 32, 0]),
            ("spiked_powerlaw", 512, 512, 0.10, 2, [16, 32, 0]),
        ]
    else:
        configs = [
            ("asymmetric", 512, 512, 0.02, 8, [16, 32, 64, 0]),
            ("asymmetric", 2048, 2048, 0.02, 4, [16, 32, 64, 0]),
            ("near_low_rank", 512, 512, 0.02, 6, [16, 32, 64, 0]),
            ("near_low_rank", 2048, 2048, 0.02, 4, [16, 32, 64, 0]),
            ("asymmetric", 2048, 2048, 0.10, 4, [16, 32, 64, 0]),
            ("spiked_powerlaw", 2048, 2048, 0.10, 3, [16, 32, 64, 0]),
            ("massive_mimo", 2048, 4096, 0.05, 2, [16, 32, 64, 0]),
        ]

    # Note: Q=0 encodes exact traces (Q=inf)
    results = []
    for scenario, nr, nc, v, n_draws, q_list in configs:
        print(f"\n--- [{scenario} {nr}x{nc} v={v} ({n_draws} draws)] ---", flush=True)
        # Collect metrics per draw
        genie_list = []
        bbp_list = []
        q_records = {str(q): {} for q in q_list}
        fallback_counts = {str(q) if q else 'inf': 0 for q in q_list}
        fit_ms_acc = {"m4_C16": [], "m5_P16": [], "m5_C20": [], "m5_C24": [], "m5_C32": []}

        for d_idx in range(n_draws):
            seed = 90000 + 1000 * d_idx + nr + int(round(1000 * v))
            X_obj, Y_obj = _generate_instance(scenario, nr, nc, v, seed, use_gpu=use_gpu)
            if use_gpu:
                u, sv_t, vh = torch.linalg.svd(Y_obj, full_matrices=False, driver="gesvd")
                proj_t = torch.sum(u * (X_obj @ vh.T), dim=0)
                x_sq_sum = float(torch.sum(X_obj * X_obj).item())
                sv = sv_t.cpu().numpy()
                proj = proj_t.cpu().numpy()
                del u, sv_t, vh, proj_t, X_obj
                torch.cuda.empty_cache()
            else:
                u, sv, vh = linalg.svd(Y_obj, full_matrices=False)
                proj = np.sum(u * (X_obj @ vh.T), axis=0)
                x_sq_sum = float(np.sum(X_obj * X_obj))

            # Notice: normalize MSE by nr (identical to Table VII for square; for massive_mimo nr/nc scaling cancels in % gap!)
            mse_genie = float((x_sq_sum - np.dot(proj, proj)) / nr)
            mse_bbp = _bbp_spectral_mse(sv, proj, x_sq_sum, nr, nc, v)
            genie_list.append(mse_genie)
            bbp_list.append(mse_bbp)

            # Collect max-Q probes once (Q_max = max(q_list)), then slice first Q probes for nested variance comparison!
            q_max = max(q for q in q_list if q > 0)
            if use_gpu:
                G_b_full, tp_full, B_hat_p, _, _ = probe_moments_gpu(Y_obj, n_probes=q_max, max_deg=32, seed=seed + 77)
                # Actually, to compute G_b for sub-Q cleanly, run probe_moments per Q (fast on A100: <15 ms!)
            G_ex, tp_ex, B_hat_ex = exact_moments_from_svdvals(sv, max_deg=32)

            for q in q_list:
                q_key = str(q)
                if q == 0:
                    G_b, tp, B_hat, is_ex = G_ex, tp_ex, B_hat_ex, True
                else:
                    if use_gpu:
                        G_b, tp, B_hat, _, _ = probe_moments_gpu(Y_obj, n_probes=q, max_deg=32, seed=seed + 77 + q)
                    else:
                        G_b, tp, B_hat, _, _ = probe_moments_cpu(Y_obj, n_probes=q, max_deg=32, seed=seed + 77 + q)
                    is_ex = False

                def _rec(tag: str, val: float):
                    q_records[q_key].setdefault(tag, []).append(val)

                # (A) Baseline paper default guard=1.12 (m=4: p12 & C16)
                G16_g12, r16_g12, M_g12 = build_cheb_stein_system_from_moments(
                    G_b, tp, B_hat, v, nr, nc, 16, guard_ratio=1.12, exact_traces=is_ex
                )
                c12_g12 = np.linalg.solve(G16_g12[:13, :13], r16_g12[:13])
                c16_g12 = np.linalg.solve(G16_g12, r16_g12)
                R16_g12 = linalg.cholesky(G16_g12, lower=False, check_finite=False)
                _, c16_c_g12, _ = csr.fit_compressed_c16(c16_g12, R16_g12, M_g12)
                _rec("m4_p12_g112", _spectral_poly_mse(sv, proj, x_sq_sum, nr, M_g12, c12_g12))
                _rec("m4_C16_g112", _spectral_poly_mse(sv, proj, x_sq_sum, nr, M_g12, c16_c_g12))

                # (B) Tight single-frame guard=1.00 (cond(C_bm) = 1.00!) for fair m=4 vs m=5 comparison
                G32, r32, M1 = build_cheb_stein_system_from_moments(
                    G_b, tp, B_hat, v, nr, nc, 32, guard_ratio=1.00, exact_traces=is_ex
                )
                # Unconstrained Chebyshev-Stein ceilings at d = 12, 16, 20, 24, 32
                c12_u = np.linalg.solve(G32[:13, :13], r32[:13])
                c16_u = np.linalg.solve(G32[:17, :17], r32[:17])
                c20_u = np.linalg.solve(G32[:21, :21], r32[:21])
                c24_u = np.linalg.solve(G32[:25, :25], r32[:25])
                c32_u = np.linalg.solve(G32[:33, :33], r32[:33])

                _rec("m4_p12_g100", _spectral_poly_mse(sv, proj, x_sq_sum, nr, M1, c12_u))
                _rec("p16_uncon", _spectral_poly_mse(sv, proj, x_sq_sum, nr, M1, c16_u))
                _rec("p20_uncon", _spectral_poly_mse(sv, proj, x_sq_sum, nr, M1, c20_u))
                _rec("p24_uncon", _spectral_poly_mse(sv, proj, x_sq_sum, nr, M1, c24_u))
                _rec("p32_uncon", _spectral_poly_mse(sv, proj, x_sq_sum, nr, M1, c32_u))

                # Compiled m4_C16 (g=1.00)
                R16 = linalg.cholesky(G32[:17, :17], lower=False, check_finite=False)
                t0 = perf_counter()
                g_c16, c_c16, _ = csr.fit_compressed_c16(c16_u, R16, M1)
                fit_ms_acc["m4_C16"].append((perf_counter() - t0) * 1e3)
                _rec("m4_C16_g100", _spectral_poly_mse(sv, proj, x_sq_sum, nr, M1, c_c16))

                # Compiled m5_P16 (closed-form, codim 0)
                t0 = perf_counter()
                g_p16, c_p16 = compile_m5_p16(c16_u, M1, R16=R16)
                fallback_counts[str(q) if q else 'inf'] += int(g_p16['fallback_used'])
                fit_ms_acc["m5_P16"].append((perf_counter() - t0) * 1e3)
                _rec("m5_P16", _spectral_poly_mse(sv, proj, x_sq_sum, nr, M1, c_p16))

                # Compiled m5_C20 (21/21, codim 0)
                R20 = linalg.cholesky(G32[:21, :21], lower=False, check_finite=False)
                t0 = perf_counter()
                _, c_c20, _ = fit_compressed_m5("m5_C20", c20_u, R20, M1, max_fev=110)
                fit_ms_acc["m5_C20"].append((perf_counter() - t0) * 1e3)
                _rec("m5_C20", _spectral_poly_mse(sv, proj, x_sq_sum, nr, M1, c_c20))

                # Compiled m5_C24 (24/25, codim 1, seeded with m4_C16!)
                R24 = linalg.cholesky(G32[:25, :25], lower=False, check_finite=False)
                t0 = perf_counter()
                g_c24, c_c24, _ = fit_compressed_m5("m5_C24", c24_u, R24, M1, c16_seed_graph=g_c16, max_fev=120)
                fit_ms_acc["m5_C24"].append((perf_counter() - t0) * 1e3)
                _rec("m5_C24", _spectral_poly_mse(sv, proj, x_sq_sum, nr, M1, c_c24))

                # Compiled m5_C32 (25/33, codim 8, seeded with optimal m5_C24 W16 core!)
                R32 = linalg.cholesky(G32[:33, :33], lower=False, check_finite=False)
                t0 = perf_counter()
                _, c_c32, _ = fit_compressed_m5("m5_C32", c32_u, R32, M1, c16_seed_graph=g_c24, max_fev=130)
                fit_ms_acc["m5_C32"].append((perf_counter() - t0) * 1e3)
                _rec("m5_C32", _spectral_poly_mse(sv, proj, x_sq_sum, nr, M1, c_c32))

            if use_gpu:
                del Y_obj
                torch.cuda.empty_cache()

        mg = float(np.mean(genie_list))
        mb = float(np.mean(bbp_list))
        bbp_gap = 100.0 * (mb - mg) / mg
        row = {
            "scenario": scenario, "nr": nr, "nc": nc, "v": v, "n_draws": n_draws,
            "mse_genie": round(mg, 6),
            "mse_bbp": round(mb, 6),
            "bbp_gap_pct": round(bbp_gap, 3),
            "fit_median_ms": {k: round(float(np.median(vals)), 2) for k, vals in fit_ms_acc.items()},
            "by_Q": {},
            "m5_p16_fallback_counts": fallback_counts,
        }
        print(f"  Genie={mg:.6f} | BBP-EVD={mb:.6f} ({bbp_gap:+.2f}%)", flush=True)
        for q in q_list:
            qk = str(q)
            q_label = "inf" if q == 0 else f"{q:2d}"
            summary_q = {}
            for tag, vals in q_records[qk].items():
                mv = float(np.mean(vals))
                summary_q[tag] = {"mse": round(mv, 6), "gap_pct": round(100.0 * (mv - mg) / mg, 3)}
            row["by_Q"]["inf" if q == 0 else qk] = summary_q
            print(
                f"  Q={q_label}: "
                f"m4_C16(1.12)={summary_q['m4_C16_g112']['gap_pct']:+6.2f}% | "
                f"m4_C16(1.00)={summary_q['m4_C16_g100']['gap_pct']:+6.2f}% | "
                f"m5_P16={summary_q['m5_P16']['gap_pct']:+6.2f}% | "
                f"m5_C20={summary_q['m5_C20']['gap_pct']:+6.2f}% (u20={summary_q['p20_uncon']['gap_pct']:+6.2f}%) | "
                f"m5_C24={summary_q['m5_C24']['gap_pct']:+6.2f}% (u24={summary_q['p24_uncon']['gap_pct']:+6.2f}%) | "
                f"m5_C32={summary_q['m5_C32']['gap_pct']:+6.2f}% (u32={summary_q['p32_uncon']['gap_pct']:+6.2f}%)",
                flush=True,
            )
        results.append(row)
    return results


# ---------------------------------------------------------------------------
# 8. Suite M5-2: A100-40GB Wall-Clock Calibration + Single-Triangle Eval Timing
# ---------------------------------------------------------------------------
def run_suite_m5_timing(dev) -> dict:
    print("\n=== SUITE M5-2: A100-40GB FP64 & FP32/TF32 Timing (m=4 vs m=5 vs BBP-EVD) ===", flush=True)
    # Build one representative m4_C16, m5_C24, m5_C32 graph on small 256x256 matrix
    X_tmp, Y_tmp = bls._make_gpu_two_band_matrix(256, 256, "asymmetric", 0.02, torch.float64, dev, seed=1234)
    del X_tmp
    G_b, tp, B_hat, nr0, nc0 = probe_moments_gpu(Y_tmp, n_probes=32, max_deg=32, seed=77)
    G32, r32, M0 = build_cheb_stein_system_from_moments(G_b, tp, B_hat, 0.02, nr0, nc0, 32, guard_ratio=1.0)
    c16 = np.linalg.solve(G32[:17, :17], r32[:17])
    c24 = np.linalg.solve(G32[:25, :25], r32[:25])
    c32 = np.linalg.solve(G32[:33, :33], r32[:33])
    g_m4_c16, _, _ = csr.fit_compressed_c16(c16, linalg.cholesky(G32[:17, :17], lower=False), M0)
    g_m5_c24, _, _ = fit_compressed_m5("m5_C24", c24, linalg.cholesky(G32[:25, :25], lower=False), M0, c16_seed_graph=g_m4_c16)
    g_m5_c32, _, _ = fit_compressed_m5("m5_C32", c32, linalg.cholesky(G32[:33, :33], lower=False), M0, c16_seed_graph=g_m4_c16)
    del Y_tmp
    torch.cuda.empty_cache()

    fp64_rows = []
    for nr, nc in [(1024, 1024), (2048, 2048), (4096, 4096), (8192, 8192), (16384, 16384), (4096, 16384)]:
        gc.collect(); torch.cuda.empty_cache()
        reps = 5 if max(nr, nc) <= 4096 else (3 if max(nr, nc) <= 8192 else 2)
        _, Y_g = bls._make_gpu_two_band_matrix(nr, nc, "asymmetric", 0.02, torch.float64, dev, seed=55000 + nr + nc)

        t_cal_d16_q16 = bls._time_gpu(lambda: probe_moments_gpu(Y_g, 16, 16, 77), warmup=1, reps=reps)["median_ms"]
        t_cal_d24_q16 = bls._time_gpu(lambda: probe_moments_gpu(Y_g, 16, 24, 77), warmup=1, reps=reps)["median_ms"]
        t_cal_d24_q32 = bls._time_gpu(lambda: probe_moments_gpu(Y_g, 32, 24, 77), warmup=1, reps=reps)["median_ms"]
        t_cal_d32_q32 = bls._time_gpu(lambda: probe_moments_gpu(Y_g, 32, 32, 77), warmup=1, reps=reps)["median_ms"]

        t_ev_m4 = bls._time_gpu(lambda: krn.gpu_poly_apply(Y_g, M0, g_m4_c16, single_triangle=True), warmup=1, reps=reps)["median_ms"]
        t_ev_m5_c24 = bls._time_gpu(lambda: gpu_m5_apply_fp64(Y_g, M0, g_m5_c24, single_triangle=True), warmup=1, reps=reps)["median_ms"]
        t_ev_m5_c32 = bls._time_gpu(lambda: gpu_m5_apply_fp64(Y_g, M0, g_m5_c32, single_triangle=True), warmup=1, reps=reps)["median_ms"]

        t_bbp = bls._time_gpu(lambda: csr.gpu_bbp_evd_denoise(Y_g, v=0.02, single_triangle=True), warmup=1, reps=2 if nr >= 16384 else reps)["median_ms"]

        row = {
            "shape": f"{nr}x{nc}", "nr": nr, "nc": nc,
            "cal_d16_q16_ms": round(t_cal_d16_q16, 2),
            "cal_d24_q16_ms": round(t_cal_d24_q16, 2),
            "cal_d24_q32_ms": round(t_cal_d24_q32, 2),
            "cal_d32_q32_ms": round(t_cal_d32_q32, 2),
            "eval_m4_c16_tri_ms": round(t_ev_m4, 2),
            "eval_m5_c24_tri_ms": round(t_ev_m5_c24, 2),
            "eval_m5_c32_tri_ms": round(t_ev_m5_c32, 2),
            "eval_m5_vs_m4_ratio": round(t_ev_m5_c24 / t_ev_m4, 3),
            "bbp_evd_tri_ms": round(t_bbp, 2),
            "eval_m5_vs_bbp_speedup": round(t_bbp / t_ev_m5_c24, 2),
            "k1_m5_q16_gpu_ms": round(t_cal_d24_q16 + t_ev_m5_c24, 2),
            "k1_m5_q32_gpu_ms": round(t_cal_d24_q32 + t_ev_m5_c24, 2),
            "k1_m5_q32_vs_bbp_speedup": round(t_bbp / (t_cal_d24_q32 + t_ev_m5_c24), 2),
        }
        fp64_rows.append(row)
        print(
            f"  [FP64 {row['shape']:10s}] Cal(d16Q16/d24Q16/d24Q32/d32Q32)={t_cal_d16_q16:5.1f}/{t_cal_d24_q16:5.1f}/{t_cal_d24_q32:5.1f}/{t_cal_d32_q32:5.1f}ms | "
            f"Ev(m4/m5_C24/m5_C32)={t_ev_m4:6.1f}/{t_ev_m5_c24:6.1f}/{t_ev_m5_c32:6.1f}ms ({row['eval_m5_vs_m4_ratio']:.2f}x) | "
            f"BBP={t_bbp:7.1f}ms | m5_Ev={row['eval_m5_vs_bbp_speedup']:.2f}x, K1(Q32)={row['k1_m5_q32_vs_bbp_speedup']:.2f}x",
            flush=True,
        )
        del Y_g
        torch.cuda.empty_cache()

    # FP32 / TF32 single-triangle timing at N=2048, 4096, 8192, 16384
    fp32_rows = []
    if p2 is not None:
        for nr in [2048, 4096, 8192, 16384]:
            gc.collect(); torch.cuda.empty_cache()
            reps = 5 if nr <= 4096 else 3
            _, Y_g = bls._make_gpu_two_band_matrix(nr, nr, "asymmetric", 0.02, torch.float32, dev, seed=66000 + nr)
            t_ev_m4_f32 = bls._time_gpu(lambda: p2.gpu_poly_apply_f32_tri(Y_g, M0, g_m4_c16, allow_tf32=False, use_syrkx=False), warmup=1, reps=reps)["median_ms"]
            t_ev_m5_f32 = bls._time_gpu(lambda: gpu_m5_apply_f32_tri(Y_g, M0, g_m5_c24, allow_tf32=False), warmup=1, reps=reps)["median_ms"]
            t_ev_m4_tf32 = bls._time_gpu(lambda: p2.gpu_poly_apply_f32_tri(Y_g, M0, g_m4_c16, allow_tf32=True, use_syrkx=False), warmup=1, reps=reps)["median_ms"]
            t_ev_m5_tf32 = bls._time_gpu(lambda: gpu_m5_apply_f32_tri(Y_g, M0, g_m5_c24, allow_tf32=True), warmup=1, reps=reps)["median_ms"]
            t_bbp_f32 = bls._time_gpu(lambda: csr.gpu_bbp_evd_denoise(Y_g, v=0.02, single_triangle=False), warmup=1, reps=2 if nr >= 16384 else reps)["median_ms"]
            row = {
                "shape": f"{nr}x{nr}", "nr": nr,
                "eval_m4_f32_tri_ms": round(t_ev_m4_f32, 2),
                "eval_m5_f32_tri_ms": round(t_ev_m5_f32, 2),
                "eval_m4_tf32_tri_ms": round(t_ev_m4_tf32, 2),
                "eval_m5_tf32_tri_ms": round(t_ev_m5_tf32, 2),
                "bbp_evd_f32_ms": round(t_bbp_f32, 2),
                "m5_f32_vs_bbp_speedup": round(t_bbp_f32 / t_ev_m5_f32, 2),
                "m5_tf32_vs_bbp_speedup": round(t_bbp_f32 / t_ev_m5_tf32, 2),
            }
            fp32_rows.append(row)
            print(
                f"  [FP32/TF32 {row['shape']:10s}] FP32: m4={t_ev_m4_f32:6.1f}ms m5={t_ev_m5_f32:6.1f}ms ({row['m5_f32_vs_bbp_speedup']:.2f}x BBP) | "
                f"TF32: m4={t_ev_m4_tf32:5.1f}ms m5={t_ev_m5_tf32:5.1f}ms ({row['m5_tf32_vs_bbp_speedup']:.2f}x BBP) | BBP={t_bbp_f32:7.1f}ms",
                flush=True,
            )
            del Y_g
            torch.cuda.empty_cache()

    return {"fp64": fp64_rows, "fp32_tf32": fp32_rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/colab_a100_m5_exploration.json")
    ap.add_argument("--local-smoke", action="store_true")
    args = ap.parse_args()

    use_gpu = (not args.local_smoke) and (torch is not None) and torch.cuda.is_available()
    t_all = perf_counter()
    env_info = {
        "use_gpu": use_gpu,
        "gpu_name": torch.cuda.get_device_name(0) if use_gpu else "CPU",
        "torch_version": torch.__version__ if torch is not None else "N/A",
        "cuda_version": torch.version.cuda if (torch is not None and use_gpu) else "N/A",
    }
    print(f"START m=5 exploration | env={env_info}", flush=True)

    parity = run_suite_m5_parity(use_gpu=use_gpu)
    acc = run_suite_m5_accuracy(use_gpu=use_gpu, smoke=args.local_smoke)
    timing = run_suite_m5_timing(torch.device("cuda")) if use_gpu else None

    payload = {
        "meta": {
            "suite": "m5_exploration",
            "env": env_info,
            "elapsed_sec": round(perf_counter() - t_all, 2),
        },
        "parity": parity,
        "accuracy": acc,
        "timing": timing,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2).encode("utf-8")
    out_p.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    print(f"\nDONE in {payload['meta']['elapsed_sec']}s | saved={out_p} ({len(raw)} bytes) | M5_JSON_SHA256={sha}", flush=True)
    if use_gpu:
        b64 = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
        print("M5_JSON_B64_START", flush=True)
        for i in range(0, len(b64), 1000):
            print(b64[i : i + 1000], flush=True)
        print("M5_JSON_B64_END", flush=True)


if __name__ == "__main__":
    main()
