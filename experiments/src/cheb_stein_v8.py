"""v8 Real/Complex Cheb-Stein Calibration, Shared-Gram Recurrence, and m <= 4 Circuits.

Core v8 algorithmic upgrades over cheb_stein_v7.py:
  A1. Shared Gram G_Y = Y Y^H computed once (reused by apply() at zero extra DSYRK/ZHERK cost),
      running Chebyshev probe recurrence W_k = G_Y U_k (d + 1 small N_r x N_r matmuls, no V_stack)
      and assembling exact PSD bulk Gram in FP64 via 0.5*(U W^H + W U^H)/(N_r Q).
  A1b. 8-step block-2 Lanczos / Krylov Rayleigh-Ritz edge estimation on G_Y (O(1/k^2) convergence
       on gapless square-root edges) + zero-cost Frobenius-norm sentinel ||U_k||_F <= 1.02 ||U_0||_F.
  A2. Default Q = 8 for N_r >= 1024 (matching Q N_r >= 8192 with 4 probes per CV half).
  A3. Strictly m <= 4 (d <= 16: closed-form p0..p12 + single nonconvex family C16), single Sobolev
      ridge kappa_v = 0.35 (kappa_g = 0), Pythagorean zero-cancellation C16 short-circuit
      ||R_16 (c*_16 - c~_12)||_2^2 <= eps_vp * s_R, and accelerated analytical-Jacobian QR-VP solver.
  A4. Lightweight online streaming via warm-started 3-vector block Rayleigh-Ritz (Branch A
      scale-equivariant reuse + recalibration trigger; Branch A+B guarded rank-1 exterior deflation).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
from numpy.polynomial import Chebyshev, Polynomial, chebyshev as ch
from scipy import linalg
from scipy.optimize import least_squares

try:
    import torch
except ImportError:  # Allows pure-NumPy local regression testing without PyTorch
    torch = None

import cheb_stein_rie as real
import paper_circuits as pc

try:
    import bench_large_scale_phase2_gpu as phase2
    import poly_rie_kernels as kernels
except ImportError:
    phase2 = None
    kernels = None


FAMILIES = ("p0", "p1", "p2", "p4", "p8", "p12", "C16")
DEGREE = dict(zip(FAMILIES, (0, 1, 2, 4, 8, 12, 16)))
TIER = dict(zip(FAMILIES, (-1, 0, 1, 2, 3, 4, 4)))
_D, _K = real.build_exact_stein_operators(16)


# ---------------------------------------------------------------------------
# Probes, Shared Gram, and Block-Lanczos Edge Estimation
# ---------------------------------------------------------------------------

def probes(nr: int, q: int, dtype, device, seed: int, law: str | None = None):
    """Unit-modulus probes with E[q q^H] = I_{N_r}."""
    rng = np.random.default_rng(seed)
    is_cplx = bool(dtype.is_complex) if torch is not None and isinstance(dtype, torch.dtype) else np.issubdtype(dtype, np.complexfloating)
    if law is None:
        law = "qpsk" if is_cplx else "rademacher"
    if law == "qpsk":
        values = np.array([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex128)[rng.integers(4, size=(q, nr)).T]
    elif law == "steinhaus":
        values = np.exp(2j * np.pi * rng.random((q, nr)).T)
    elif law == "rademacher":
        values = (2 * rng.integers(2, size=(q, nr)).T - 1).astype(np.float64)
    else:
        raise ValueError(f"Unsupported probe law: {law}")
    if torch is not None and device is not None:
        return torch.as_tensor(np.ascontiguousarray(values), dtype=dtype, device=device)
    return np.ascontiguousarray(values, dtype=dtype)


def form_gram(y, *, tf32: bool = False):
    """Form G_Y = Y Y^H once using single-triangle SYRK on CUDA where available."""
    if y.shape[0] > y.shape[1]:
        y = y.mH
    if y.is_cuda and not y.is_complex():
        if y.dtype == torch.float64 and kernels is not None:
            return kernels.gpu_sym_syrk(y, alpha=1.0, mirror=True)
        if y.dtype == torch.float32 and phase2 is not None:
            return phase2.gpu_sym_syrk_f32(y, alpha=1.0, mirror=True, allow_tf32=tf32)
    return y @ y.mH


def _orthonormalize_2col(w, ref_scale=None):
    """Scale-invariant two-pass Gram-Schmidt for 2-column blocks (no cuSOLVER geqrf, zero host sync)."""
    real_dt = w.real.dtype if w.is_complex() else w.dtype
    tiny = float(torch.finfo(real_dt).tiny)
    rel_tol = 1e-6 if real_dt == torch.float32 else 1e-12

    u0 = w[:, 0]
    n0 = torch.linalg.vector_norm(u0)
    if ref_scale is None:
        thr0 = torch.as_tensor(tiny, dtype=real_dt, device=w.device)
    else:
        thr0 = (rel_tol * ref_scale).clamp_min(tiny)
    q0 = (u0 / n0.clamp_min(tiny)) * (n0 > thr0)

    u1_raw = w[:, 1]
    n1_raw = torch.linalg.vector_norm(u1_raw)
    u1 = u1_raw
    for _ in range(2):
        u1 = u1 - (q0.conj() * u1).sum() * q0
    n1 = torch.linalg.vector_norm(u1)
    n1_ref = torch.maximum(n0, n1_raw) if ref_scale is None else torch.maximum(ref_scale, n0)
    thr1 = (rel_tol * n1_ref).clamp_min(tiny)
    q1 = (u1 / n1.clamp_min(tiny)) * (n1 > thr1)
    return torch.stack((q0, q1), dim=1)


def estimate_edge_lanczos(gram, seed: int, *, steps: int = 8, width: int = 2,
                          margin: float = 1.025, warm_vec=None):
    """Sync-free Block Krylov Rayleigh-Ritz (block Lanczos with full reorth.) on Hermitian PSD G_Y.

    Uses BLAS-only scale-invariant 2-pass Gram-Schmidt for width == 2 (zero cuSOLVER geqrf calls, single host sync at end).
    Returns (B_hat, top_ritz_vec, lambda_max_ritz).
    """
    nr = gram.shape[0]
    rng = np.random.default_rng(seed)
    q_np = rng.standard_normal((nr, width))
    if gram.is_complex():
        q_np = q_np + 1j * rng.standard_normal((nr, width))
    q0 = torch.as_tensor(q_np, dtype=gram.dtype, device=gram.device)
    if warm_vec is not None:
        q0[:, 0] = warm_vec.to(dtype=gram.dtype, device=gram.device)

    if width == 2:
        q_cur = _orthonormalize_2col(q0, ref_scale=None)
        q_all = torch.empty((nr, steps * width), dtype=gram.dtype, device=gram.device)
        z_all = torch.empty((nr, steps * width), dtype=gram.dtype, device=gram.device)
        q_all[:, :width] = q_cur
        for s in range(steps):
            c0 = s * width
            c1 = c0 + width
            z = gram @ q_all[:, c0:c1]
            z_all[:, c0:c1] = z
            if s < steps - 1:
                z_scale = torch.linalg.vector_norm(z)
                q_prev = q_all[:, :c1]
                w = z
                for _ in range(2):
                    w = w - q_prev @ (q_prev.mH @ w)
                q_all[:, c1:c1 + width] = _orthonormalize_2col(w, ref_scale=z_scale)
    else:
        q_cur, _ = torch.linalg.qr(q0, mode="reduced")
        q_blocks = [q_cur]
        z_blocks = []
        for s in range(steps):
            z = gram @ q_blocks[-1]
            z_blocks.append(z)
            if s < steps - 1:
                w = z.clone()
                q_prev = torch.cat(q_blocks, dim=1)
                for _ in range(2):
                    w = w - q_prev @ (q_prev.mH @ w)
                qn, r_qr = torch.linalg.qr(w, mode="reduced")
                if float(torch.abs(torch.diagonal(r_qr)).min()) <= 1e-12 * max(float(torch.abs(torch.diagonal(r_qr)).max()), 1e-300):
                    break
                q_blocks.append(qn)
        q_all = torch.cat(q_blocks, dim=1)
        z_all = torch.cat(z_blocks, dim=1)

    t_mat = (q_all.mH @ z_all).to(dtype=torch.complex128 if gram.is_complex() else torch.float64)
    t_mat = 0.5 * (t_mat + t_mat.mH)
    evals, evecs = torch.linalg.eigh(t_mat)
    lam_max = max(float(evals[-1].real.item()), 0.0)
    top_coeff = evecs[:, -1].to(dtype=q_all.dtype)
    top_vec = q_all @ top_coeff
    real_dt = gram.real.dtype if gram.is_complex() else gram.dtype
    top_vec = top_vec / torch.linalg.vector_norm(top_vec).clamp_min(float(torch.finfo(real_dt).tiny))
    edge = max(margin * float(np.sqrt(lam_max)), 1e-300)
    return edge, top_vec, lam_max


def estimate_edge_power_legacy(y, seed: int, *, steps: int = 12, width: int = 4, margin: float = 1.035):
    """Legacy v7 power iteration on Y for direct regression comparison."""
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((y.shape[1], width))
    if y.is_complex():
        q = q + 1j * rng.standard_normal(q.shape)
    q = torch.as_tensor(q, dtype=y.dtype, device=y.device)
    for _ in range(steps - 1):
        q = torch.linalg.qr(y.mH @ (y @ q), mode="reduced").Q
    yq = y @ q
    return max(margin * float(torch.linalg.eigvalsh(yq.mH @ yq)[-1].clamp_min(0).sqrt()), 1e-15)


# ---------------------------------------------------------------------------
# Shared-Gram Recurrence (with Zero-Cost Norm Sentinel) & Matrix-Free Option
# ---------------------------------------------------------------------------

def probe_recurrence_gram(gram, q_mat, edge: float, degree: int = 16,
                          *, sentinel: float = 1.02, max_restarts: int = 3):
    """Run Chebyshev recurrence W_k = G_Y U_k directly on shared Gram G_Y.

    Monitors ||U_k||_F <= sentinel * ||U_0||_F on-device (only 1-2 host syncs total);
    if triggered (signaling s_1(Y) > edge), bumps edge and restarts.
    Returns (tau_np, u_stack, w_stack, final_edge, sentinel_restarts).
    """
    nr, q = q_mat.shape
    base_norm2 = (q_mat.conj() * q_mat).real.sum()
    thresh2 = (sentinel * sentinel) * base_norm2
    cur_edge = float(edge)
    mid_check = degree // 2 if degree >= 16 else -1

    for restart in range(max_restarts + 1):
        scale = 2.0 / (cur_edge * cur_edge)
        u_list = [q_mat]
        w_list = []
        tau_list = [torch.ones(q, device=gram.device, dtype=gram.real.dtype)]
        max_norm2 = base_norm2.clone()
        exploded = False

        for k in range(degree + 1):
            w_k = gram @ u_list[-1]
            w_list.append(w_k)
            if k < degree:
                step = scale * w_k - u_list[-1]
                u_next = step if k == 0 else 2.0 * step - u_list[-2]
                norm2 = (u_next.conj() * u_next).real.sum()
                max_norm2 = torch.maximum(max_norm2, norm2)
                if k == mid_check:
                    if bool(((max_norm2 > thresh2) | (~torch.isfinite(max_norm2))).item()):
                        exploded = True
                        break
                u_list.append(u_next)
                j = k + 1
                if j == 1:
                    tau_list.append((u_list[0].conj() * u_list[1]).real.mean(dim=0))
                else:
                    a, b = j // 2, (j + 1) // 2
                    tau_list.append(2.0 * (u_list[a].conj() * u_list[b]).real.mean(dim=0) - tau_list[b - a])

        if not exploded:
            if bool(((max_norm2 > thresh2) | (~torch.isfinite(max_norm2))).item()):
                exploded = True
        if not exploded:
            tau_np = torch.stack(tau_list, dim=1).double().cpu().numpy()
            return tau_np, torch.stack(u_list, dim=0), torch.stack(w_list, dim=0), cur_edge, restart
        cur_edge *= 1.08

    raise RuntimeError(f"Chebyshev norm sentinel failed after {max_restarts} edge bumps (edge={cur_edge})")


def probe_recurrence_matrix_free(y, q_mat, edge: float, degree: int = 16):
    """Optional O(d Q N_r N) matrix-free recurrence when only risk scoring is needed."""
    u = [q_mat]
    v = [y.mH @ q_mat]
    scale = 2.0 / (edge * edge)
    tau = [torch.ones(q_mat.shape[1], device=y.device, dtype=y.real.dtype)]
    for j in range(1, degree + 1):
        step = scale * (y @ v[-1]) - u[-1]
        u.append(step if j == 1 else 2.0 * step - u[-2])
        v.append(y.mH @ u[-1])
        if j == 1:
            tau.append((u[0].conj() * u[1]).real.mean(dim=0))
        else:
            a, b = j // 2, (j + 1) // 2
            tau.append(2.0 * (u[a].conj() * u[b]).real.mean(dim=0) - tau[b - a])
    return torch.stack(tau, dim=1).double().cpu().numpy(), torch.stack(v, dim=0)


@dataclass
class Moments:
    gram: np.ndarray
    tau: np.ndarray
    halves: tuple = ()
    min_raw_eig: float = 0.0
    psd_clamped: bool = False


def _psd_project(g: np.ndarray) -> tuple[np.ndarray, float, bool]:
    g = 0.5 * (g + g.T)
    evals, evecs = linalg.eigh(g)
    min_eig = float(evals[0])
    if min_eig >= 0.0:
        return g, min_eig, False
    evals_clamped = np.maximum(evals, 0.0)
    g_psd = (evecs * evals_clamped) @ evecs.T
    g_psd = 0.5 * (g_psd + g_psd.T)
    return g_psd, min_eig, True


def moments_from_gram_recurrence(tau: np.ndarray, u_stack, w_stack, nr: int, q: int) -> Moments:
    """Assemble exact PSD bulk Gram in FP64 via 0.5*(U W^H + W U^H)/(N_r Q)."""
    if not 2 <= q <= tau.shape[0]:
        raise ValueError("Expected at least two probes")
    acc_dtype = torch.complex128 if u_stack.is_complex() else torch.float64

    def gram_slice_dev(start: int, stop: int):
        u_blk = u_stack[:, :, start:stop].reshape(u_stack.shape[0], -1).to(dtype=acc_dtype)
        w_blk = w_stack[:, :, start:stop].reshape(w_stack.shape[0], -1).to(dtype=acc_dtype)
        g_raw = (u_blk @ w_blk.mH).real / (nr * (stop - start))
        return 0.5 * (g_raw + g_raw.T)

    if q < 4:
        g_full, min_eig, clamped = _psd_project(gram_slice_dev(0, q).cpu().numpy())
        return Moments(g_full, tau[:q], (), min_eig, clamped)

    split = q // 2
    stacked = torch.stack((gram_slice_dev(0, split), gram_slice_dev(split, q)), dim=0).cpu().numpy()
    g_a_raw, g_b_raw = stacked[0], stacked[1]
    g_full_raw = (split * g_a_raw + (q - split) * g_b_raw) / q
    g_full, min_eig, clamped = _psd_project(g_full_raw)
    g_a, _, _ = _psd_project(g_a_raw)
    g_b, _, _ = _psd_project(g_b_raw)
    halves = (Moments(g_a, tau[:split]), Moments(g_b, tau[split:q]))
    return Moments(g_full, tau[:q], halves, min_eig, clamped)


def moments_from_matrix_free(tau: np.ndarray, v_stack, nr: int, q: int) -> Moments:
    """Legacy V_stack V_stack^H assembly for regression parity & matrix-free scoring."""
    acc_dtype = torch.complex128 if v_stack.is_complex() else torch.float64

    def gram_slice(start: int, stop: int) -> np.ndarray:
        blk = v_stack[:, :, start:stop].reshape(v_stack.shape[0], -1).to(dtype=acc_dtype)
        return ((blk @ blk.mH).real / (nr * (stop - start))).cpu().numpy()

    if q < 4:
        g = gram_slice(0, q)
        return Moments(g, tau[:q], (), float(linalg.eigvalsh(0.5 * (g + g.T))[0]), False)
    split = q // 2
    a, b = gram_slice(0, split), gram_slice(split, q)
    full = (split * a + (q - split) * b) / q
    return Moments(full, tau[:q], (Moments(a, tau[:split]), Moments(b, tau[split:q])),
                   float(linalg.eigvalsh(0.5 * (full + full.T))[0]), False)


def exact_moments(s: np.ndarray, edge: float, degree: int = 16) -> Moments:
    s = np.asarray(s, dtype=np.float64)
    basis = ch.chebvander(2.0 * (s / edge) ** 2 - 1.0, degree)
    weighted = s[:, None] * basis
    return Moments(weighted.T @ weighted / len(s), basis.mean(axis=0)[None, :])


# ---------------------------------------------------------------------------
# Unified Divergence, Single-Parameter Sobolev Ridge, and Calibration System
# ---------------------------------------------------------------------------

def divergence(tau: np.ndarray, nr: int, nc: int, beta: int, use_ustat: bool = True) -> np.ndarray:
    """Normalized real-coordinate divergence, divided by beta * nr * nc."""
    if beta not in (1, 2):
        raise ValueError("beta must be 1 (real) or 2 (complex)")
    q, width = tau.shape
    mean = tau.mean(axis=0)
    if use_ustat and q > 1:
        total = tau.sum(axis=0)
        products = (np.outer(total, total) - tau.T @ tau) / (q * (q - 1))
    else:
        products = np.outer(mean, mean)
    gamma = nr / nc
    return np.array([
        (1.0 - gamma) * mean[j]
        + (2 - beta) / nc * (_D[j] @ mean[:j + 1])
        + gamma * np.sum(_K[j] * products[:j + 1, :j + 1])
        for j in range(width)
    ], dtype=np.float64)


@dataclass
class System:
    gram: np.ndarray
    rhs: np.ndarray
    bulk_gram: np.ndarray
    bulk_rhs: np.ndarray
    delta: np.ndarray
    constant: float
    edge: float
    scale: float
    tau_mean: np.ndarray

    def score(self, c: np.ndarray, regularized: bool = False) -> float:
        size = len(c)
        g, r = (self.gram, self.rhs) if regularized else (self.bulk_gram, self.bulk_rhs)
        return float(self.constant + c @ (g[:size, :size] @ c - 2.0 * r[:size]))

    def solve(self, degree: int) -> tuple[np.ndarray, np.ndarray]:
        size = degree + 1
        g_sub = self.gram[:size, :size]
        r = linalg.cholesky(g_sub, lower=False)
        c = linalg.cho_solve((r, False), self.rhs[:size])
        return c, r


def build_system(moments: Moments, edge: float, v: float, shape: tuple[int, int], beta: int,
                 *, use_ustat: bool = True, use_ridge: bool = True, kappa_v: float = 0.35,
                 finite_n_ridge: bool = True, q_eff_override: float | None = None) -> System:
    """Build single-frame calibration system with single Sobolev ridge parameter kappa_v."""
    nr, nc = shape
    degree = moments.tau.shape[1] - 1
    delta = divergence(moments.tau, nr, nc, beta, use_ustat=use_ustat)
    bulk = moments.gram
    rhs = bulk[0] - v * delta
    g = 0.5 * (bulk + bulk.T)
    q = q_eff_override if q_eff_override is not None else float(len(moments.tau))
    ridge = np.full(degree + 1, 1e-12, dtype=np.float64)
    if use_ridge and q >= 2:
        inv_q = 0.0 if np.isinf(q) else 1.0 / q
        inv_n = (1.0 / nr) if finite_n_ridge else 0.0
        ridge = ridge + kappa_v * (v * v) * (inv_q + inv_n) / nr * (np.arange(degree + 1) ** 2)
    g = g.copy()
    g.flat[::degree + 2] += ridge
    return System(g, rhs, bulk, rhs, delta, float(bulk[0, 0] - v), float(edge), float(edge),
                  moments.tau.mean(axis=0))


# ---------------------------------------------------------------------------
# m <= 4 Realization: Closed-Form p0..p12 + Accelerated QR-VP C16 + Short-Circuit
# ---------------------------------------------------------------------------

@dataclass
class Fit:
    family: str
    graph: dict
    coef: np.ndarray
    scale: float
    fallback: bool = False
    short_circuited: bool = False
    pyth_gap_p12: float = 0.0
    c16_chol_gap: float = 0.0
    vp_ms: float = 0.0
    sentinel_restarts: int = 0
    min_raw_eig: float = 0.0
    psd_clamped: bool = False
    screened_family: str = ""


def _closed_fit(c: np.ndarray, r: np.ndarray, scale: float) -> tuple[dict, np.ndarray, bool]:
    checks = np.linspace(-1.0, 1.0, 65)
    norm = max(float(np.linalg.norm(c)), 1e-6)
    for eps in (0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 8e-2):
        options = []
        for sign in ((1,) if eps == 0 else (-1, 1)):
            trial = c.copy()
            trial[-1] += sign * eps * norm
            try:
                circuit = pc._compile_projection(trial, scale)
                st = circuit.storage
                values = [st["shift"], st["leading"], st.get("cubic_root", 0.0),
                          *st["factors"], *st["readout8"], *st.get("remainder", ())]
                ref = ch.chebval(checks, trial)
                error = float(np.max(np.abs(circuit._gain(checks, 1, np.multiply) - ref)))
                if np.max(np.abs(values)) <= 1e4 and error <= 1e-5 * max(1.0, np.max(np.abs(ref))):
                    options.append((float(np.linalg.norm(r @ (trial - c))), circuit))
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                continue
        if options:
            best = min(options, key=lambda entry: entry[0])[1]
            return best.storage, best.coefficients, bool(eps)
    raise ArithmeticError(f"Could not realize stable degree-{len(c) - 1} circuit")


# Precompute 17x17 exact Chebyshev-to-monomial and Pascal shift matrices for fast C16 VP initialization
_CHEB_TO_MONO_17 = np.zeros((17, 17), dtype=np.float64)
for _k17 in range(17):
    _e17 = np.zeros(17, dtype=np.float64)
    _e17[_k17] = 1.0
    _p17 = Chebyshev(_e17).convert(kind=Polynomial).coef
    _CHEB_TO_MONO_17[:len(_p17), _k17] = _p17

_BINOM_17 = np.zeros((17, 17), dtype=np.float64)
for _j17 in range(17):
    _BINOM_17[0, _j17] = 1.0
    for _i17 in range(1, _j17 + 1):
        _BINOM_17[_i17, _j17] = _BINOM_17[_i17 - 1, _j17 - 1] + _BINOM_17[_i17, _j17 - 1]


def _initial_params_c16_fast(c17: np.ndarray) -> list[np.ndarray]:
    """Matrix-based equivalent of paper_circuits._initial_parameters without Polynomial object overhead."""
    mono = _CHEB_TO_MONO_17 @ c17
    lead = float(mono[16])
    if lead == 0.0:
        raise ZeroDivisionError("Zero degree-16 leading coefficient")
    shift = float(mono[15] / (16.0 * lead))
    pows = (-shift) ** np.arange(17, dtype=np.float64)
    shifted = np.empty(17, dtype=np.float64)
    for idx in range(17):
        shifted[idx] = float(np.dot(mono[idx:], _BINOM_17[idx, idx:] * pows[:17 - idx]))
    monic = shifted / lead
    octic = pc._square_head(monic)
    residual = monic - np.convolve(octic, octic)
    qa = octic[6] * octic[5] - 2.0 * octic[3]
    qb = 2.0 * residual[3] - octic[6] * residual[5] - octic[5] * residual[6]
    qc = residual[6] * residual[5]
    roots = np.roots([qa, qb, qc])
    positive = [r.real for r in roots if r.real > 1e-10 and abs(r.imag) < 1e-10]
    size = max(abs(octic[4]), np.sqrt(abs(residual[6])), np.sqrt(abs(residual[5])), 1e-2)
    out = []
    for z in positive + [size / 4.0, size, 4.0 * size]:
        s = np.sqrt(z)
        t = (z * octic[6] - residual[6]) / (2.0 * s)
        u = (z * octic[5] - residual[5]) / (2.0 * s)
        out.append(np.r_[shift, octic[:7], s, t, u])
    return out


_VP_C16_C99_SRC = r"""
#include <math.h>
#include <string.h>

#ifdef _WIN32
#define VP_EXPORT __declspec(dllexport)
#else
#define VP_EXPORT
#endif

static int eval_vp17(
    const double *t_pts,
    const double *A17,
    const double *rhs17,
    const double *prm,
    int need_jac,
    double *feat_out,
    double *lin_out,
    double *res_out,
    double *loss_out,
    double *jac_out
) {
    const double h  = prm[0];
    const double p1 = prm[1], p2 = prm[2], p3 = prm[3], p4 = prm[4];
    const double p5 = prm[5], p6 = prm[6], p7 = prm[7];
    const double s  = prm[8], t_d = prm[9], u_d = prm[10];
    const double s2 = s * s;

    double y[17], y2[17], y3[17], y4[17], y5[17], y6[17];
    double oct[17], del[17];
    double feat[17][5];

    for (int i = 0; i < 17; ++i) {
        const double yi = t_pts[i] + h;
        const double yi2 = yi * yi;
        const double yi3 = yi2 * yi;
        const double yi4 = yi2 * yi2;
        const double yi5 = yi4 * yi;
        const double yi6 = yi4 * yi2;
        const double oi = (yi4 * yi4) + p7 * yi6 + p6 * yi5 + p5 * yi4 + p4 * yi3 + p3 * yi2 + p2 * yi + p1;
        const double di = s * yi4 + t_d * yi2 + u_d * yi;
        y[i] = yi; y2[i] = yi2; y3[i] = yi3; y4[i] = yi4; y5[i] = yi5; y6[i] = yi6;
        oct[i] = oi; del[i] = di;
        feat[i][0] = oi * oi - di * di + s2 * oi;
        feat[i][1] = 1.0;
        feat[i][2] = yi;
        feat[i][3] = yi2;
        feat[i][4] = yi4;
        if (!isfinite(feat[i][0])) return -1;
    }

    double des[17][5];
    for (int i = 0; i < 17; ++i) {
        const double *Ai = A17 + i * 17;
        double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0, d4 = 0.0;
        for (int m = 0; m < 17; ++m) {
            const double aim = Ai[m];
            d0 += aim * feat[m][0];
            d1 += aim * feat[m][1];
            d2 += aim * feat[m][2];
            d3 += aim * feat[m][3];
            d4 += aim * feat[m][4];
        }
        des[i][0] = d0; des[i][1] = d1; des[i][2] = d2; des[i][3] = d3; des[i][4] = d4;
    }

    /* Two-pass Modified Gram-Schmidt thin QR: des = Q R (17 x 5) */
    double Q[17][5], R[5][5];
    memset(R, 0, sizeof(R));
    double max_diag = 0.0, min_diag = 1e300;
    for (int k = 0; k < 5; ++k) {
        double v[17];
        for (int i = 0; i < 17; ++i) v[i] = des[i][k];
        for (int pass = 0; pass < 2; ++pass) {
            for (int j = 0; j < k; ++j) {
                double dot = 0.0;
                for (int i = 0; i < 17; ++i) dot += Q[i][j] * v[i];
                R[j][k] += dot;
                for (int i = 0; i < 17; ++i) v[i] -= dot * Q[i][j];
            }
        }
        double nrm2 = 0.0;
        for (int i = 0; i < 17; ++i) nrm2 += v[i] * v[i];
        double nrm = sqrt(nrm2);
        R[k][k] = nrm;
        if (nrm > max_diag) max_diag = nrm;
        if (nrm < min_diag) min_diag = nrm;
        if (nrm <= 1e-30 || !isfinite(nrm)) return -2;
        const double inv = 1.0 / nrm;
        for (int i = 0; i < 17; ++i) Q[i][k] = v[i] * inv;
    }
    if (min_diag <= 1e-12 * (max_diag > 1e-30 ? max_diag : 1e-30)) return -2;

    double qtr[5], lin[5];
    for (int k = 0; k < 5; ++k) {
        double dot = 0.0;
        for (int i = 0; i < 17; ++i) dot += Q[i][k] * rhs17[i];
        qtr[k] = dot;
    }
    for (int k = 4; k >= 0; --k) {
        double acc = qtr[k];
        for (int j = k + 1; j < 5; ++j) acc -= R[k][j] * lin[j];
        lin[k] = acc / R[k][k];
    }

    double loss = 0.0;
    for (int i = 0; i < 17; ++i) {
        double r = des[i][0] * lin[0] + des[i][1] * lin[1] + des[i][2] * lin[2]
                 + des[i][3] * lin[3] + des[i][4] * lin[4] - rhs17[i];
        res_out[i] = r;
        loss += r * r;
    }
    if (!isfinite(loss)) return -1;
    *loss_out = loss;
    for (int k = 0; k < 5; ++k) lin_out[k] = lin[k];
    if (feat_out) memcpy(feat_out, feat, sizeof(feat));
    if (!need_jac) return 0;

    /* Golub-Pereyra analytical Jacobian */
    double df0[17][11], extra_h[17];
    for (int i = 0; i < 17; ++i) {
        const double g_oct = 2.0 * oct[i] + s2;
        const double g_del = -2.0 * del[i];
        const double doct_dh = 8.0 * (y4[i] * y3[i]) + 6.0 * p7 * y5[i] + 5.0 * p6 * y4[i]
                             + 4.0 * p5 * y3[i] + 3.0 * p4 * y2[i] + 2.0 * p3 * y[i] + p2;
        const double ddel_dh = 4.0 * s * y3[i] + 2.0 * t_d * y[i] + u_d;
        df0[i][0]  = g_oct * doct_dh + g_del * ddel_dh;
        df0[i][1]  = g_oct;
        df0[i][2]  = g_oct * y[i];
        df0[i][3]  = g_oct * y2[i];
        df0[i][4]  = g_oct * y3[i];
        df0[i][5]  = g_oct * y4[i];
        df0[i][6]  = g_oct * y5[i];
        df0[i][7]  = g_oct * y6[i];
        df0[i][8]  = g_del * y4[i] + 2.0 * s * oct[i];
        df0[i][9]  = g_del * y2[i];
        df0[i][10] = g_del * y[i];
        extra_h[i] = lin[2] + (2.0 * lin[3]) * y[i] + (4.0 * lin[4]) * y3[i];
    }

    double dd0[17][11], upd[17][11];
    for (int i = 0; i < 17; ++i) {
        const double *Ai = A17 + i * 17;
        double eh_i = 0.0;
        for (int m = 0; m < 17; ++m) eh_i += Ai[m] * extra_h[m];
        for (int c = 0; c < 11; ++c) {
            double acc = 0.0;
            for (int m = 0; m < 17; ++m) acc += Ai[m] * df0[m][c];
            dd0[i][c] = acc;
            upd[i][c] = lin[0] * acc + (c == 0 ? eh_i : 0.0);
        }
    }

    double adj[5][11];
    memset(adj, 0, sizeof(adj));
    for (int c = 0; c < 11; ++c) {
        double acc = 0.0;
        for (int i = 0; i < 17; ++i) acc += res_out[i] * dd0[i][c];
        adj[0][c] = acc;
    }
    double rt_a[17];
    for (int m = 0; m < 17; ++m) {
        double acc = 0.0;
        for (int i = 0; i < 17; ++i) acc += res_out[i] * A17[i * 17 + m];
        rt_a[m] = acc;
    }
    double a2 = 0.0, a3 = 0.0, a4 = 0.0;
    for (int m = 0; m < 17; ++m) {
        a2 += rt_a[m];
        a3 += 2.0 * rt_a[m] * y[m];
        a4 += 4.0 * rt_a[m] * y3[m];
    }
    adj[2][0] = a2; adj[3][0] = a3; adj[4][0] = a4;

    double w[5][11], qtu[5][11];
    for (int k = 0; k < 5; ++k) {
        const double inv_rkk = 1.0 / R[k][k];
        for (int c = 0; c < 11; ++c) {
            double acc = adj[k][c];
            for (int j = 0; j < k; ++j) acc -= R[j][k] * w[j][c];
            w[k][c] = acc * inv_rkk;
        }
    }
    for (int k = 0; k < 5; ++k) {
        for (int c = 0; c < 11; ++c) {
            double acc = w[k][c];
            for (int i = 0; i < 17; ++i) acc += Q[i][k] * upd[i][c];
            qtu[k][c] = acc;
        }
    }
    for (int i = 0; i < 17; ++i) {
        for (int c = 0; c < 11; ++c) {
            double acc = upd[i][c];
            for (int k = 0; k < 5; ++k) acc -= Q[i][k] * qtu[k][c];
            jac_out[i * 11 + c] = acc;
        }
    }
    return 0;
}

static int solve_damped_r11(
    const double R_J[11][11], const double qtr_J[11], const double D[11],
    double lam, double step[11], double *norm_Dp_out, double *dnorm_dlam_out
) {
    double M[22][11], rhs[22];
    double slam = sqrt(lam > 0.0 ? lam : 0.0);
    for (int i = 0; i < 11; ++i) {
        rhs[i] = -qtr_J[i];
        for (int c = 0; c < 11; ++c) M[i][c] = (c >= i) ? R_J[i][c] : 0.0;
    }
    for (int a = 0; a < 11; ++a) {
        rhs[11 + a] = 0.0;
        for (int c = 0; c < 11; ++c) M[11 + a][c] = 0.0;
        double dv = slam * D[a];
        if (dv < 1e-14) dv = 1e-14;
        M[11 + a][a] = dv;
    }
    for (int k = 0; k < 11; ++k) {
        double norm2 = 0.0;
        for (int i = k; i < 22; ++i) norm2 += M[i][k] * M[i][k];
        double norm = sqrt(norm2);
        if (norm <= 1e-30 || !isfinite(norm)) return -1;
        double alpha = (M[k][k] >= 0.0) ? -norm : norm;
        double v0 = M[k][k] - alpha;
        double denom = norm2 - M[k][k] * M[k][k] + v0 * v0;
        if (denom <= 1e-60) continue;
        double inv_v0 = 1.0 / v0, v[22];
        v[k] = 1.0;
        for (int i = k + 1; i < 22; ++i) v[i] = M[i][k] * inv_v0;
        double tau = 2.0 * (v0 * v0) / denom;
        M[k][k] = alpha;
        for (int i = k + 1; i < 22; ++i) M[i][k] = 0.0;
        for (int c = k + 1; c < 11; ++c) {
            double dot = 0.0;
            for (int i = k; i < 22; ++i) dot += v[i] * M[i][c];
            double s = tau * dot;
            for (int i = k; i < 22; ++i) M[i][c] -= s * v[i];
        }
        double dot_r = 0.0;
        for (int i = k; i < 22; ++i) dot_r += v[i] * rhs[i];
        double sr = tau * dot_r;
        for (int i = k; i < 22; ++i) rhs[i] -= sr * v[i];
    }
    for (int k = 10; k >= 0; --k) {
        double acc = rhs[k];
        for (int c = k + 1; c < 11; ++c) acc -= M[k][c] * step[c];
        if (fabs(M[k][k]) <= 1e-30 || !isfinite(M[k][k])) return -1;
        step[k] = acc / M[k][k];
    }
    double dp2 = 0.0;
    for (int a = 0; a < 11; ++a) { double t = D[a] * step[a]; dp2 += t * t; }
    double dp = sqrt(dp2);
    *norm_Dp_out = dp;
    if (dnorm_dlam_out) {
        double w[11], w2 = 0.0;
        if (dp > 1e-30) {
            for (int k = 0; k < 11; ++k) {
                double acc = (D[k] * D[k] * step[k]) / dp;
                for (int j = 0; j < k; ++j) acc -= M[j][k] * w[j];
                w[k] = acc / M[k][k];
                w2 += w[k] * w[k];
            }
        }
        *dnorm_dlam_out = -dp * w2;
    }
    return 0;
}

static void factor_jac_17x11(const double *jac, const double *res, double R_J[11][11], double qtr_J[11]) {
    double A[17][11], r[17];
    for (int i = 0; i < 17; ++i) {
        r[i] = res[i];
        for (int c = 0; c < 11; ++c) A[i][c] = jac[i * 11 + c];
    }
    for (int k = 0; k < 11; ++k) {
        double norm2 = 0.0;
        for (int i = k; i < 17; ++i) norm2 += A[i][k] * A[i][k];
        double norm = sqrt(norm2);
        if (norm <= 1e-30 || !isfinite(norm)) continue;
        double alpha = (A[k][k] >= 0.0) ? -norm : norm;
        double v0 = A[k][k] - alpha;
        double denom = norm2 - A[k][k] * A[k][k] + v0 * v0;
        if (denom <= 1e-60) continue;
        double inv_v0 = 1.0 / v0, v[17];
        v[k] = 1.0;
        for (int i = k + 1; i < 17; ++i) v[i] = A[i][k] * inv_v0;
        double tau = 2.0 * (v0 * v0) / denom;
        A[k][k] = alpha;
        for (int i = k + 1; i < 17; ++i) A[i][k] = 0.0;
        for (int c = k + 1; c < 11; ++c) {
            double dot = 0.0;
            for (int i = k; i < 17; ++i) dot += v[i] * A[i][c];
            double s = tau * dot;
            for (int i = k; i < 17; ++i) A[i][c] -= s * v[i];
        }
        double dot_r = 0.0;
        for (int i = k; i < 17; ++i) dot_r += v[i] * r[i];
        double sr = tau * dot_r;
        for (int i = k; i < 17; ++i) r[i] -= sr * v[i];
    }
    for (int i = 0; i < 11; ++i) {
        qtr_J[i] = r[i];
        for (int c = 0; c < 11; ++c) R_J[i][c] = (c >= i) ? A[i][c] : 0.0;
    }
}

static int more_lm_step(
    const double R_J[11][11], const double qtr_J[11], const double g[11], const double D[11],
    double delta, double *lam_io, double step[11], double *norm_Dp_out
) {
    double dp = 0.0, dphi = 0.0;
    if (solve_damped_r11(R_J, qtr_J, D, 0.0, step, &dp, NULL) == 0 && dp <= 1.1 * delta) {
        *lam_io = 0.0; *norm_Dp_out = dp; return 0;
    }
    double g_invd2 = 0.0;
    for (int a = 0; a < 11; ++a) { double t = g[a] / D[a]; g_invd2 += t * t; }
    double paru = sqrt(g_invd2) / (delta > 1e-30 ? delta : 1e-30);
    if (paru < 1e-12) paru = 1e-12;
    double parl = 0.0, lam = *lam_io;
    if (lam <= parl || lam > paru) {
        lam = 0.001 * paru;
        if (lam < 1e-12) lam = 1e-12;
    }
    int have_step = 0;
    double best_lam = lam, best_dp = 0.0, best_err = 1e300, best_step[11];
    for (int iter = 0; iter < 20; ++iter) {
        if (solve_damped_r11(R_J, qtr_J, D, lam, step, &dp, &dphi) != 0) {
            lam = (lam > 1e-10 ? lam * 10.0 : 1e-8);
            if (lam > paru) paru = lam;
            continue;
        }
        double fp = dp - delta;
        double err = fabs(fp);
        if (!have_step || err < best_err) {
            have_step = 1; best_lam = lam; best_dp = dp; best_err = err;
            memcpy(best_step, step, sizeof(best_step));
        }
        if (err <= 0.1 * delta || (iter > 0 && parl == 0.0 && fp <= 0.0 && lam <= 1e-12)) {
            *lam_io = lam; *norm_Dp_out = dp; return 0;
        }
        if (fp > 0.0) { if (lam > parl) parl = lam; }
        else          { if (lam < paru) paru = lam; }
        if (iter == 19) break;
        double lam_new = (dphi < -1e-30) ? (lam - (dp / delta) * (fp / dphi)) : (0.5 * (parl + paru));
        if (lam_new <= parl || lam_new >= paru) {
            lam_new = (parl > 0.0) ? sqrt(parl * paru) : 0.1 * paru;
            if (lam_new <= parl || lam_new >= paru) lam_new = 0.5 * (parl + paru);
        }
        lam = lam_new;
    }
    if (!have_step) return -1;
    memcpy(step, best_step, sizeof(best_step));
    *lam_io = best_lam; *norm_Dp_out = best_dp;
    return 0;
}

VP_EXPORT int vp_c16_lm_batch(
    const double *t_pts, const double *A17, const double *rhs17,
    const double *starts, int n_starts, int max_starts_run, int max_fev, double tol,
    double *out_prm, double *out_lin, double *out_feat, double *out_loss, int *out_nfev
) {
    int order[32]; double s_loss[32];
    int m_in = n_starts < 32 ? n_starts : 32;
    for (int i = 0; i < m_in; ++i) {
        order[i] = i;
        double feat0[17 * 5], lin0[5], res0[17], l0 = 1e300;
        int rc0 = eval_vp17(t_pts, A17, rhs17, starts + i * 11, 0, feat0, lin0, res0, &l0, NULL);
        s_loss[i] = (rc0 == 0 && fabs(lin0[0]) > 0.0) ? l0 : 1e299;
    }
    for (int i = 1; i < m_in; ++i) {
        int ko = order[i]; double kl = s_loss[i]; int j = i - 1;
        while (j >= 0 && s_loss[j] > kl) { order[j + 1] = order[j]; s_loss[j + 1] = s_loss[j]; --j; }
        order[j + 1] = ko; s_loss[j + 1] = kl;
    }

    int n_run = m_in < max_starts_run ? m_in : max_starts_run;
    double best_loss = 1e300;
    int found = 0, best_nfev = 0;

    for (int r_idx = 0; r_idx < n_run; ++r_idx) {
        int st_idx = order[r_idx];
        double x[11];
        for (int c = 0; c < 11; ++c) x[c] = starts[st_idx * 11 + c];
        double feat[17 * 5], lin[5], res[17], jac[17 * 11], loss = 0.0;
        if (eval_vp17(t_pts, A17, rhs17, x, 1, feat, lin, res, &loss, jac) != 0) continue;
        int nfev = 1;
        if (fabs(lin[0]) > 0.0 && loss < best_loss) {
            best_loss = loss; memcpy(out_prm, x, sizeof(x)); memcpy(out_lin, lin, sizeof(lin));
            memcpy(out_feat, feat, sizeof(feat)); best_nfev = nfev; found = 1;
        }
        double D[11], g[11], dx_n2 = 0.0;
        for (int a = 0; a < 11; ++a) {
            double ga = 0.0;
            for (int i = 0; i < 17; ++i) ga += jac[i * 11 + a] * res[i];
            g[a] = ga; D[a] = 1.0; dx_n2 += x[a] * x[a];
        }
        double xnorm = sqrt(dx_n2);
        double delta = 100.0 * (xnorm > 0.0 ? xnorm : 1.0);
        double lam = 0.0;
        int is_first_step = 1;
        double R_J[11][11], qtr_J[11];
        factor_jac_17x11(jac, res, R_J, qtr_J);

        while (nfev < max_fev) {
            double fnorm = sqrt(loss);
            if (fnorm <= 1e-15) break;
            double gnorm = 0.0;
            for (int a = 0; a < 11; ++a) {
                double cn2_g = 0.0;
                for (int ii = 0; ii < 17; ++ii) cn2_g += jac[ii * 11 + a] * jac[ii * 11 + a];
                double cn = sqrt(cn2_g);
                if (cn > 0.0) { double t = fabs(g[a]) / (fnorm * cn); if (t > gnorm) gnorm = t; }
            }
            if (gnorm <= tol) break;

            double step[11], pnorm = 0.0;
            if (more_lm_step(R_J, qtr_J, g, D, delta, &lam, step, &pnorm) != 0) break;
            int bad = 0; double x_new[11];
            for (int a = 0; a < 11; ++a) {
                x_new[a] = x[a] + step[a];
                if (!isfinite(x_new[a]) || fabs(x_new[a]) > 1e6) bad = 1;
            }
            if (pnorm <= tol * (xnorm + tol)) break;

            double rjs2 = 0.0;
            for (int i = 0; i < 11; ++i) {
                double acc = 0.0;
                for (int c = i; c < 11; ++c) acc += R_J[i][c] * step[c];
                rjs2 += acc * acc;
            }
            double temp1 = rjs2 / loss, temp2 = (lam * pnorm * pnorm) / loss;
            double prered = temp1 + 2.0 * temp2, dirder = -(temp1 + temp2);

            double feat_new[17 * 5], lin_new[5], res_new[17], loss_new = 1e300;
            int rc = bad ? -1 : eval_vp17(t_pts, A17, rhs17, x_new, 0, feat_new, lin_new, res_new, &loss_new, NULL);
            nfev += 1;

            double actred = (rc == 0) ? (1.0 - loss_new / loss) : -1.0;
            double ratio = (prered > 1e-30) ? (actred / prered) : 0.0;

            if (is_first_step) { if (pnorm < delta) delta = pnorm; is_first_step = 0; }
            if (ratio <= 0.25) {
                double temp = (actred >= 0.0) ? 0.5 : (0.5 * dirder / (dirder + 0.5 * actred));
                if (rc != 0 || 0.1 * loss_new >= loss || temp < 0.1) temp = 0.1;
                if (temp > 0.5) temp = 0.5;
                delta = temp * (delta < 10.0 * pnorm ? delta : 10.0 * pnorm);
                lam /= temp;
            } else if (ratio >= 0.75) {
                double d2 = 2.0 * pnorm;
                delta = (lam == 0.0) ? (delta > d2 ? delta : d2) : d2;
                lam *= 0.5;
            } else if (lam == 0.0 && pnorm > 0.5 * delta) {
                delta = 2.0 * pnorm;
            }

            if (rc == 0 && ratio >= 1e-4) {
                memcpy(x, x_new, sizeof(x));
                if (eval_vp17(t_pts, A17, rhs17, x, 1, feat, lin, res, &loss, jac) != 0) break;
                dx_n2 = 0.0;
                for (int a = 0; a < 11; ++a) {
                    double ga = 0.0;
                    for (int i = 0; i < 17; ++i) ga += jac[i * 11 + a] * res[i];
                    g[a] = ga; dx_n2 += x[a] * x[a];
                }
                xnorm = sqrt(dx_n2);
                factor_jac_17x11(jac, res, R_J, qtr_J);
                if (fabs(lin[0]) > 0.0 && loss < best_loss) {
                    best_loss = loss; memcpy(out_prm, x, sizeof(x)); memcpy(out_lin, lin, sizeof(lin));
                    memcpy(out_feat, feat, sizeof(feat)); best_nfev = nfev; found = 1;
                }
                if (fabs(actred) <= tol && prered <= tol && 0.5 * ratio <= 1.0) break;
            }
            if (delta <= tol * (xnorm + tol)) break;
        }
    }
    *out_loss = best_loss; *out_nfev = best_nfev;
    return found ? 0 : -1;
}
"""

_VP_C99_LIB = None
_VP_C99_TRIED = False
_VP_C99_BACKEND = "scipy_qr_lm"


def warmup_vp_c99() -> str:
    """Compile/load the self-contained C99 More trust-region QR-LM VP micro-kernel once."""
    global _VP_C99_LIB, _VP_C99_TRIED, _VP_C99_BACKEND
    if _VP_C99_TRIED:
        return _VP_C99_BACKEND
    _VP_C99_TRIED = True
    try:
        h = hashlib.sha256(_VP_C16_C99_SRC.encode("utf-8")).hexdigest()[:16]
        ext = ".dll" if os.name == "nt" else ".so"
        cache_dir = Path(tempfile.gettempdir()) / "cheb_stein_vp_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        c_path = cache_dir / f"vp_c16_v93_{h}.c"
        lib_path = cache_dir / f"vp_c16_v93_{h}{ext}"
        if not lib_path.is_file():
            c_path.write_text(_VP_C16_C99_SRC, encoding="utf-8")
            cc = shutil.which("gcc") or shutil.which("clang")
            if cc:
                cmd = [cc, "-O3", "-fno-math-errno", "-shared", str(c_path), "-o", str(lib_path)]
            else:
                cmd = [sys.executable, "-m", "ziglang", "cc", "-O3", "-fno-math-errno", "-shared", str(c_path), "-o", str(lib_path)]
            if os.name != "nt":
                cmd.extend(["-fPIC", "-lm"])
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lib = ctypes.CDLL(str(lib_path))
        dbl_p = ctypes.POINTER(ctypes.c_double)
        int_p = ctypes.POINTER(ctypes.c_int)
        lib.vp_c16_lm_batch.argtypes = [
            dbl_p, dbl_p, dbl_p, dbl_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
            dbl_p, dbl_p, dbl_p, dbl_p, int_p,
        ]
        lib.vp_c16_lm_batch.restype = ctypes.c_int
        _VP_C99_LIB = lib
        _VP_C99_BACKEND = "c99_more_tr_lm"
    except Exception:
        _VP_C99_LIB = None
        _VP_C99_BACKEND = "scipy_qr_lm"
    return _VP_C99_BACKEND


def fit_compressed_c16_fast(c16_proj: np.ndarray, R16: np.ndarray, M: float,
                            *, max_fev: int = 80, tol: float = 1e-9, max_starts: int = 2) -> tuple[dict, np.ndarray, float]:
    """Compiled C99 More trust-region QR-LM VP synthesis for C16 (with SciPy thin-QR fallback).

    Eliminates Python/SciPy callback overhead via a self-contained IEEE-754 C99 micro-kernel
    implementing two-pass MGS thin-QR, exact Golub-Pereyra analytical Jacobians, and More (1978)
    Householder trust-region LM (10-20x faster than SciPy with equal or lower compressed loss).
    """
    t_pts = np.ascontiguousarray(real._LOBATTO_17, dtype=np.float64)
    A17 = np.ascontiguousarray(R16 @ real._INV_V17, dtype=np.float64)
    rhs17 = np.ascontiguousarray(R16 @ c16_proj, dtype=np.float64)

    try:
        starts = _initial_params_c16_fast(c16_proj)
    except (IndexError, ValueError, ZeroDivisionError):
        starts = []
    starts.append(np.array([0.0, 1.0 / 128.0, 0.0, -0.25, 0.0, 1.25, 0.0, -2.0, 0.25, 0.1, -0.1]))
    valid_starts = [st for st in starts if np.max(np.abs(st)) <= 1e5 and np.all(np.isfinite(st))]

    if not _VP_C99_TRIED:
        warmup_vp_c99()
    if _VP_C99_LIB is not None and valid_starts:
        st_arr = np.ascontiguousarray(np.vstack(valid_starts), dtype=np.float64)
        out_prm = np.empty(11, dtype=np.float64)
        out_lin = np.empty(5, dtype=np.float64)
        out_feat = np.empty((17, 5), dtype=np.float64)
        out_loss = ctypes.c_double(0.0)
        out_nfev = ctypes.c_int(0)
        dbl_p = ctypes.POINTER(ctypes.c_double)
        rc = _VP_C99_LIB.vp_c16_lm_batch(
            t_pts.ctypes.data_as(dbl_p), A17.ctypes.data_as(dbl_p), rhs17.ctypes.data_as(dbl_p),
            st_arr.ctypes.data_as(dbl_p), st_arr.shape[0], max_starts, max_fev, tol,
            out_prm.ctypes.data_as(dbl_p), out_lin.ctypes.data_as(dbl_p),
            out_feat.ctypes.data_as(dbl_p), ctypes.byref(out_loss), ctypes.byref(out_nfev),
        )
        if rc == 0 and np.isfinite(out_loss.value) and abs(out_lin[0]) > 0.0:
            converted = real._INV_V17 @ (out_feat @ out_lin)
            best_loss = float(np.sum((R16 @ (converted - c16_proj)) ** 2))
            monic = np.r_[out_prm[1:8], 0.0, 1.0]
            factors, readout8 = pc._octic_gates(monic)
            s, t_d, u_d = out_prm[8:]
            gate = dict(degree=16, shift=float(out_prm[0]), leading=float(out_lin[0]), factors=factors,
                        readout8=readout8, delta=[float(s), float(t_d), float(u_d)],
                        affine=out_lin[1:].tolist(), evaluations=int(out_nfev.value),
                        backend="c99_more_tr_lm")
            return gate, converted, best_loss

    # SciPy thin-QR fallback if C compiler unavailable or rank-deficient QR path triggered
    def eval_res(prm: np.ndarray):
        h = prm[0]
        p1, p2, p3, p4, p5, p6, p7 = prm[1:8]
        s, t_d, u_d = prm[8:11]
        y = t_pts + h
        y2 = y * y
        y3 = y2 * y
        y4 = y2 * y2
        y5 = y4 * y
        y6 = y4 * y2
        octic = (y4 * y4) + p7 * y6 + p6 * y5 + p5 * y4 + p4 * y3 + p3 * y2 + p2 * y + p1
        delta = s * y4 + t_d * y2 + u_d * y
        feat = np.empty((17, 5), dtype=np.float64)
        feat[:, 0] = octic * octic - delta * delta + (s * s) * octic
        feat[:, 1] = 1.0
        feat[:, 2] = y
        feat[:, 3] = y2
        feat[:, 4] = y4
        des = A17 @ feat
        q_mat, r_mat = np.linalg.qr(des, mode="reduced")
        diag_r = np.abs(np.diag(r_mat))
        if diag_r.min() > 1e-12 * max(float(diag_r.max()), 1e-30):
            lin = np.linalg.solve(r_mat, q_mat.T @ rhs17)
            res = des @ lin - rhs17
            qr_info = (q_mat, r_mat, True)
        else:
            u, sv, vh = np.linalg.svd(des, full_matrices=False)
            act = sv > 2e-15 * max(float(sv[0]), 1e-300)
            u = u[:, act]
            pinv = (vh[act].T / sv[act]) @ u.T
            lin = pinv @ rhs17
            res = des @ lin - rhs17
            qr_info = (u, pinv, False)
        return res, lin, feat, qr_info, (y, y2, y3, y4, y5, y6, octic, delta, p2, p3, p4, p5, p6, p7, s, t_d, u_d)

    def eval_jac(res: np.ndarray, lin: np.ndarray, qr_info, cache) -> np.ndarray:
        y, y2, y3, y4, y5, y6, octic, delta, p2, p3, p4, p5, p6, p7, s, t_d, u_d = cache
        g_oct = 2.0 * octic + (s * s)
        g_del = -2.0 * delta
        doct_dh = 8.0 * (y4 * y3) + 6.0 * p7 * y5 + 5.0 * p6 * y4 + 4.0 * p5 * y3 + 3.0 * p4 * y2 + 2.0 * p3 * y + p2
        ddel_dh = 4.0 * s * y3 + 2.0 * t_d * y + u_d
        df0 = np.empty((17, 11), dtype=np.float64)
        df0[:, 0] = g_oct * doct_dh + g_del * ddel_dh
        df0[:, 1] = g_oct
        df0[:, 2] = g_oct * y
        df0[:, 3] = g_oct * y2
        df0[:, 4] = g_oct * y3
        df0[:, 5] = g_oct * y4
        df0[:, 6] = g_oct * y5
        df0[:, 7] = g_oct * y6
        df0[:, 8] = g_del * y4 + 2.0 * s * octic
        df0[:, 9] = g_del * y2
        df0[:, 10] = g_del * y
        dd0 = A17 @ df0
        upd = lin[0] * dd0
        upd[:, 0] += A17 @ (lin[2] + (2.0 * lin[3]) * y + (4.0 * lin[4]) * y3)
        adj = np.zeros((5, 11), dtype=np.float64)
        adj[0, :] = res @ dd0
        rt_a = res @ A17
        adj[2, 0] = float(np.sum(rt_a))
        adj[3, 0] = float(2.0 * (rt_a @ y))
        adj[4, 0] = float(4.0 * (rt_a @ y3))
        a_mat, b_mat, is_qr = qr_info
        if is_qr:
            return upd - a_mat @ (a_mat.T @ upd) - a_mat @ np.linalg.solve(b_mat.T, adj)
        return upd - a_mat @ (a_mat.T @ upd) - b_mat.T @ adj

    def fast_score(prm: np.ndarray):
        feat = real._features_and_jac17(t_pts, prm, want_jac=False)
        des = A17 @ feat
        ata = des.T @ des
        ata.flat[::6] += 1e-15 * max(float(np.max(np.diag(ata))), 1.0)
        try:
            lin = np.linalg.solve(ata, des.T @ rhs17)
        except np.linalg.LinAlgError:
            lin, *_ = np.linalg.lstsq(des, rhs17, rcond=None)
        res = des @ lin - rhs17
        return lin, float(res @ res), feat

    scored = []
    for st in valid_starts:
        lin0, loss0, feat0 = fast_score(st)
        scored.append((loss0, st, lin0, feat0))
    scored.sort(key=lambda x: x[0])

    state = {"x": None, "v": None}

    def f_cb(prm: np.ndarray) -> np.ndarray:
        if state["x"] is None or not np.array_equal(prm, state["x"]):
            state["x"] = prm.copy()
            state["v"] = eval_res(prm)
        return state["v"][0]

    def j_cb(prm: np.ndarray) -> np.ndarray:
        f_cb(prm)
        res, lin, _, qr_info, cache = state["v"]
        return eval_jac(res, lin, qr_info, cache)

    best_loss, best_choice = np.inf, None
    for _, st, lin0, feat0 in scored[:max_starts]:
        if abs(lin0[0]) > 0:
            c0 = real._INV_V17 @ (feat0 @ lin0)
            loss_c0 = float(np.sum((R16 @ (c0 - c16_proj)) ** 2))
            if loss_c0 < best_loss:
                best_loss, best_choice = loss_c0, (st, lin0, c0, 0)
        res_lm = least_squares(f_cb, st, jac=j_cb, method="lm",
                               max_nfev=45, ftol=tol, xtol=tol, gtol=tol)
        f_cb(res_lm.x)
        lin1 = state["v"][1].copy()
        feat1 = state["v"][2]
        if abs(lin1[0]) > 0:
            c1 = real._INV_V17 @ (feat1 @ lin1)
            loss_c1 = float(np.sum((R16 @ (c1 - c16_proj)) ** 2))
            if loss_c1 < best_loss:
                best_loss, best_choice = loss_c1, (res_lm.x, lin1, c1, int(res_lm.nfev))

    if best_choice is None:
        return real.fit_compressed_c16(c16_proj, R16, M)
    prm, lin, converted, nfev = best_choice
    monic = np.r_[prm[1:8], 0.0, 1.0]
    factors, readout8 = pc._octic_gates(monic)
    s, t_d, u_d = prm[8:]
    gate = dict(degree=16, shift=float(prm[0]), leading=float(lin[0]), factors=factors,
                readout8=readout8, delta=[float(s), float(t_d), float(u_d)],
                affine=lin[1:].tolist(), evaluations=nfev, backend="scipy_qr_lm")
    return gate, converted, best_loss


def realize(system: System, family: str, *, fast_vp: bool = True) -> Fit:
    degree = DEGREE[family]
    c, r = system.solve(degree)
    fallback = False
    vp_ms = 0.0
    chol_gap = 0.0
    if family == "p0":
        graph = {"kind": "const", "power": c.tolist()}
    elif family in ("p1", "p2", "p4"):
        graph = real.compile_low_tier_graph(c, system.scale, TIER[family])
    elif family in ("p8", "p12"):
        graph, c, fallback = _closed_fit(c, r, system.scale)
    elif family == "C16":
        t0 = time.perf_counter()
        if fast_vp:
            graph, c_fit, chol_gap = fit_compressed_c16_fast(c, r, system.scale)
        else:
            graph, c_fit, chol_gap = real.fit_compressed_c16(c, r, system.scale)
        vp_ms = (time.perf_counter() - t0) * 1e3
        c = c_fit
    else:
        raise ValueError(f"Unsupported m<=4 family: {family}")
    return Fit(family, graph, c, system.scale, fallback=fallback, c16_chol_gap=chol_gap, vp_ms=vp_ms)


def screen(full: System, halves: tuple[System, System] | tuple,
           *, eps_tier: float = 0.001, eps_deg: float = 0.0005) -> tuple[str, dict[int, float]]:
    """Split-probe CV-SURE screening strictly over m <= 4 candidates."""
    a, b = halves if halves else (full, full)
    degrees = (0, 1, 2, 4, 8, 12, 16)
    scores = {d: 0.5 * (b.score(a.solve(d)[0]) + a.score(b.solve(d)[0])) for d in degrees}
    best = min(scores.values())
    s_r = max(best, 1e-3)
    for family in FAMILIES[:6]:
        sc = scores[DEGREE[family]]
        if sc <= best + eps_tier * s_r and (family != "p12" or scores[16] >= sc - eps_deg * s_r):
            return family, scores
    return "C16", scores


def select(full: System, halves: tuple[System, System] | tuple,
           *, eps_tier: float = 0.001, eps_deg: float = 0.0005,
           eps_vp: float = 0.0005, use_short_circuit: bool = True,
           fast_vp: bool = True, realized: dict | None = None) -> tuple[Fit, dict[int, float]]:
    """Select tier via CV-SURE + exact Pythagorean zero-cancellation C16 short-circuit."""
    family, scores = screen(full, halves, eps_tier=eps_tier, eps_deg=eps_deg)
    cache = {} if realized is None else realized

    if family != "C16":
        if family not in cache:
            cache[family] = realize(full, family, fast_vp=fast_vp)
        fit_out = cache[family]
        fit_out.screened_family = family
        return fit_out, scores

    # Exact Pythagorean gap ||R_16 (c*_16 - c~_12)||_2^2 >= 0 (Theorem 3(2), zero cancellation!)
    c16_star, r16 = full.solve(16)
    if "p12" not in cache:
        cache["p12"] = realize(full, "p12", fast_vp=fast_vp)
    fit12 = cache["p12"]
    c12_pad = np.zeros(17, dtype=np.float64)
    c12_pad[:13] = fit12.coef
    pyth_gap = float(np.sum((r16 @ (c16_star - c12_pad)) ** 2))
    s_r = max(min(scores.values()), 1e-3)

    if use_short_circuit and pyth_gap <= eps_vp * s_r:
        out = Fit("p12", fit12.graph, fit12.coef, fit12.scale,
                  fallback=fit12.fallback, short_circuited=True, pyth_gap_p12=pyth_gap,
                  screened_family="C16")
        return out, scores

    if "C16" not in cache:
        cache["C16"] = realize(full, "C16", fast_vp=fast_vp)
    fit16 = cache["C16"]
    fit16.pyth_gap_p12 = pyth_gap
    fit16.screened_family = "C16"
    # Safety check in full-probe regularized metric: never deploy worse than closed-form p12
    if fit16.c16_chol_gap > pyth_gap:
        out = Fit("p12", fit12.graph, fit12.coef, fit12.scale,
                  fallback=fit12.fallback, short_circuited=False, pyth_gap_p12=pyth_gap,
                  vp_ms=fit16.vp_ms, screened_family="C16")
        return out, scores
    return fit16, scores


# ---------------------------------------------------------------------------
# End-to-End Shared-Gram Calibrate + Apply
# ---------------------------------------------------------------------------

def calibrate_from_gram(gram, y_shape: tuple[int, int], v: float, seed: int,
                        *, q: int = 8, family: str | None = None,
                        probe_law: str | None = None, edge: float | None = None,
                        warm_vec=None, lanczos_steps: int = 8, lanczos_width: int = 2,
                        lanczos_margin: float = 1.025, eps_vp: float = 0.0005,
                        use_short_circuit: bool = True, fast_vp: bool = True,
                        use_ustat: bool = True, use_ridge: bool = True,
                        kappa_v: float = 0.35):
    """Calibrate m <= 4 denoiser directly from shared Gram G_Y = Y Y^H."""
    nr, nc = y_shape
    if nr > nc:
        nr, nc = nc, nr
    degree = DEGREE[family] if family else 16
    if edge is None:
        edge, top_vec, _ = estimate_edge_lanczos(
            gram, seed, steps=lanczos_steps, width=lanczos_width,
            margin=lanczos_margin, warm_vec=warm_vec)
    else:
        top_vec = warm_vec
    p_mat = probes(nr, q, gram.dtype, gram.device, seed + 1, probe_law)
    tau, u_stack, w_stack, final_edge, restarts = probe_recurrence_gram(gram, p_mat, edge, degree)
    mom = moments_from_gram_recurrence(tau, u_stack, w_stack, nr, q)
    beta = 2 if gram.is_complex() else 1
    full = build_system(mom, final_edge, v, (nr, nc), beta,
                        use_ustat=use_ustat, use_ridge=use_ridge, kappa_v=kappa_v)
    if family:
        fit = realize(full, family, fast_vp=fast_vp)
        scores = {}
    else:
        halves = tuple(
            build_system(h, final_edge, v, (nr, nc), beta,
                         use_ustat=use_ustat, use_ridge=use_ridge, kappa_v=kappa_v)
            for h in mom.halves
        )
        fit, scores = select(full, halves, eps_vp=eps_vp,
                             use_short_circuit=use_short_circuit, fast_vp=fast_vp)
    fit.sentinel_restarts = restarts
    fit.min_raw_eig = mom.min_raw_eig
    fit.psd_clamped = mom.psd_clamped
    return fit, full, top_vec, scores


def _apply_from_gram_cuda_f64(y, gram, scale: float, program: dict):
    """Single-triangle CUDA FP64 evaluation reusing precomputed G_Y = Y Y^T."""
    kind = program.get("kind", "circuit_storage")
    if kind == "const":
        return float(program["power"][0]) * y
    scale2 = 2.0 / (scale * scale)
    h = float(program.get("shift", 0.0))
    t = kernels._gpu_lincomb3(h - 1.0, scale2, gram, 0.0, gram, 0.0, gram)

    if kind == "affine":
        a0, a1 = program["power"]
        gain = kernels._gpu_lincomb3(float(a0), float(a1), t, 0.0, t, 0.0, t, out=t)
        return kernels._gpu_sym_right_matmul(gain, y)
    if kind == "square":
        c0, c1, c2 = program["power"]
        t2 = kernels.gpu_sym_syrk(t, alpha=1.0, mirror=True)
        gain = kernels._gpu_lincomb3(float(c0), float(c1), t, float(c2), t2, 0.0, t2, out=t2)
        return kernels._gpu_sym_right_matmul(gain, y)
    if kind == "quartic":
        c = program["power"]
        t2 = kernels.gpu_sym_syrk(t, alpha=1.0, mirror=True)
        if abs(c[3]) <= 1e-12:
            z2 = kernels.gpu_sym_syrk(t2, alpha=float(c[4]), mirror=True)
        else:
            rhs = kernels._gpu_lincomb3(0.0, float(c[3]), t, float(c[4]), t2, 0.0, t2)
            z2 = kernels.gpu_sym_commuting_product(t2, rhs)
        gain = kernels._gpu_lincomb3(float(c[0]), float(c[1]), t, float(c[2]), t2, 1.0, z2, out=z2)
        return kernels._gpu_sym_right_matmul(gain, y)

    y2 = kernels.gpu_sym_syrk(t, alpha=1.0, mirror=True)
    y4 = kernels.gpu_sym_syrk(y2, alpha=1.0, mirror=True)
    r, l_f, m_f, n_f = program["factors"]
    b0, b1, b2, b4 = program["readout8"]
    f1 = kernels._gpu_lincomb3(0.0, 1.0, y4, float(r), y2, float(m_f), t)
    f2 = kernels._gpu_lincomb3(0.0, 1.0, y4, float(l_f), y2, float(n_f), t)
    q = kernels.gpu_sym_commuting_product(f1, f2)
    kernels._gpu_lincomb5(float(b0), 1.0, q, float(b1), t, float(b2), y2, float(b4), y4, 0.0, y4, out=q)
    deg = int(program.get("degree", 0))
    if deg == 8 or kind == "SSM8":
        gain = kernels._gpu_lincomb3(0.0, float(program["leading"]), q, 0.0, q, 0.0, q, out=f1)
    elif deg == 12 or kind == "SSMM12":
        z = float(program.get("cubic_root", program.get("divisor_linear", 0.0)))
        a0, a1, a2 = program["remainder"]
        lead = float(program["leading"])
        kernels._gpu_lincomb3(0.0, 1.0, y4, z, t, 0.0, t, out=f1)
        kernels.gpu_sym_commuting_product(q, f1, out=f2)
        gain = kernels._gpu_lincomb3(lead * float(a0), lead, f2, lead * float(a1), t, lead * float(a2), y2, out=f1)
    else:
        s_d, t_d, u_d = program["delta"]
        kernels._gpu_lincomb5(0.0, 1.0, q, -float(s_d), y4, -float(t_d), y2, -float(u_d), t, 0.0, t, out=f1)
        kernels._gpu_lincomb5(0.0, 1.0, q, float(s_d), y4, float(t_d), y2, float(u_d), t, 0.0, t, out=f2)
        z4 = kernels.gpu_sym_commuting_product(f1, f2)
        if "affine" in program:
            a0, a1, a2, a4 = program["affine"]
            lead = float(program["leading"])
            gain = kernels._gpu_lincomb5(
                float(a0), lead, z4, lead * float(s_d * s_d), q, float(a1), t, float(a2), y2, float(a4), y4, out=f1)
        else:
            a0, b_c, c_c, e_c, wm, wt = program["readout"]
            gain = kernels._gpu_lincomb5(float(a0), float(wt), z4, float(wm), q, float(b_c), t, float(c_c), y2, float(e_c), y4, out=f1)
    return kernels._gpu_sym_right_matmul(gain, y)


def _apply_from_gram_cuda_f32(y, gram, scale: float, program: dict, *, allow_tf32: bool = False):
    """Single-triangle CUDA FP32/TF32 evaluation reusing precomputed G_Y = Y Y^T."""
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
    try:
        kind = program.get("kind", "circuit_storage")
        if kind == "const":
            return float(program["power"][0]) * y
        scale2 = 2.0 / (scale * scale)
        h = float(program.get("shift", 0.0))
        t = phase2._lincomb3_f32(h - 1.0, scale2, gram, 0.0, gram, 0.0, gram)

        if kind == "affine":
            a0, a1 = program["power"]
            gain = phase2._lincomb3_f32(float(a0), float(a1), t, 0.0, t, 0.0, t, out=t)
            return torch.mm(gain.T, y) if y.is_contiguous() else gain @ y
        if kind == "square":
            c0, c1, c2 = program["power"]
            t2 = phase2.gpu_sym_syrk_f32(t, alpha=1.0, mirror=True, allow_tf32=allow_tf32)
            gain = phase2._lincomb3_f32(float(c0), float(c1), t, float(c2), t2, 0.0, t2, out=t2)
            return torch.mm(gain.T, y) if y.is_contiguous() else gain @ y
        if kind == "quartic":
            c = program["power"]
            t2 = phase2.gpu_sym_syrk_f32(t, alpha=1.0, mirror=True, allow_tf32=allow_tf32)
            if abs(c[3]) <= 1e-12:
                z2 = phase2.gpu_sym_syrk_f32(t2, alpha=float(c[4]), mirror=True, allow_tf32=allow_tf32)
            else:
                w = phase2._lincomb3_f32(0.0, float(c[3]), t, float(c[4]), t2, 0.0, t2)
                z2 = phase2._gpu_sym_comm_f32(t2, w, allow_tf32=allow_tf32, use_syrkx=False)
                del w
            gain = phase2._lincomb3_f32(float(c[0]), float(c[1]), t, float(c[2]), t2, 1.0, z2, out=z2)
            return torch.mm(gain.T, y) if y.is_contiguous() else gain @ y

        y2 = phase2.gpu_sym_syrk_f32(t, alpha=1.0, mirror=True, allow_tf32=allow_tf32)
        y4 = phase2.gpu_sym_syrk_f32(y2, alpha=1.0, mirror=True, allow_tf32=allow_tf32)
        r_f, l_f, m_f, n_f = program["factors"]
        b0, b1, b2, b4 = program["readout8"]
        u_fac = phase2._lincomb3_f32(0.0, 1.0, y4, float(r_f), y2, float(m_f), t)
        v_fac = phase2._lincomb3_f32(0.0, 1.0, y4, float(l_f), y2, float(n_f), t)
        z3 = phase2._gpu_sym_comm_f32(u_fac, v_fac, allow_tf32=allow_tf32, use_syrkx=False)
        del u_fac, v_fac
        q = phase2._lincomb5_f32(float(b0), 1.0, z3, float(b1), t, float(b2), y2, float(b4), y4, 0.0, y4, out=z3)
        deg = int(program.get("degree", 0))
        if deg == 8 or kind == "SSM8":
            gain = phase2._lincomb3_f32(0.0, float(program["leading"]), q, 0.0, q, 0.0, q, out=q)
        elif deg == 12 or kind == "SSMM12":
            root_c = float(program.get("cubic_root", program.get("divisor_linear", 0.0)))
            a0, a1, a2 = program["remainder"]
            w4 = phase2._lincomb3_f32(0.0, 1.0, y4, root_c, t, 0.0, t)
            z4 = phase2._gpu_sym_comm_f32(w4, q, allow_tf32=allow_tf32, use_syrkx=False)
            del w4
            lead = float(program["leading"])
            gain = phase2._lincomb3_f32(lead * float(a0), lead, z4, lead * float(a1), t, lead * float(a2), y2, out=z4)
        else:
            s_d, t_d, u_d = program["delta"]
            d_mat = phase2._lincomb3_f32(0.0, float(s_d), y4, float(t_d), y2, float(u_d), t)
            q_m = phase2._lincomb3_f32(0.0, 1.0, q, -1.0, d_mat, 0.0, d_mat)
            q_p = phase2._lincomb3_f32(0.0, 1.0, q, 1.0, d_mat, 0.0, d_mat, out=d_mat)
            z4 = phase2._gpu_sym_comm_f32(q_m, q_p, allow_tf32=allow_tf32, use_syrkx=False)
            del q_m, q_p
            if "affine" in program:
                a0, a1, a2, a4 = program["affine"]
                lead = float(program["leading"])
                gain = phase2._lincomb5_f32(
                    float(a0), lead, z4, lead * float(s_d * s_d), q, float(a1), t, float(a2), y2, float(a4), y4, out=z4)
            else:
                a0, b_c, c_c, e_c, wm, wt = program["readout"]
                gain = phase2._lincomb5_f32(
                    float(a0), float(wt), z4, float(wm), q, float(b_c), t, float(c_c), y2, float(e_c), y4, out=z4)
        return torch.mm(gain.T, y) if y.is_contiguous() else gain @ y
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def _generic_apply_from_gram(y, gram, scale: float, g: dict):
    """Hermitian/real generic evaluation reusing G_Y = Y Y^H (m <= 4)."""
    kind = g.get("kind", "")
    if kind == "const":
        return float(g["power"][0]) * y
    t = gram * (2.0 / (scale * scale))
    t.diagonal().add_(float(g.get("shift", 0.0)) - 1.0)

    def diag(val, a):
        a.diagonal().add_(float(val))
        return a

    if kind == "affine":
        a0, a1 = g["power"]
        return diag(a0, float(a1) * t) @ y
    t2 = t @ t
    if kind == "square":
        a0, a1, a2 = g["power"]
        return diag(a0, float(a1) * t + float(a2) * t2) @ y
    if kind == "quartic":
        a0, a1, a2, a3, a4 = g["power"]
        return diag(a0, t2 @ (float(a4) * t2 + float(a3) * t) + float(a2) * t2 + float(a1) * t) @ y
    t4 = t2 @ t2
    a, b, c, d = g["factors"]
    b0, b1, b2, b4 = g["readout8"]
    q = diag(b0, (t4 + float(a) * t2 + float(c) * t) @ (t4 + float(b) * t2 + float(d) * t)
             + float(b4) * t4 + float(b2) * t2 + float(b1) * t)
    deg = int(g.get("degree", 0))
    if deg == 8 or kind == "SSM8":
        return (float(g["leading"]) * q) @ y
    if deg == 12 or kind == "SSMM12":
        a0, a1, a2 = g["remainder"]
        z = float(g.get("cubic_root", g.get("divisor_linear", 0.0)))
        return (float(g["leading"]) * diag(a0, (t4 + z * t) @ q + float(a2) * t2 + float(a1) * t)) @ y
    d4, d2, d1 = g["delta"]
    a0, a1, a2, a4 = g["affine"]
    lead = float(g["leading"])
    diff = float(d4) * t4 + float(d2) * t2 + float(d1) * t
    return diag(a0, lead * ((q - diff) @ (q + diff) + float(d4 * d4) * q)
                + float(a4) * t4 + float(a2) * t2 + float(a1) * t) @ y


def apply(y, fit: Fit, *, gram=None, scale_override: float | None = None, tf32: bool = False):
    """Evaluate m <= 4 denoiser reusing precomputed shared Gram G_Y when provided."""
    if y.shape[0] > y.shape[1]:
        return apply(y.mH, fit, gram=gram, scale_override=scale_override, tf32=tf32).mH
    sc = float(fit.scale if scale_override is None else scale_override)
    if gram is None:
        gram = form_gram(y, tf32=tf32)
    if y.is_complex():
        return _generic_apply_from_gram(y, gram, sc, fit.graph)
    if y.is_cuda and y.dtype == torch.float64 and kernels is not None:
        return _apply_from_gram_cuda_f64(y, gram, sc, fit.graph)
    if y.is_cuda and y.dtype == torch.float32 and phase2 is not None:
        return _apply_from_gram_cuda_f32(y, gram, sc, fit.graph, allow_tf32=tf32)
    return _generic_apply_from_gram(y, gram, sc, fit.graph)


def denoise(y, v: float, seed: int, *, q: int = 8, family: str | None = None,
            probe_law: str | None = None, tf32: bool = False,
            eps_vp: float = 0.0005, use_short_circuit: bool = True, fast_vp: bool = True):
    """Full single-frame shared-Gram denoise: 1 Gram + Lanczos + probe recur + m<=4 apply."""
    transposed = y.shape[0] > y.shape[1]
    y_work = y.mH if transposed else y
    gram = form_gram(y_work, tf32=tf32)
    fit, full, top_vec, scores = calibrate_from_gram(
        gram, y_work.shape, v, seed, q=q, family=family, probe_law=probe_law,
        eps_vp=eps_vp, use_short_circuit=use_short_circuit, fast_vp=fast_vp)
    x_hat = apply(y_work, fit, gram=gram, tf32=tf32)
    return (x_hat.mH if transposed else x_hat), fit, full, top_vec, scores


# ---------------------------------------------------------------------------
# Lightweight Streaming Extensions (A: Scale-Equivariant; A+B: Guarded Rank-1 Deflation)
# ---------------------------------------------------------------------------

def streaming_monitor_3vec(gram_k, u_prev, seed: int, *, steps: int = 4):
    """3-vector block Rayleigh-Ritz (1 warm-started + 2 fresh random) on G_{Y,k}.

    Safely detects orthogonal top-direction swaps and returns (s1_hat, s2_hat, u1_hat).
    """
    nr = gram_k.shape[0]
    rng = np.random.default_rng(seed)
    q_np = rng.standard_normal((nr, 3))
    if gram_k.is_complex():
        q_np = q_np + 1j * rng.standard_normal((nr, 3))
    q0 = torch.as_tensor(q_np, dtype=gram_k.dtype, device=gram_k.device)
    if u_prev is not None:
        q0[:, 0] = u_prev.to(dtype=gram_k.dtype, device=gram_k.device)
    q_cur, _ = torch.linalg.qr(q0, mode="reduced")
    q_blocks = [q_cur]
    z_blocks = []
    for s in range(steps):
        z = gram_k @ q_blocks[-1]
        z_blocks.append(z)
        if s < steps - 1:
            w = z.clone()
            q_prev = torch.cat(q_blocks, dim=1)
            for _ in range(2):
                w = w - q_prev @ (q_prev.mH @ w)
            qn, r_qr = torch.linalg.qr(w, mode="reduced")
            if float(torch.abs(torch.diagonal(r_qr)).min()) <= 1e-12 * max(float(torch.abs(torch.diagonal(r_qr)).max()), 1.0):
                break
            q_blocks.append(qn)
    q_all = torch.cat(q_blocks, dim=1)
    z_all = torch.cat(z_blocks, dim=1)
    t_mat = (q_all.mH @ z_all).to(dtype=torch.complex128 if gram_k.is_complex() else torch.float64)
    t_mat = 0.5 * (t_mat + t_mat.mH)
    evals, evecs = torch.linalg.eigh(t_mat)
    s1 = float(np.sqrt(max(float(evals[-1].real), 0.0)))
    s2 = float(np.sqrt(max(float(evals[-2].real), 0.0))) if len(evals) >= 2 else 0.0
    u1 = q_all @ evecs[:, -1].to(dtype=q_all.dtype)
    n1 = float(torch.linalg.vector_norm(u1))
    if n1 > 0:
        u1 = u1 / n1
    return s1, s2, u1


def streaming_step(y_k, gram_k, fit1: Fit, tau1: np.ndarray, v: float,
                   u_prev, seed: int, *, mode: str = "branch_a",
                   delta_recal: float = 0.15, gap_ratio: float = 1.08,
                   eta_s2: float = 0.03, recal_fn=None, tf32: bool = False,
                   trace: dict | None = None):
    """Execute one lightweight streaming frame under mode in {'fixed', 'branch_a', 'branch_ab'}.

    Returns (x_hat, action_tag, new_u_prev, new_fit, new_tau).
    """
    if mode == "fixed":
        return apply(y_k, fit1, gram=gram_k, tf32=tf32), "fixed", u_prev, fit1, tau1

    s1, s2, u1 = streaming_monitor_3vec(gram_k, u_prev, seed, steps=4)
    b1 = fit1.scale

    # Case 1: strictly inside calibrated support (with small Ritz-lower-bound cushion)
    if 1.015 * s1 <= b1:
        return apply(y_k, fit1, gram=gram_k, tf32=tf32), "reuse", u1, fit1, tau1

    # Case 2 (Branch A+B only): heuristic Ritz trigger for isolated outlier strictly outside B1 (w > 1)
    if mode == "branch_ab" and s1 > 1.02 * b1 and s1 >= gap_ratio * max(s2, 1e-12) and (1.0 + eta_s2) * s2 <= b1:
        nr, nc = y_k.shape
        # Exact rank-1 orthogonal deflation: Y_def = (I - u1 u1^H) Y
        # Verify Ritz eigenpair residual r1 = ||G_k u1 - lam1 u1||_2 / lam1 before deflating.
        u1_col = u1[:, None]
        gu1 = gram_k @ u1_col
        lam1 = float((u1_col.mH @ gu1).real.item())
        r1 = float(torch.linalg.vector_norm(gu1 - lam1 * u1_col).item()) / max(lam1, 1e-15)
        r1_before = r1
        polish_steps = 0
        if r1 > 1e-3:
            for _ in range(20):
                nrm = float(torch.linalg.vector_norm(gu1).item())
                if nrm <= 0.0:
                    break
                polish_steps += 1
                u1_col = gu1 / nrm
                gu1 = gram_k @ u1_col
                lam1 = float((u1_col.mH @ gu1).real.item())
                r1 = float(torch.linalg.vector_norm(gu1 - lam1 * u1_col).item()) / max(lam1, 1e-15)
                if r1 <= 1e-3:
                    break
            u1 = u1_col[:, 0]
            s1 = float(np.sqrt(max(lam1, 0.0)))
        accepted = (r1 <= 1e-2 and s1 > 1.02 * b1)
        if trace is not None:
            trace["branch_b_triggered"] = True
            trace["r1_before"] = r1_before
            trace["r1_after"] = r1
            trace["polish_steps"] = polish_steps
            trace["accepted"] = accepted
        if accepted:
            f_out = float(real.exterior_stieltjes_from_cheb_moments(
                np.array([s1], dtype=np.float64), tau1, b1, v, nr / nc)[0])
            v1_scaled = u1_col.mH @ y_k  # 1 x nc
            y_def = y_k - u1_col @ v1_scaled
            g_def = gram_k - u1_col @ gu1.mH - gu1 @ u1_col.mH + lam1 * (u1_col @ u1_col.mH)
            x_bulk = apply(y_def, fit1, gram=g_def, tf32=tf32)
            x_hat = x_bulk + (f_out / max(s1, 1e-15)) * (u1_col @ v1_scaled)
            return x_hat, "deflate_b", u1, fit1, tau1

    # Case 3: large drift beyond trigger -> recalibrate on shared gram_k
    if s1 > (1.0 + delta_recal) * b1 and recal_fn is not None:
        new_fit, new_full, new_u = recal_fn(gram_k, u1)
        x_hat = apply(y_k, new_fit, gram=gram_k, tf32=tf32)
        return x_hat, "recal", new_u, new_fit, new_full.tau_mean

    # Case 4 (Safe default Branch A): scale-equivariant domain rescaling B_k = 1.02 * s1
    bk = max(b1, 1.02 * s1)
    x_hat = apply(y_k, fit1, gram=gram_k, scale_override=bk, tf32=tf32)
    return x_hat, "rescale_a", u1, fit1, tau1
