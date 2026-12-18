"""v9 Unified A100/H100 Large-Scale (N_r >= 3072) Cheb-Stein Experiments (etier=0.001, m<=4).

Suites:
  V0: Regression & Parity Gate (Candes real/complex, v7 vs v8 shared-Gram <1e-13,
      8-step block-2 Lanczos vs Power coverage on gapless MP + bulk priors,
      fast QR-VP C16 parity, FP32 single-triangle eigh parity).
  V1: Calibration, Q*N_r Collapse (Fig. 1a), m<=4 Tier Frontier (Fig. 1b),
      and Ridge / U-Statistic Leave-One-Out Ablations (Supplement).
  V2: Real Accuracy Benchmarks — Continuous Noise Sweep v in [0.005, 1.00] (Fig. 2a-b),
      6-Prior 1024^2 + Rectangular 1024x2048 Table I, Non-Gaussian 4th-Moment +
      Student-t3 & Variance-Mismatch Robustness (Fig. 2c), Effective-Rank & Spiked
      Boundary (Fig. 2c/d), C16 Pythagorean Short-Circuit Analysis, and Compact
      Supplement m=5 Negative-Result Reference Table.
  V3: A100 End-to-End Sub-Stage Timing Breakdown (512^2 crossover + 1024^2..16384^2
      FP64 + 16384^2/24576^2 FP32/TF32 + 4096x16384 FP64, median + P95, Fig. 3a)
      and Shared-Gram Mixed-Precision & Cholesky Stability Audit (Fig. 3b).
  V4: Complex Correlated Massive-MIMO (beta=2, 1024^2 & 1024x2048, v in {0.05,0.15,0.30},
      Gaussian/Laplace/Uniform, paired MSE + same-device A100 speedup, Fig. 4 + Table II).
  V5: Supplement S-II/S-III Lightweight Streaming Benchmark (1024^2, K=16 frames,
      4 scenarios incl. orthogonal top-direction swap, 6 matched-m<=4 policies + timing).
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
from time import perf_counter
import traceback
import zipfile
import zlib

THREADS = 4
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = str(THREADS)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
from numpy.polynomial import chebyshev as ch
import scipy
from scipy import linalg
from scipy.stats import wilcoxon
import torch
from threadpoolctl import threadpool_info, threadpool_limits

import bench_large_scale_gpu as large
import bench_large_scale_phase2_gpu as phase2
import cheb_stein_rie as legacy
import cheb_stein_v7 as cs7
import cheb_stein_v8 as cs8
import poly_rie_kernels as kernels
from rie_baselines import fit_circuits
from rie_laws import RectRIELaw, make_law


SEED = 20261211
V_DEFAULT = 0.10
Q_DEFAULT = 8
PRIORS = ("gaussian_product", "uniform", "narrow", "equal_two_band", "near_low_rank", "asymmetric")
ETA_GRID = (0.08, 0.15, 0.25, 0.4, 0.6, 1.0, 1.5, 2.2, 3.5, 5.0)
H_GRID = (0.05, 0.08, 0.12, 0.18, 0.25, 0.4, 0.65, 1.0, 1.6, 2.5)
NOISE_SWEEP_V = (0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 1.00)

M_CHEB = "Cheb-SURE m<=4"
M_CHEB_NOSC = "Cheb-SURE m<=4 (no-SC)"
M_EXACT16 = "Exact-trace d=16 (reg)"
M_BBP = "BBP-EVD"
M_BBPO = "BBP-EVD (oracle eta)"
M_LW = "LW-Epan"
M_LWO = "LW-Epan (oracle h)"
M_SLQ = "SLQ-LW"


# ---------------------------------------------------------------------------
# Statistical, Timing, Signal, and Baseline Helpers
# ---------------------------------------------------------------------------

def stats(values) -> dict:
    a = np.asarray(values, dtype=np.float64)
    if a.size == 0 or not np.all(np.isfinite(a)):
        raise FloatingPointError(f"Nonfinite or empty statistic: {values}")
    return {
        "n": int(len(a)),
        "mean": float(a.mean()),
        "se": float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0,
        "median": float(np.median(a)),
        "p95": float(np.percentile(a, 95)),
    }


def paired(a, b, *, test: bool = False) -> dict:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    out = stats(diff)
    if test:
        out["wilcoxon_two_sided_p"] = float(wilcoxon(diff, alternative="two-sided").pvalue) if np.any(diff) else 1.0
    return out


def group(rows: list[dict], baseline: str | None = None, significance: tuple[str, ...] = ()) -> dict:
    methods = tuple(rows[0]["mse"])
    summary = {m: stats([r["mse"][m] for r in rows]) for m in methods}
    tiers = {}
    for method in rows[0].get("fit", {}):
        names = Counter(r["fit"][method]["family"] for r in rows)
        counts = Counter(str(r["fit"][method]["m"]) for r in rows)
        sc_rate = float(np.mean([bool(r["fit"][method].get("short_circuited", False)) for r in rows]))
        c16_rate = float(np.mean([r["fit"][method]["family"] == "C16" for r in rows]))
        restarts = int(sum(int(r["fit"][method].get("sentinel_restarts", 0)) for r in rows))
        clamped = int(sum(bool(r["fit"][method].get("psd_clamped", False)) for r in rows))
        tiers[method] = {
            "family_counts": dict(names),
            "modal_families": sorted(k for k in names if names[k] == max(names.values())),
            "tier_counts": dict(counts),
            "c16_deployed_rate": c16_rate,
            "short_circuit_rate": sc_rate,
            "sentinel_restarts_total": restarts,
            "psd_clamped_total": clamped,
        }
    out = {"draws": rows, "mse": summary, "selection": tiers}
    if baseline and baseline in methods:
        out["paired_mse_minus_" + baseline] = {
            m: paired([r["mse"][m] for r in rows], [r["mse"][baseline] for r in rows])
            for m in methods if m != baseline
        }
    if significance and M_CHEB in methods:
        out["paired_wilcoxon"] = {
            other: paired([r["mse"][M_CHEB] for r in rows], [r["mse"][other] for r in rows], test=True)
            for other in significance if other in methods
        }
    return out


def mse(estimate, truth) -> float:
    return float(torch.linalg.vector_norm(estimate - truth).square()) / truth.shape[0]


def rng_for(device, seed: int):
    return torch.Generator(device=device).manual_seed(seed)


def row_seed(suite: int, case: int, draw: int) -> int:
    return SEED + suite * 1_000_000 + case * 1_000 + draw * 10


def noise(shape: tuple[int, int], v: float, kind: str, dtype, device, seed: int):
    g = rng_for(device, seed)
    comp_dtype = torch.float64 if dtype in (torch.float64, torch.complex128) else torch.float32

    def real_comp():
        kw = dict(device=device, dtype=comp_dtype, generator=g)
        if kind == "gaussian":
            return torch.randn(shape, **kw)
        if kind == "rademacher":
            return 2 * torch.randint(2, shape, device=device, generator=g).to(comp_dtype) - 1
        if kind in ("uniform", "laplace"):
            u = 2 * torch.rand(shape, **kw) - 1
            if kind == "uniform":
                return math.sqrt(3.0) * u
            return -u.sign() * torch.log1p(-u.abs().clamp_max(1.0 - torch.finfo(comp_dtype).eps)) / math.sqrt(2.0)
        df = {"student_t3": 3, "student_t5": 5}[kind]
        num = torch.randn(shape, **kw)
        den2 = sum(torch.randn(shape, **kw).square() for _ in range(df))
        return math.sqrt(df - 2) * num / den2.sqrt()

    scale = math.sqrt(v / shape[1])
    if dtype.is_complex:
        return torch.complex(real_comp(), real_comp()) * (scale / math.sqrt(2.0))
    return real_comp() * scale


@lru_cache(maxsize=24)
def covariance_factor(n: int, rho: float, dtype, device):
    idx = torch.arange(n, device=device)
    corr = torch.pow(torch.tensor(rho, dtype=torch.float64, device=device), (idx[:, None] - idx).abs())
    return torch.linalg.cholesky(corr).to(dtype)


def prior_quantiles(prior: str, nr: int) -> np.ndarray:
    profiles = np.asarray(RectRIELaw.PROFILES[prior])
    edges = np.r_[0.0, np.cumsum(profiles[:, 2])]
    levels = (np.arange(nr) + 0.5) / nr
    ids = np.searchsorted(edges[1:], levels)
    a, b, w = profiles[ids].T
    values = a + (b - a) * (levels - edges[ids]) / w
    return values / np.sqrt(np.mean(values ** 2))


def signal(prior: str, nr: int, nc: int, device, seed: int, *,
           dtype=torch.float64, alpha: float | None = None, fast: bool = False):
    gen = rng_for(device, seed)

    def normal(shape):
        return torch.randn(shape, device=device, dtype=dtype, generator=gen)

    def haar(rows):
        u, r = torch.linalg.qr(normal((rows, nr)), mode="reduced")
        diag = r.diagonal()
        return u * (diag / diag.abs().clamp_min(1e-30))

    if prior == "kronecker":
        x = covariance_factor(nr, 0.85, dtype, device) @ normal((nr, nc)) @ covariance_factor(nc, 0.70, dtype, device).mH
        return x * (math.sqrt(nr) / torch.linalg.vector_norm(x))
    if prior == "gaussian_product":
        x = normal((nr, nc)) @ normal((nc, nc)).mH
        return x * (math.sqrt(nr) / torch.linalg.vector_norm(x))
    if prior == "power_law":
        s = (np.arange(1, nr + 1) + 1.5) ** (-float(alpha))
    elif prior == "spiked_powerlaw":
        rank = min(12, nr // 4)
        bulk = (np.arange(1, nr - rank + 1) / nr) ** (-0.30)
        s = np.r_[np.linspace(8.0, 3.2, rank), bulk * (0.75 / np.sqrt(np.mean(bulk ** 2)))]
    else:
        s = prior_quantiles(prior, nr)
    s_t = torch.as_tensor(s / np.sqrt(np.mean(s ** 2)), dtype=torch.float64, device=device).to(dtype)
    if fast and device.type == "cuda":
        return large._apply_fast_ortho_spectrum_gpu(s_t, nr, nc, dtype, device, gen)
    return (haar(nr) * s_t) @ haar(nc).mH


def make_pair(prior: str, nr: int, nc: int, v: float, device, seed: int, *,
              kind: str = "gaussian", dtype=torch.float64, alpha: float | None = None, fast: bool = False):
    x = signal(prior, nr, nc, device, seed, dtype=dtype, alpha=alpha, fast=fast)
    return x, x + noise((nr, nc), v, kind, dtype, device, seed + 1)


def svd_exact(y):
    driver = {"driver": "gesvd"} if y.is_cuda else {}
    return torch.linalg.svd(y, full_matrices=False, **driver)


@dataclass
class Spectrum:
    s: np.ndarray
    overlap: np.ndarray
    genie: float
    used_gram_eigh: bool = False

    def error(self, shrink) -> float:
        return self.genie + float(np.mean((np.asarray(shrink) - self.overlap) ** 2))

    def polynomial(self, c: np.ndarray, scale: float) -> float:
        return self.error(self.s * ch.chebval(2.0 * (self.s / scale) ** 2 - 1.0, c))


def compute_spectrum(y, x, gram=None) -> Spectrum:
    """Compute exact singular values and clean overlaps via Gram eigh when well-conditioned,
    falling back to full SVD whenever s_min <= 1e-4 * s_max (verified to 1e-12 in V0)."""
    g = gram if gram is not None else (y @ y.mH)
    lam, u_e = torch.linalg.eigh(g)
    lam = lam.flip(0)
    u_e = u_e.flip(1)
    s_e = lam.clamp_min(0.0).sqrt()
    if len(s_e) > 0 and float(s_e[-1]) > 1e-4 * max(float(s_e[0]), 1e-15):
        xyh = x @ y.mH
        overlap = (u_e.conj() * (xyh @ u_e)).sum(dim=0).real / s_e
        genie = float(torch.linalg.vector_norm(x).square() - overlap.square().sum()) / len(s_e)
        return Spectrum(s_e.cpu().numpy(), overlap.cpu().numpy(), genie, used_gram_eigh=True)
    u, s, vh = svd_exact(y)
    overlap = (u.conj() * (x @ vh.mH)).sum(dim=0).real
    genie = float(torch.linalg.vector_norm(x).square() - overlap.square().sum()) / len(s)
    return Spectrum(s.cpu().numpy(), overlap.cpu().numpy(), genie, used_gram_eigh=False)


@lru_cache(maxsize=256)
def law_for(prior: str, v: float, gamma: float):
    return make_law(prior, v=v, gamma=gamma, guard_ratio=1.0, beta=0.0)


def bbp_shrink(s, v: float, gamma: float, alpha: float):
    """Query-local Cauchy Hilbert transform (strictly zero upper-clipping)."""
    lam = s.square()
    out = torch.empty_like(s)
    for start in range(0, len(s), 256):
        stop = min(start + 256, len(s))
        target = lam[start:stop]
        eta = alpha * target.clamp_min(0.25 * v) / math.sqrt(len(s))
        diff = lam[None, :] - target[:, None]
        gl = (diff / (diff.square() + eta[:, None].square())).mean(dim=1)
        si = s[start:stop]
        out[start:stop] = (si * (1.0 + 2.0 * gamma * v * gl) - (1.0 - gamma) * v / si.clamp_min(1e-12)).clamp_min(0.0)
    return out


def bbp_mse_grid(spec: Spectrum, y, v: float, scales=ETA_GRID) -> dict[str, float]:
    s = torch.as_tensor(spec.s, device=y.device)
    gamma = y.shape[0] / y.shape[1]
    return {str(a): spec.error(bbp_shrink(s, v, gamma, a).cpu().numpy()) for a in scales}


def lw_mse_grid(spec: Spectrum, y, v: float, scales=H_GRID) -> dict[str, float]:
    """Ledoit-Wolf Epanechnikov Hilbert transform (strictly zero upper-clipping)."""
    s = torch.as_tensor(spec.s, device=y.device)
    lam = s.square()
    gamma = y.shape[0] / y.shape[1]
    out = {}
    for scale in scales:
        radius = math.sqrt(5.0) * scale * lam.clamp_min(0.25 * v) * (len(s) ** (-1.0 / 3.0))
        d = lam[None, :] - lam[:, None]
        z = -d / radius
        near = z.abs() < 8.0
        tiny = torch.finfo(s.dtype).tiny
        lg = (1.0 - z).abs().clamp_min(tiny).log() - (1.0 + z).abs().clamp_min(tiny).log()
        hilbert = (0.75 / radius) * (-2.0 * z + (1.0 - z) * (1.0 + z) * lg)
        far_ratio = torch.where(near, 0.0, z.reciprocal().square())
        series = torch.zeros_like(z)
        for k in reversed(range(9)):
            series.mul_(far_ratio).add_(3.0 / ((2 * k + 1) * (2 * k + 3)))
        gl = torch.where(near, hilbert, series / torch.where(near, 1.0, d)).mean(dim=1)
        f = (s * (1.0 + 2.0 * gamma * v * gl) - (1.0 - gamma) * v / s.clamp_min(1e-12)).clamp_min(0.0)
        out[str(scale)] = spec.error(f.cpu().numpy())
    return out


def slq_lw_fit(y, v: float, seed: int) -> cs8.Fit:
    """Archived SLQ-LW Cauchy fitting protocol (48 Lanczos steps, 16 probes, c_g=1)."""
    nr, nc = y.shape
    k, q = min(nr, 48), 16
    history = torch.empty((q, nr, k), dtype=y.dtype, device=y.device)
    alphas, betas = [], []
    current = cs8.probes(nr, q, y.dtype, y.device, seed) / math.sqrt(nr)
    previous = torch.zeros_like(current)
    b = torch.zeros(q, dtype=y.dtype, device=y.device)
    for j in range(k):
        history[:, :, j] = current.T
        w = y @ (y.mH @ current) - previous * b
        a = (current * w).sum(dim=0)
        w -= current * a
        if j:
            h = history[:, :, :j + 1]
            w = w.T.unsqueeze(-1)
            for _ in range(2):
                w = w - h @ (h.mT @ w)
            w = w.squeeze(-1).T
        alphas.append(a)
        if j + 1 < k:
            b = torch.linalg.vector_norm(w, dim=0)
            betas.append(b)
            previous, current = current, w / b.clamp_min(1e-30)
    diag = torch.stack(alphas).cpu().numpy()
    sub = torch.stack(betas).cpu().numpy()
    quad = [linalg.eigh_tridiagonal(diag[:, p], sub[:, p], check_finite=False) for p in range(q)]
    lam = np.concatenate([val for val, _ in quad])
    weights = np.concatenate([vecs[0] ** 2 / q for _, vecs in quad])
    keep = lam > 1e-12
    lam, weights = lam[keep], weights[keep]
    weights /= weights.sum()
    chunks = np.array_split(np.argsort(lam), min(256, len(lam)))
    sup = np.array([(lam[c] @ weights[c]) / max(weights[c].sum(), 1e-18) for c in chunks])
    w_sup = np.array([weights[c].sum() for c in chunks])
    s = np.sqrt(np.maximum(sup, 1e-12))
    eta = (nr ** (-1.0 / 3.0)) * np.maximum(sup, 0.25 * np.median(lam))
    diff = lam[None, :] - sup[:, None]
    gl = (diff / (diff ** 2 + eta[:, None] ** 2)) @ weights
    gamma = nr / nc
    f = np.maximum(0.0, s * (1.0 + 2.0 * gamma * v * gl) - (1.0 - gamma) * v / s)
    edge = float(np.sqrt(lam.max()))
    realized, _ = fit_circuits(s, w_sup, f, edge)
    fit = realized["p16"]
    return cs8.Fit("C16", fit.storage, fit.coefficients, edge)


def oracle_bandwidth(rows: list[dict], grid_key: str, method: str, oracle_method: str, grid) -> dict:
    grid_summary = {str(a): stats([r[grid_key][str(a)] for r in rows]) for a in grid}
    best_a = min(grid, key=lambda a: grid_summary[str(a)]["mean"])
    for r in rows:
        r["mse"][method] = r[grid_key]["1.0"]
        r["mse"][oracle_method] = r[grid_key][str(best_a)]
    return {"selected": best_a, "grid_mse": grid_summary}


@contextmanager
def precision(tf32: bool):
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(fn, device, reps: int = 5, warmups: int = 2) -> dict:
    sync(device)
    for _ in range(warmups):
        res = fn()
        sync(device)
        del res
    samples = []
    for _ in range(reps):
        sync(device)
        t0 = perf_counter()
        res = fn()
        sync(device)
        samples.append(1000.0 * (perf_counter() - t0))
        del res
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(arr.mean()),
        "samples_ms": [float(x) for x in samples],
        "warmup": warmups,
    }


def bbp_matrix(y, v: float, *, gesvd: bool = False, tf32: bool = False):
    with precision(tf32):
        if gesvd:
            u, s, vh = svd_exact(y)
            f = bbp_shrink(s, v, y.shape[0] / y.shape[1], 1.0)
            return (u * f) @ vh
        if y.is_cuda and not y.is_complex():
            if y.dtype == torch.float64:
                gram = kernels.gpu_sym_syrk(y, alpha=1.0, mirror=False)
                lam, u = torch.linalg.eigh(gram, UPLO="U")
            elif y.dtype == torch.float32:
                gram = phase2.gpu_sym_syrk_f32(y, alpha=1.0, mirror=False, allow_tf32=tf32)
                lam, u = torch.linalg.eigh(gram, UPLO="U")
            else:
                gram = y @ y.mH
                lam, u = torch.linalg.eigh(gram)
        else:
            gram = y @ y.mH
            lam, u = torch.linalg.eigh(gram)
        del gram
        s = lam.clamp_min(0.0).sqrt()
        uy = u.mH @ y
        f = bbp_shrink(s, v, y.shape[0] / y.shape[1], 1.0)
        uy.mul_((f / s.clamp_min(1e-12))[:, None])
        return u @ uy


def fit_record(fit: cs8.Fit, scores: dict | None = None) -> dict:
    rec = {
        "family": fit.family,
        "m": cs8.TIER[fit.family],
        "degree": len(fit.coef) - 1,
        "scale": float(fit.scale),
        "fallback": bool(fit.fallback),
        "short_circuited": bool(fit.short_circuited),
        "pyth_gap_p12": float(fit.pyth_gap_p12),
        "c16_chol_gap": float(fit.c16_chol_gap),
        "vp_ms": float(fit.vp_ms),
        "sentinel_restarts": int(fit.sentinel_restarts),
        "min_raw_eig": float(fit.min_raw_eig),
        "psd_clamped": bool(fit.psd_clamped),
        "screened_family": str(getattr(fit, "screened_family", "")),
    }
    if scores:
        rec["cv_sure"] = {str(k): float(v) for k, v in scores.items()}
    return rec


def candes_direct(s: np.ndarray, edge: float, nc: int, beta: int, degree: int = 16) -> np.ndarray:
    nr = len(s)
    lam = s ** 2
    t = 2.0 * lam / (edge ** 2) - 1.0
    i, j = np.triu_indices(nr, 1)
    out = []
    for k in range(degree + 1):
        p = ch.Chebyshev.basis(k)
        gain = p(t)
        deriv = gain + 4.0 * lam / (edge ** 2) * p.deriv()(t)
        pair_sum = ((lam[i] * gain[i] - lam[j] * gain[j]) / (lam[i] - lam[j])).sum()
        direct = deriv.sum() + (beta * (nc - nr) + beta - 1) * gain.sum() + 2 * beta * pair_sum
        out.append(direct / (beta * nr * nc))
    return np.asarray(out, dtype=np.float64)


# ---------------------------------------------------------------------------
# V0: Mandatory Regression & Parity Gate
# ---------------------------------------------------------------------------

def suite_v0(run):
    def work():
        dev = run.device
        # (a) Candes exact parity for real & complex (d=16) at N_r >= 3072
        candes_rows = []
        for beta, dtype in ((1, torch.float64), (2, torch.complex128)):
            for nr_b, nc_b in ((3072, 3072), (3072, 6144)):
                nr, nc = run.shape(nr_b, nc_b)
                seed = row_seed(0, beta, nr_b + nc_b)
                y = noise((nr, nc), 1.0, "gaussian", dtype, dev, seed)
                s_np = torch.linalg.eigvalsh(cs8.form_gram(y)).clamp_min(0.0).sqrt().flip(0).cpu().numpy()
                edge = 1.05 * float(s_np[0])
                exact_v8 = cs8.divergence(cs8.exact_moments(s_np, edge, 16).tau, nr, nc, beta)
                direct = candes_direct(s_np, edge, nc, beta, 16)
                err_candes = float(np.max(np.abs(direct - exact_v8)))
                assert err_candes < 1e-11, (beta, nr, nc, err_candes)
                candes_rows.append({"beta": beta, "nr": nr, "nc": nc, "max_abs_err": err_candes})

        # (b) Exact v7 vs v8 shared-Gram parity under identical edge & probes
        parity_rows = []
        for label, nr, nc, dtype in (("real_3072", 3072, 3072, torch.float64),
                                     ("complex_3072x6144", 3072, 6144, torch.complex128)):
            dims = run.shape(nr, nc)
            seed = row_seed(0, 10 if dtype == torch.float64 else 11, 0)
            x, y = make_pair("asymmetric" if dtype == torch.float64 else "kronecker",
                             *dims, V_DEFAULT, dev, seed, dtype=dtype)
            beta = 2 if dtype.is_complex else 1
            gram = cs8.form_gram(y)
            edge, _, _ = cs8.estimate_edge_lanczos(gram, seed + 2)
            p_mat = cs8.probes(dims[0], Q_DEFAULT, dtype, dev, seed + 3)

            tau7, v_stack7 = cs7.probe_recurrence(y, p_mat, edge, 16)
            mom7 = cs7.moments_from_recurrence(tau7, v_stack7, dims[0], Q_DEFAULT)
            tau8, u_st8, w_st8, edge8, restarts = cs8.probe_recurrence_gram(gram, p_mat, edge, 16)
            mom8 = cs8.moments_from_gram_recurrence(tau8, u_st8, w_st8, dims[0], Q_DEFAULT)
            assert restarts == 0 and edge8 == edge

            sys7 = cs7.build_system(mom7, edge, V_DEFAULT, dims, beta, c_g=1.0, exterior_weight=0.0, gram_ridge=False)
            sys8 = cs8.build_system(mom8, edge, V_DEFAULT, dims, beta, finite_n_ridge=False)

            err_tau = float(np.max(np.abs(tau7 - tau8)))
            err_gram = float(np.max(np.abs(mom7.gram - mom8.gram)))
            err_rhs = float(np.max(np.abs(sys7.rhs - sys8.rhs)))
            apply_errs = {}
            x_norm = float(torch.linalg.vector_norm(x))
            for fam in cs8.FAMILIES:
                fit7 = cs7.realize(sys7, fam)
                fit8 = cs8.Fit(fam, fit7.graph, fit7.coef, fit7.scale)
                out7 = cs7.apply(y, fit7)
                out8 = cs8.apply(y, fit8, gram=gram)
                apply_errs[fam] = float(torch.linalg.vector_norm(out7 - out8)) / x_norm

            max_err = max(err_tau, err_gram, err_rhs, max(apply_errs.values()))
            assert max_err < 1e-12, (label, err_tau, err_gram, err_rhs, apply_errs)
            parity_rows.append({
                "case": label, "shape": list(dims),
                "err_tau": err_tau, "err_gram": err_gram, "err_rhs": err_rhs,
                "max_apply_rel_err": max(apply_errs.values()),
                "apply_rel_errs": apply_errs,
                "min_raw_eig": float(mom8.min_raw_eig),
                "psd_clamped": bool(mom8.psd_clamped),
            })

        # (c) Block-Lanczos(8x2, 1.025) vs Power(8x2, 1.025) vs Legacy Power(12x4, 1.035) edge coverage
        n_cov = run.size(3072)
        draws_per_prior = 4 if run.smoke else 25
        cov_summary = {}
        for p_idx, prior in enumerate(("gaussian_product", "asymmetric", "near_low_rank", "narrow")):
            l_slacks, p8_slacks, p12_slacks = [], [], []
            l_miss, p8_miss, p12_miss, sent_restarts = 0, 0, 0, 0
            for d in range(draws_per_prior):
                seed = row_seed(0, 20 + p_idx, d)
                _, y = make_pair(prior, n_cov, n_cov, V_DEFAULT, dev, seed)
                gram = cs8.form_gram(y)
                s1 = float(torch.linalg.eigvalsh(gram)[-1].clamp_min(0.0).sqrt())
                b_lan, _, _ = cs8.estimate_edge_lanczos(gram, seed + 2, steps=8, width=2, margin=1.025)
                # Raw 8-step power on gram
                rng = np.random.default_rng(seed + 2)
                qp = torch.as_tensor(rng.standard_normal((n_cov, 2)), dtype=gram.dtype, device=dev)
                for _ in range(7):
                    qp, _ = torch.linalg.qr(gram @ qp, mode="reduced")
                gq = gram @ qp
                lam_p8 = float(torch.linalg.eigvalsh(qp.mH @ gq)[-1].clamp_min(0.0))
                b_p8 = 1.025 * math.sqrt(lam_p8)
                b_p12 = cs8.estimate_edge_power_legacy(y, seed + 2, steps=12, width=4, margin=1.035)

                l_slacks.append((b_lan - s1) / s1)
                p8_slacks.append((b_p8 - s1) / s1)
                p12_slacks.append((b_p12 - s1) / s1)
                l_miss += int(s1 > b_lan)
                p8_miss += int(s1 > b_p8)
                p12_miss += int(s1 > b_p12)
                p_mat = cs8.probes(n_cov, Q_DEFAULT, y.dtype, dev, seed + 3)
                _, _, _, _, rst = cs8.probe_recurrence_gram(gram, p_mat, b_lan, 16)
                sent_restarts += rst
            cov_summary[prior] = {
                "draws": draws_per_prior,
                "lanczos_8x2_miss": l_miss, "lanczos_8x2_slack": stats(l_slacks),
                "lanczos_8x2_min_slack": float(min(l_slacks)),
                "power_8x2_miss": p8_miss, "power_8x2_slack": stats(p8_slacks),
                "power_8x2_min_slack": float(min(p8_slacks)),
                "legacy_power_12x4_miss": p12_miss, "legacy_power_12x4_slack": stats(p12_slacks),
                "sentinel_restarts": sent_restarts,
            }

        # (d) Fast C99 More TR-LM VP C16 vs legacy SVD-VP C16 parity/dominance & timing
        vp_backend = cs8.warmup_vp_c99()
        vp_old_ms, vp_new_ms, vp_rel_diffs, vp_old_l, vp_new_l, vp_fit_backends = [], [], [], [], [], []
        n_vp = run.size(3072)
        for d in range(2 if run.smoke else 12):
            seed = row_seed(0, 30, d)
            _, y = make_pair("asymmetric", n_vp, n_vp, 0.02, dev, seed)
            gram = cs8.form_gram(y)
            edge, _, _ = cs8.estimate_edge_lanczos(gram, seed + 2)
            p_mat = cs8.probes(n_vp, Q_DEFAULT, y.dtype, dev, seed + 3)
            tau, u_st, w_st, final_edge, _ = cs8.probe_recurrence_gram(gram, p_mat, edge, 16)
            mom = cs8.moments_from_gram_recurrence(tau, u_st, w_st, n_vp, Q_DEFAULT)
            sys_v = cs8.build_system(mom, final_edge, 0.02, (n_vp, n_vp), 1)
            c16, r16 = sys_v.solve(16)
            t0 = perf_counter()
            _, _, l_old = legacy.fit_compressed_c16(c16, r16, final_edge)
            vp_old_ms.append(1000.0 * (perf_counter() - t0))
            t0 = perf_counter()
            gate_new, _, l_new = cs8.fit_compressed_c16_fast(c16, r16, final_edge)
            vp_new_ms.append(1000.0 * (perf_counter() - t0))
            vp_fit_backends.append(gate_new.get("backend", "legacy_svd") if isinstance(gate_new, dict) else "legacy_svd")
            vp_old_l.append(float(l_old))
            vp_new_l.append(float(l_new))
            vp_rel_diffs.append((l_new - l_old) / max(l_old, 1e-12))
        c99_fit_count = sum(1 for b in vp_fit_backends if b == "c99_more_tr_lm")
        if vp_backend == "c99_more_tr_lm":
            assert c99_fit_count == len(vp_fit_backends), f"Expected all fits via C99, got {vp_fit_backends}"
        assert float(np.median(vp_rel_diffs)) <= 1e-3 and float(np.max(vp_rel_diffs)) <= 1e-2, (
            f"VP C99 vs SVD objective regression: {vp_rel_diffs}"
        )

        # (d2) Gram-eigh compute_spectrum vs full SVD parity check (real + complex)
        spec_parity = []
        for s_lbl, cplx_flag in (("real_3072", False), ("complex_3072", True)):
            dt_sp = torch.complex128 if cplx_flag else torch.float64
            x_sp, y_sp = make_pair("asymmetric", n_vp, n_vp, 0.10, dev, row_seed(0, 35, int(cplx_flag)), dtype=dt_sp)
            sp_fast = compute_spectrum(y_sp, x_sp, gram=cs8.form_gram(y_sp))
            u_r, s_r, vh_r = svd_exact(y_sp)
            ov_r = (u_r.conj() * (x_sp @ vh_r.mH)).sum(dim=0).real.cpu().numpy()
            s_r_np = s_r.cpu().numpy()
            gen_r = float(torch.linalg.vector_norm(x_sp).square() - float(np.sum(ov_r ** 2))) / len(s_r_np)
            err_s = float(np.max(np.abs(sp_fast.s - s_r_np)))
            err_ov = float(np.max(np.abs(sp_fast.overlap - ov_r)))
            err_g = abs(sp_fast.genie - gen_r)
            assert err_s < 1e-11 and err_ov < 1e-10 and err_g < 1e-12, (s_lbl, err_s, err_ov, err_g)
            spec_parity.append({
                "case": s_lbl, "used_gram_eigh": bool(sp_fast.used_gram_eigh),
                "max_s_err": err_s, "max_ov_err": err_ov, "genie_err": err_g,
            })

        # (e) FP32 single-triangle eigh parity check
        y_f32 = noise((run.size(3072), run.size(3072)), 1.0, "gaussian", torch.float32, dev, row_seed(0, 40, 0))
        g_tri = phase2.gpu_sym_syrk_f32(y_f32, alpha=1.0, mirror=False, allow_tf32=False)
        lam_tri, _ = torch.linalg.eigh(g_tri, UPLO="U")
        lam_ref, _ = torch.linalg.eigh(y_f32 @ y_f32.T)
        f32_eigh_rel_err = float(torch.linalg.vector_norm(lam_tri - lam_ref) / torch.linalg.vector_norm(lam_ref))
        assert f32_eigh_rel_err < 2e-5, f32_eigh_rel_err

        return {
            "candes_parity": candes_rows,
            "v7_vs_v8_shared_gram_parity": parity_rows,
            "edge_coverage": cov_summary,
            "vp_c16_comparison": {
                "backend": vp_backend,
                "per_fit_backends": vp_fit_backends,
                "c99_fit_count": c99_fit_count,
                "legacy_ms": stats(vp_old_ms),
                "fast_qr_ms": stats(vp_new_ms),
                "rel_loss_diff": stats(vp_rel_diffs),
                "min_rel_loss_diff": float(min(vp_rel_diffs)),
                "max_rel_loss_diff": float(max(vp_rel_diffs)),
                "legacy_loss": stats(vp_old_l),
                "fast_qr_loss": stats(vp_new_l),
            },
            "spectrum_eigh_vs_svd_parity": spec_parity,
            "f32_syrk_eigh_rel_err": f32_eigh_rel_err,
        }

    run.case("V0", "regression_gate", work)


# ---------------------------------------------------------------------------
# V1: Calibration, Q*N_r Collapse (Fig. 1a), m<=4 Frontier (Fig. 1b), Ablations
# ---------------------------------------------------------------------------

def suite_v1(run):
    dev = run.device

    # V1a: Q*N_r collapse across N in {1024, 2048} (asymmetric) and N=1024 (near_low_rank)
    q_grid = (4, 8, 16, 32)
    for case, (prior, n_base) in enumerate((("asymmetric", 3072), ("asymmetric", 6144), ("near_low_rank", 3072))):
        def collapse():
            n = run.size(n_base)
            scaling = {str(q): [] for q in (*q_grid, "exact")}
            for draw in range(run.draws(8 if n_base >= 6144 else 16)):
                seed = row_seed(1, case, draw)
                x, y = make_pair(prior, n, n, V_DEFAULT, dev, seed)
                spec = compute_spectrum(y, x)
                gram = cs8.form_gram(y)
                edge, _, _ = cs8.estimate_edge_lanczos(gram, seed + 2)
                p_all = cs8.probes(n, 32, y.dtype, dev, seed + 3)
                tau_all, u_all, w_all, final_edge, restarts = cs8.probe_recurrence_gram(gram, p_all, edge, 16)
                exact_rie = spec.error(law_for(prior, V_DEFAULT, 1.0).oracle(spec.s))
                bbp_val = bbp_mse_grid(spec, y, V_DEFAULT, (1.0,))["1.0"]
                exact_mom = cs8.exact_moments(spec.s, final_edge, 16)
                exact_sys_unreg = cs8.build_system(exact_mom, final_edge, V_DEFAULT, (n, n), 1, use_ridge=False)

                for q in (*q_grid, "exact"):
                    row = {"draw": draw, "seed": seed, "mse": {"Genie": spec.genie, "Exact RIE": exact_rie, M_BBP: bbp_val}, "fit": {}}
                    if q == "exact":
                        sys_q = cs8.build_system(exact_mom, final_edge, V_DEFAULT, (n, n), 1, q_eff_override=float("inf"))
                        fit_auto = cs8.realize(sys_q, "C16")
                        fit_c16 = fit_auto
                        scores = {}
                    else:
                        mom_q = cs8.moments_from_gram_recurrence(tau_all[:q], u_all[:, :, :q], w_all[:, :, :q], n, q)
                        sys_q = cs8.build_system(mom_q, final_edge, V_DEFAULT, (n, n), 1)
                        halves_q = tuple(cs8.build_system(h, final_edge, V_DEFAULT, (n, n), 1) for h in mom_q.halves)
                        cache = {}
                        fit_auto, scores = cs8.select(sys_q, halves_q, realized=cache)
                        fit_c16 = cache.get("C16") or cs8.realize(sys_q, "C16")
                        fit_auto.sentinel_restarts = restarts
                        fit_auto.min_raw_eig = mom_q.min_raw_eig
                        fit_auto.psd_clamped = mom_q.psd_clamped
                    mse_auto = mse(cs8.apply(y, fit_auto, gram=gram), x)
                    mse_c16 = mse_auto if fit_auto is fit_c16 else mse(cs8.apply(y, fit_c16, gram=gram), x)
                    row["mse"][M_CHEB] = mse_auto
                    row["mse"]["C16"] = mse_c16
                    row["fit"][M_CHEB] = fit_record(fit_auto, scores)
                    # SURE and divergence fidelity
                    w_len = len(fit_auto.coef)
                    ex_div = float(exact_sys_unreg.delta[:w_len] @ fit_auto.coef)
                    pr_div = float(sys_q.delta[:w_len] @ fit_auto.coef)
                    bulk_sure = sys_q.score(fit_auto.coef, regularized=False)
                    row["rel_div_err"] = (pr_div - ex_div) / max(abs(ex_div), 1e-15)
                    row["rel_sure_err"] = (bulk_sure - mse_auto) / max(abs(mse_auto), 1e-15)
                    scaling[str(q)].append(row)

            out_q = {}
            for q_key, q_rows in scaling.items():
                g = group(q_rows, "Exact RIE")
                g["abs_rel_div_err"] = stats([abs(r["rel_div_err"]) for r in q_rows])
                g["abs_rel_sure_err"] = stats([abs(r["rel_sure_err"]) for r in q_rows])
                g["signed_rel_sure_err"] = stats([r["rel_sure_err"] for r in q_rows])
                out_q[q_key] = g
            return {"prior": prior, "shape": [n, n], "v": V_DEFAULT, "q_grid": list(q_grid), "scaling": out_q}

        run.case("V1-collapse", f"{prior}-{n_base}x{n_base}", collapse)

    # V1b: m <= 4 Tier Frontier on 4 canonical bulk priors at 1024^2, Q = 8
    for case, prior in enumerate(("asymmetric", "narrow", "equal_two_band", "near_low_rank")):
        def frontier():
            n = run.size(3072)
            rows = []
            for draw in range(run.draws(16)):
                seed = row_seed(1, 10 + case, draw)
                x, y = make_pair(prior, n, n, V_DEFAULT, dev, seed)
                spec = compute_spectrum(y, x)
                gram = cs8.form_gram(y)
                edge, _, _ = cs8.estimate_edge_lanczos(gram, seed + 2)
                p_mat = cs8.probes(n, Q_DEFAULT, y.dtype, dev, seed + 3)
                tau, u_st, w_st, final_edge, restarts = cs8.probe_recurrence_gram(gram, p_mat, edge, 16)
                mom = cs8.moments_from_gram_recurrence(tau, u_st, w_st, n, Q_DEFAULT)
                full = cs8.build_system(mom, final_edge, V_DEFAULT, (n, n), 1)
                halves = tuple(cs8.build_system(h, final_edge, V_DEFAULT, (n, n), 1) for h in mom.halves)
                cache = {}
                fit_auto, scores = cs8.select(full, halves, use_short_circuit=True, realized=cache)
                fit_nosc, _ = cs8.select(full, halves, use_short_circuit=False, realized=cache)
                fit_auto.sentinel_restarts = restarts
                fit_auto.min_raw_eig = mom.min_raw_eig
                fit_auto.psd_clamped = mom.psd_clamped

                row = {
                    "draw": draw, "seed": seed,
                    "s1_over_B_hat": float(spec.s[0] / final_edge),
                    "mse": {
                        "Genie": spec.genie,
                        "Exact RIE": spec.error(law_for(prior, V_DEFAULT, 1.0).oracle(spec.s)),
                        M_BBP: bbp_mse_grid(spec, y, V_DEFAULT, (1.0,))["1.0"],
                        M_CHEB: mse(cs8.apply(y, fit_auto, gram=gram), x),
                        M_CHEB_NOSC: mse(cs8.apply(y, fit_nosc, gram=gram), x),
                    },
                    "fit": {M_CHEB: fit_record(fit_auto, scores), M_CHEB_NOSC: fit_record(fit_nosc, scores)},
                }
                for fam in cs8.FAMILIES[1:]:
                    f_fam = cache.get(fam) or cs8.realize(full, fam)
                    row["mse"][fam] = mse(cs8.apply(y, f_fam, gram=gram), x)
                rows.append(row)
            return {"prior": prior, "shape": [n, n], "v": V_DEFAULT, "q": Q_DEFAULT, **group(rows, "Exact RIE")}

        run.case("V1-frontier", prior, frontier)

    # V1c: U-statistic and single Sobolev ridge (kappa_v=0.35) ablations
    ablations = (
        ("ustat-3072-Q2", "asymmetric", 3072, 0.50, 2, "use_ustat"),
        ("ustat-3072-Q2-v1", "asymmetric", 3072, 1.00, 2, "use_ustat"),
        ("ridge-narrow-3072-Q4", "narrow", 3072, V_DEFAULT, 4, "use_ridge"),
        ("ridge-narrow-3072-Q8", "narrow", 3072, V_DEFAULT, 8, "use_ridge"),
    )
    for case, (label, prior, dim_base, v_val, q_val, opt) in enumerate(ablations):
        def ablation():
            n = run.size(dim_base)
            rows = []
            for draw in range(run.draws(16)):
                seed = row_seed(1, 20 + case, draw)
                x, y = make_pair(prior, n, n, v_val, dev, seed)
                gram = cs8.form_gram(y)
                edge, _, _ = cs8.estimate_edge_lanczos(gram, seed + 2)
                p_mat = cs8.probes(n, q_val, y.dtype, dev, seed + 3)
                tau, u_st, w_st, final_edge, _ = cs8.probe_recurrence_gram(gram, p_mat, edge, 16)
                mom = cs8.moments_from_gram_recurrence(tau, u_st, w_st, n, q_val)
                row = {"draw": draw, "seed": seed, "mse": {}, "cond": {}}
                for on in (True, False):
                    sys_a = cs8.build_system(mom, final_edge, v_val, (n, n), 1, **{opt: on})
                    fit_a = cs8.realize(sys_a, "C16")
                    k_name = "enabled" if on else "disabled"
                    row["mse"][k_name] = mse(cs8.apply(y, fit_a, gram=gram), x)
                    row["cond"][k_name] = float(np.linalg.cond(sys_a.gram))
                rows.append(row)
            return {
                "prior": prior, "shape": [n, n], "v": v_val, "q": q_val, "option": opt,
                **group(rows, "enabled"),
                "cond": {k: stats([r["cond"][k] for r in rows]) for k in ("enabled", "disabled")},
            }

        run.case("V1-ablation", label, ablation)


# ---------------------------------------------------------------------------
# V2: Real Accuracy Benchmarks (Noise Sweep, Table I, Non-Gaussian, Boundary, m=5 ref)
# ---------------------------------------------------------------------------

def suite_v2(run):
    dev = run.device

    # V2a: Continuous noise sweep v in NOISE_SWEEP_V on near_low_rank & asymmetric at 1024^2
    for p_idx, prior in enumerate(("near_low_rank", "asymmetric")):
        for v_idx, v_val in enumerate(NOISE_SWEEP_V):
            def sweep_case():
                n = run.size(3072)
                rows = []
                for draw in range(run.draws(16)):
                    seed = row_seed(2, p_idx * 20 + v_idx, draw)
                    x, y = make_pair(prior, n, n, v_val, dev, seed)
                    spec = compute_spectrum(y, x)
                    gram = cs8.form_gram(y)
                    edge, _, _ = cs8.estimate_edge_lanczos(gram, seed + 2)
                    p_mat = cs8.probes(n, Q_DEFAULT, y.dtype, dev, seed + 3)
                    tau, u_st, w_st, final_edge, restarts = cs8.probe_recurrence_gram(gram, p_mat, edge, 16)
                    mom = cs8.moments_from_gram_recurrence(tau, u_st, w_st, n, Q_DEFAULT)
                    full = cs8.build_system(mom, final_edge, v_val, (n, n), 1)
                    halves = tuple(cs8.build_system(h, final_edge, v_val, (n, n), 1) for h in mom.halves)
                    cache = {}
                    fit_auto, scores = cs8.select(full, halves, use_short_circuit=True, realized=cache)
                    fit_nosc, _ = cs8.select(full, halves, use_short_circuit=False, realized=cache)
                    fit_auto.sentinel_restarts = restarts
                    fit_auto.min_raw_eig = mom.min_raw_eig
                    fit_auto.psd_clamped = mom.psd_clamped

                    # Regularized exact-trace d=16 (Q -> inf, same finite-N ridge)
                    ex_mom = cs8.exact_moments(spec.s, final_edge, 16)
                    ex_sys_reg = cs8.build_system(ex_mom, final_edge, v_val, (n, n), 1, q_eff_override=float("inf"))
                    c16_ex, _ = ex_sys_reg.solve(16)

                    mse_auto = mse(cs8.apply(y, fit_auto, gram=gram), x)
                    mse_nosc = mse_auto if (fit_auto.family == fit_nosc.family and np.array_equal(fit_auto.coef, fit_nosc.coef)) else mse(cs8.apply(y, fit_nosc, gram=gram), x)
                    bulk_sure = full.score(fit_auto.coef, regularized=False)

                    row = {
                        "draw": draw, "seed": seed,
                        "s1_over_B_hat": float(spec.s[0] / final_edge),
                        "rel_sure_err": (bulk_sure - mse_auto) / max(abs(mse_auto), 1e-15),
                        "bbp_grid": bbp_mse_grid(spec, y, v_val, ETA_GRID),
                        "lw_grid": lw_mse_grid(spec, y, v_val, H_GRID),
                        "mse": {
                            "Genie": spec.genie,
                            "Exact RIE": spec.error(law_for(prior, v_val, 1.0).oracle(spec.s)),
                            M_SLQ: mse(cs8.apply(y, slq_lw_fit(y, v_val, seed + 4), gram=gram), x),
                            M_EXACT16: spec.polynomial(c16_ex, final_edge),
                            M_CHEB: mse_auto,
                            M_CHEB_NOSC: mse_nosc,
                        },
                        "fit": {M_CHEB: fit_record(fit_auto, scores), M_CHEB_NOSC: fit_record(fit_nosc, scores)},
                    }
                    rows.append(row)
                eta = oracle_bandwidth(rows, "bbp_grid", M_BBP, M_BBPO, ETA_GRID)
                h = oracle_bandwidth(rows, "lw_grid", M_LW, M_LWO, H_GRID)
                g = group(rows, "Exact RIE", significance=(M_BBP, M_BBPO, M_LW, M_LWO, M_SLQ))
                g["abs_rel_sure_err"] = stats([abs(r["rel_sure_err"]) for r in rows])
                g["signed_rel_sure_err"] = stats([r["rel_sure_err"] for r in rows])
                g["pyth_gap_p12"] = stats([r["fit"][M_CHEB]["pyth_gap_p12"] for r in rows])
                return {"prior": prior, "shape": [n, n], "v": v_val, "q": Q_DEFAULT, "eta": eta, "h": h, **g}

            run.case("V2-noise-sweep", f"{prior}-v{v_val}", sweep_case)

    # V2b: 6-prior Table I at 1024^2 (v=0.10) + rectangular 1024x2048 (hardest 3 priors, v=0.10)
    v2b_cases = (
        *((p, 3072, 3072, V_DEFAULT) for p in PRIORS),
        *((p, 3072, 6144, V_DEFAULT) for p in ("equal_two_band", "near_low_rank", "asymmetric")),
    )
    for case, (prior, nr, nc, v_val) in enumerate(v2b_cases):
        def table_case():
            dims = run.shape(nr, nc)
            rows = []
            for draw in range(run.draws(16)):
                seed = row_seed(2, 50 + case, draw)
                x, y = make_pair(prior, *dims, v_val, dev, seed)
                spec = compute_spectrum(y, x)
                gram = cs8.form_gram(y)
                edge, _, _ = cs8.estimate_edge_lanczos(gram, seed + 2)
                p_mat = cs8.probes(dims[0], Q_DEFAULT, y.dtype, dev, seed + 3)
                tau, u_st, w_st, final_edge, restarts = cs8.probe_recurrence_gram(gram, p_mat, edge, 16)
                mom = cs8.moments_from_gram_recurrence(tau, u_st, w_st, dims[0], Q_DEFAULT)
                full = cs8.build_system(mom, final_edge, v_val, dims, 1)
                halves = tuple(cs8.build_system(h, final_edge, v_val, dims, 1) for h in mom.halves)
                fit_auto, scores = cs8.select(full, halves)
                fit_auto.sentinel_restarts = restarts
                fit_auto.min_raw_eig = mom.min_raw_eig
                fit_auto.psd_clamped = mom.psd_clamped

                ex_sys_unreg = cs8.build_system(cs8.exact_moments(spec.s, final_edge, 16), final_edge, v_val, dims, 1, use_ridge=False)
                mse_auto = mse(cs8.apply(y, fit_auto, gram=gram), x)
                bulk_sure = full.score(fit_auto.coef, regularized=False)
                w_len = len(fit_auto.coef)
                ex_div = float(ex_sys_unreg.delta[:w_len] @ fit_auto.coef)
                pr_div = float(full.delta[:w_len] @ fit_auto.coef)

                row = {
                    "draw": draw, "seed": seed,
                    "s1_over_B_hat": float(spec.s[0] / final_edge),
                    "rel_div_err": (pr_div - ex_div) / max(abs(ex_div), 1e-15),
                    "rel_sure_err": (bulk_sure - mse_auto) / max(abs(mse_auto), 1e-15),
                    "bbp_grid": bbp_mse_grid(spec, y, v_val, ETA_GRID),
                    "lw_grid": lw_mse_grid(spec, y, v_val, H_GRID),
                    "mse": {
                        "Genie": spec.genie,
                        "Exact RIE": spec.error(law_for(prior, v_val, dims[0] / dims[1]).oracle(spec.s)),
                        M_SLQ: mse(cs8.apply(y, slq_lw_fit(y, v_val, seed + 4), gram=gram), x),
                        M_CHEB: mse_auto,
                    },
                    "fit": {M_CHEB: fit_record(fit_auto, scores)},
                }
                rows.append(row)
            eta = oracle_bandwidth(rows, "bbp_grid", M_BBP, M_BBPO, ETA_GRID)
            h = oracle_bandwidth(rows, "lw_grid", M_LW, M_LWO, H_GRID)
            g = group(rows, "Exact RIE", significance=(M_BBP, M_BBPO, M_LW, M_LWO, M_SLQ))
            g["abs_rel_div_err"] = stats([abs(r["rel_div_err"]) for r in rows])
            g["abs_rel_sure_err"] = stats([abs(r["rel_sure_err"]) for r in rows])
            g["signed_rel_sure_err"] = stats([r["rel_sure_err"] for r in rows])
            return {"prior": prior, "shape": list(dims), "v": v_val, "q": Q_DEFAULT, "eta": eta, "h": h, **g}

        run.case("V2-table1", f"{prior}-{nr}x{nc}-v{v_val}", table_case)

    # V2c: Non-Gaussian 4th-moment universality (5 finite-4th laws + Student-t3) & variance mismatch
    for law_idx, law in enumerate(("gaussian", "rademacher", "uniform", "student_t5", "laplace", "student_t3")):
        def iid_case():
            n = run.size(3072)
            rows = []
            for draw in range(run.draws(16)):
                seed = row_seed(2, 70 + law_idx, draw)
                x = signal("asymmetric", n, n, dev, seed)
                z = noise((n, n), V_DEFAULT, law, x.dtype, dev, seed + 1)
                y = x + z
                spec = compute_spectrum(y, x)
                gram = cs8.form_gram(y)
                fit_auto, _, _, scores = cs8.calibrate_from_gram(gram, (n, n), V_DEFAULT, seed + 2, q=Q_DEFAULT)
                driver = {"driver": "gesvd"} if z.is_cuda else {}
                s1_z = float(torch.linalg.svdvals(z, **driver)[0])
                row = {
                    "draw": draw, "seed": seed,
                    "s1_noise": s1_z,
                    "s1_over_B_hat": float(spec.s[0] / fit_auto.scale),
                    "mse": {
                        "Genie": spec.genie,
                        "Exact RIE": spec.error(law_for("asymmetric", V_DEFAULT, 1.0).oracle(spec.s)),
                        M_BBP: bbp_mse_grid(spec, y, V_DEFAULT, (1.0,))["1.0"],
                        M_CHEB: mse(cs8.apply(y, fit_auto, gram=gram), x),
                    },
                    "fit": {M_CHEB: fit_record(fit_auto, scores)},
                }
                rows.append(row)
            return {
                "noise": law, "finite_fourth_moment": law != "student_t3", "shape": [n, n], "v": V_DEFAULT,
                "s1_noise": stats([r["s1_noise"] for r in rows]),
                "max_s1_noise": float(max(r["s1_noise"] for r in rows)),
                **group(rows, "Exact RIE", significance=(M_BBP,)),
            }

        run.case("V2-iid", law, iid_case)

    for m_idx, delta_v in enumerate((-0.20, -0.10, 0.0, 0.10, 0.20)):
        def vmismatch():
            n = run.size(3072)
            assumed = V_DEFAULT * (1.0 + delta_v)
            rows = []
            for draw in range(run.draws(12)):
                seed = row_seed(2, 80, draw)
                x, y = make_pair("asymmetric", n, n, V_DEFAULT, dev, seed)
                spec = compute_spectrum(y, x)
                gram = cs8.form_gram(y)
                fit_auto, _, _, scores = cs8.calibrate_from_gram(gram, (n, n), assumed, seed + 2, q=Q_DEFAULT)
                row = {
                    "draw": draw, "seed": seed,
                    "mse": {
                        "Genie": spec.genie,
                        "Exact RIE": spec.error(law_for("asymmetric", V_DEFAULT, 1.0).oracle(spec.s)),
                        M_BBP: bbp_mse_grid(spec, y, assumed, (1.0,))["1.0"],
                        M_CHEB: mse(cs8.apply(y, fit_auto, gram=gram), x),
                    },
                    "fit": {M_CHEB: fit_record(fit_auto, scores)},
                }
                rows.append(row)
            return {"delta_v": delta_v, "true_v": V_DEFAULT, "assumed_v": assumed, "shape": [n, n], **group(rows, "Exact RIE")}

        run.case("V2-vmismatch", f"dv{delta_v:+.2f}", vmismatch)

    # V2d: Effective-rank power-law sweep + spiked power-law honest boundary
    for a_idx, alpha in enumerate((0.25, 0.45, 0.65, 0.85, 1.10, 1.50)):
        def plaw():
            n = run.size(3072)
            power = (np.arange(1, n + 1) + 1.5) ** (-2.0 * alpha)
            r99 = int(np.searchsorted(np.cumsum(power) / power.sum(), 0.99) + 1)
            rows = []
            for draw in range(run.draws(12)):
                seed = row_seed(2, 90 + a_idx, draw)
                x, y = make_pair("power_law", n, n, V_DEFAULT, dev, seed, alpha=alpha)
                spec = compute_spectrum(y, x)
                gram = cs8.form_gram(y)
                fit_auto, _, _, scores = cs8.calibrate_from_gram(gram, (n, n), V_DEFAULT, seed + 2, q=Q_DEFAULT)
                rsvd_est = legacy.gpu_rsvd64_gd_denoise(y, V_DEFAULT, rank=64, seed=seed + 4) if y.is_cuda else torch.from_numpy(legacy.rsvd64_denoise(y.numpy(), V_DEFAULT, rank=64, seed=seed + 4)[0])
                row = {
                    "draw": draw, "seed": seed,
                    "mse": {
                        "Genie": spec.genie,
                        M_BBP: bbp_mse_grid(spec, y, V_DEFAULT, (1.0,))["1.0"],
                        "GD-EVD": spec.error(legacy.gd_rect_shrinker(spec.s, V_DEFAULT)),
                        "RSVD64": mse(rsvd_est, x),
                        M_CHEB: mse(cs8.apply(y, fit_auto, gram=gram), x),
                    },
                    "fit": {M_CHEB: fit_record(fit_auto, scores)},
                }
                rows.append(row)
            return {"alpha": alpha, "r99": r99, "r99_fraction": r99 / n, "shape": [n, n], "v": V_DEFAULT, **group(rows, M_BBP)}

        run.case("V2-effrank", f"alpha-{alpha}", plaw)

    def spiked_boundary():
        n = run.size(3072)
        rows = []
        for draw in range(run.draws(16)):
            seed = row_seed(2, 99, draw)
            x, y = make_pair("spiked_powerlaw", n, n, V_DEFAULT, dev, seed)
            spec = compute_spectrum(y, x)
            gram = cs8.form_gram(y)
            fit_auto, _, _, scores = cs8.calibrate_from_gram(gram, (n, n), V_DEFAULT, seed + 2, q=Q_DEFAULT)
            row = {
                "draw": draw, "seed": seed,
                "mse": {
                    "Genie": spec.genie,
                    M_BBP: bbp_mse_grid(spec, y, V_DEFAULT, (1.0,))["1.0"],
                    M_CHEB: mse(cs8.apply(y, fit_auto, gram=gram), x),
                },
                "fit": {M_CHEB: fit_record(fit_auto, scores)},
            }
            rows.append(row)
        return {"prior": "spiked_powerlaw", "shape": [n, n], "v": V_DEFAULT, **group(rows, M_BBP)}

    run.case("V2-boundary", "spiked_powerlaw", spiked_boundary)

    # V2e: Compact Supplement m=5 negative-result reference comparison (1024^2)
    m5_cases = (("asymmetric", 0.02), ("near_low_rank", 0.02), ("spiked_powerlaw", 0.10))
    for idx, (prior, v_val) in enumerate(m5_cases):
        def m5_ref():
            n = run.size(3072)
            rows = []
            timing = {}
            for draw in range(run.draws(10)):
                seed = row_seed(2, 110 + idx, draw)
                x, y = make_pair(prior, n, n, v_val, dev, seed)
                spec = compute_spectrum(y, x)
                gram = cs8.form_gram(y)
                fit4, _, _, sc4 = cs8.calibrate_from_gram(gram, (n, n), v_val, seed + 2, q=Q_DEFAULT)
                fit5 = cs7.calibrate(y, v_val, seed + 2, m_max=5, q=16)
                row = {
                    "draw": draw, "seed": seed,
                    "mse": {
                        "Genie": spec.genie,
                        M_BBP: bbp_mse_grid(spec, y, v_val, (1.0,))["1.0"],
                        M_CHEB: mse(cs8.apply(y, fit4, gram=gram), x),
                        "Cheb-SURE m<=5 (v7)": mse(cs7.apply(y, fit5), x),
                    },
                    "fit": {
                        M_CHEB: fit_record(fit4, sc4),
                        "Cheb-SURE m<=5 (v7)": {"family": fit5.deployed_family, "m": cs7.TIER[fit5.deployed_family],
                                                "degree": len(fit5.coef) - 1, "short_circuited": False,
                                                "sentinel_restarts": 0, "psd_clamped": False},
                    },
                }
                rows.append(row)
                if draw == 0:
                    reps = run.reps(3)
                    timing["v8_m4_ms"] = timed(lambda: cs8.denoise(y, v_val, seed + 2, q=Q_DEFAULT)[0], dev, reps=reps, warmups=1)
                    timing["v7_m5_ms"] = timed(lambda: cs7.apply(y, cs7.calibrate(y, v_val, seed + 2, m_max=5, q=16)), dev, reps=reps, warmups=1)
                    timing["bbp_evd_ms"] = timed(lambda: bbp_matrix(y, v_val), dev, reps=reps, warmups=1)
            return {"prior": prior, "shape": [n, n], "v": v_val, "timing": timing, **group(rows, M_CHEB)}

        run.case("V2-m5-ref", f"{prior}-v{v_val}", m5_ref)


# ---------------------------------------------------------------------------
# V3: A100 End-to-End Timing Breakdown (Fig. 3a) & Shared-Gram Precision Audit (Fig. 3b)
# ---------------------------------------------------------------------------

def breakdown_v8_timing(y, v: float, seed: int, *, q: int = Q_DEFAULT, tf32: bool = False,
                        reps: int = 5, warmups: int = 2) -> dict:
    dev = y.device
    nr, nc = y.shape
    beta = 2 if y.is_complex() else 1

    # 1. Shared Gram
    t_gram = timed(lambda: cs8.form_gram(y, tf32=tf32), dev, reps=reps, warmups=warmups)
    gram = cs8.form_gram(y, tf32=tf32)

    # 2. Block-Lanczos edge
    t_lanczos = timed(lambda: cs8.estimate_edge_lanczos(gram, seed), dev, reps=reps, warmups=warmups)
    edge, top_vec, _ = cs8.estimate_edge_lanczos(gram, seed)

    # 3. Shared-Gram probe recurrence
    p_mat = cs8.probes(nr, q, gram.dtype, dev, seed + 1)
    t_probe = timed(lambda: cs8.probe_recurrence_gram(gram, p_mat, edge, 16), dev, reps=reps, warmups=warmups)
    tau, u_st, w_st, final_edge, restarts = cs8.probe_recurrence_gram(gram, p_mat, edge, 16)

    # 4. Moments + build_system + screen + p12/short-circuit (excluding C16 VP)
    def moments_and_screen():
        mom = cs8.moments_from_gram_recurrence(tau, u_st, w_st, nr, q)
        full = cs8.build_system(mom, final_edge, v, (nr, nc), beta)
        halves = tuple(cs8.build_system(h, final_edge, v, (nr, nc), beta) for h in mom.halves)
        fam, _ = cs8.screen(full, halves)
        return mom, full, halves, fam

    t_screen = timed(moments_and_screen, dev, reps=reps, warmups=warmups)
    mom, full, halves, _ = moments_and_screen()
    fit_auto, _ = cs8.select(full, halves, use_short_circuit=True)
    fit_c16 = cs8.realize(full, "C16", fast_vp=True)
    t_vp_c16 = timed(lambda: cs8.realize(full, "C16", fast_vp=True), dev, reps=reps, warmups=1)

    # 5. Shared-Gram apply (reusing gram!)
    t_apply_auto = timed(lambda: cs8.apply(y, fit_auto, gram=gram, tf32=tf32), dev, reps=reps, warmups=warmups)
    t_apply_c16 = timed(lambda: cs8.apply(y, fit_c16, gram=gram, tf32=tf32), dev, reps=reps, warmups=warmups)
    del gram
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 6. Full end-to-end single-frame denoise (auto & forced C16)
    t_total_auto = timed(lambda: cs8.denoise(y, v, seed, q=q, tf32=tf32)[0], dev, reps=reps, warmups=warmups)
    t_total_c16 = timed(lambda: cs8.denoise(y, v, seed, q=q, family="C16", tf32=tf32)[0], dev, reps=reps, warmups=warmups)

    vp_ran = (fit_auto.screened_family == "C16" and not fit_auto.short_circuited)
    cal_marg_auto = t_lanczos["median_ms"] + t_probe["median_ms"] + t_screen["median_ms"] + (t_vp_c16["median_ms"] if vp_ran else 0.0)
    cal_marg_c16 = t_lanczos["median_ms"] + t_probe["median_ms"] + t_screen["median_ms"] + t_vp_c16["median_ms"]
    return {
        "q": q,
        "deployed_auto": fit_auto.family,
        "screened_auto": fit_auto.screened_family,
        "short_circuited": bool(fit_auto.short_circuited),
        "sentinel_restarts": int(restarts),
        "min_raw_eig": float(mom.min_raw_eig),
        "psd_clamped": bool(mom.psd_clamped),
        "gram": t_gram,
        "lanczos": t_lanczos,
        "probe_recur": t_probe,
        "moments_screen": t_screen,
        "vp_c16": t_vp_c16,
        "apply_auto": t_apply_auto,
        "apply_c16": t_apply_c16,
        "total_auto": t_total_auto,
        "total_forced_c16": t_total_c16,
        "cal_marginal_auto_ms": cal_marg_auto,
        "cal_marginal_c16_ms": cal_marg_c16,
        "cal_marginal_over_apply_auto": cal_marg_auto / max(t_apply_auto["median_ms"], 1e-6),
        "cal_marginal_over_apply_c16": cal_marg_c16 / max(t_apply_c16["median_ms"], 1e-6),
    }


def suite_v3(run):
    dev = run.device
    vram_gb = (torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)) if dev.type == "cuda" else 0.0

    # V3a: FP64 timing (512 crossover + 1024..8192/16384 + rectangular 4096x16384)
    fp64_shapes = [(3072, 3072), (4096, 4096), (6144, 6144), (8192, 8192), (12288, 12288), (16384, 16384), (4096, 16384)]
    for case, (nr, nc) in enumerate(fp64_shapes):
        def work_fp64():
            dims = run.shape(nr, nc)
            seed = row_seed(3, case, 0)
            x, y = make_pair("asymmetric", *dims, V_DEFAULT, dev, seed, dtype=torch.float64, fast=True)
            del x
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            reps = run.reps(5 if nr <= 4096 else (3 if nr <= 8192 else 2))
            warm = 1 if (run.smoke or nr >= 8192) else 2
            bbp_t = timed(lambda: bbp_matrix(y, V_DEFAULT), dev, reps=reps, warmups=warm)
            v8_t = breakdown_v8_timing(y, V_DEFAULT, seed + 2, q=Q_DEFAULT, tf32=False, reps=reps, warmups=warm)
            res = {
                "shape": list(dims), "precision": "FP64", "vram_gb": vram_gb,
                M_BBP: bbp_t, "v8": v8_t,
                "speedup_auto_vs_bbp": bbp_t["median_ms"] / v8_t["total_auto"]["median_ms"],
                "speedup_c16_vs_bbp": bbp_t["median_ms"] / v8_t["total_forced_c16"]["median_ms"],
            }
            if nr in (3072, 4096) and nr == nc:
                v7_t = timed(lambda: cs7.apply(y, cs7.calibrate(y, V_DEFAULT, seed + 2, m_max=4, q=16)),
                             dev, reps=reps, warmups=1)
                v7_c16 = timed(lambda: cs7.apply(y, cs7.calibrate(y, V_DEFAULT, seed + 2, m_max=4, q=16, family="C16")),
                               dev, reps=reps, warmups=1)
                res["v7_legacy_m4_q16"] = v7_t
                res["v7_legacy_forced_c16"] = v7_c16
                res["v8_over_v7_speedup"] = v7_t["median_ms"] / v8_t["total_auto"]["median_ms"]
                res["v8_c16_over_v7_c16_speedup"] = v7_c16["median_ms"] / v8_t["total_forced_c16"]["median_ms"]
            if (nr == 4096 or (nr == 8192 and vram_gb >= 35.0)) and nr == nc:
                gesvd_t = timed(lambda: bbp_matrix(y, V_DEFAULT, gesvd=True), dev, reps=run.reps(3 if vram_gb >= 35.0 else 1), warmups=1)
                res["GESVD"] = gesvd_t
                res["speedup_auto_vs_gesvd"] = gesvd_t["median_ms"] / v8_t["total_auto"]["median_ms"]
            del y
            return res

        run.case("V3-FP64-timing", f"{nr}x{nc}", work_fp64)

    # V3a-f32: FP32 & TF32 timing (4096..16384 on 24GB L4; +24576 on 40/80GB A100/H100)
    f32_cases = [(3072, "FP32"), (3072, "TF32"), (4096, "FP32"), (4096, "TF32"),
                 (8192, "FP32"), (8192, "TF32"), (16384, "FP32"), (16384, "TF32")]
    if vram_gb >= 65.0:
        f32_cases.extend([(24576, "FP32"), (24576, "TF32")])
    for case, (n_base, label) in enumerate(f32_cases):
        def work_f32():
            dim = run.size(n_base)
            seed = row_seed(3, 20 + case // 2, 0)
            x, y = make_pair("asymmetric", dim, dim, V_DEFAULT, dev, seed, dtype=torch.float32, fast=True)
            del x
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            tf32 = (label == "TF32")
            reps = run.reps(3 if n_base <= 16384 else 2)
            warm = 1
            bbp_t = timed(lambda: bbp_matrix(y, V_DEFAULT, tf32=tf32), dev, reps=reps, warmups=warm)
            v8_t = breakdown_v8_timing(y, V_DEFAULT, seed + 2, q=Q_DEFAULT, tf32=tf32, reps=reps, warmups=warm)
            del y
            return {
                "shape": [dim, dim], "precision": label, "vram_gb": vram_gb,
                M_BBP: bbp_t, "v8": v8_t,
                "speedup_auto_vs_bbp": bbp_t["median_ms"] / v8_t["total_auto"]["median_ms"],
                "speedup_c16_vs_bbp": bbp_t["median_ms"] / v8_t["total_forced_c16"]["median_ms"],
            }

        run.case("V3-F32-TF32-timing", f"{n_base}x{n_base}-{label}", work_f32)

    # V3b: Shared-Gram Mixed-Precision & Cholesky Stability Audit (Fig. 3b)
    prec_cases = [
        (p, v_val, n_sz)
        for (p, v_val) in (("asymmetric", 0.10), ("near_low_rank", 0.10), ("near_low_rank", 0.02))
        for n_sz in (3072, 4096, 8192, 16384)
    ]
    for case, (prior, v_val, n_base) in enumerate(prec_cases):
        def work_prec():
            dim = run.size(n_base)
            seed = row_seed(3, 40 + case, 0)
            x_gpu, y64_gpu = make_pair(prior, dim, dim, v_val, dev, seed, dtype=torch.float64, fast=True)
            stage_cpu = (dim >= 12288 and dev.type == "cuda")
            x_ref = x_gpu.cpu() if stage_cpu else x_gpu
            y64_ref = y64_gpu.cpu() if stage_cpu else y64_gpu
            if stage_cpu:
                del x_gpu, y64_gpu
                torch.cuda.empty_cache()

            def eval_mse(est_gpu):
                if stage_cpu:
                    est_cpu = est_gpu.to(torch.float64).cpu()
                    del est_gpu
                    return float(torch.linalg.vector_norm(est_cpu - x_ref).square() / dim)
                return mse(est_gpu.to(torch.float64), x_ref)

            comp = {}
            for label, dtype, tf32 in (("FP64", torch.float64, False),
                                       ("FP32", torch.float32, False),
                                       ("TF32", torch.float32, True)):
                yy = y64_ref.to(device=dev, dtype=dtype)
                gram = cs8.form_gram(yy, tf32=tf32)
                chol_ok = True
                try:
                    fit_auto, full, _, sc = cs8.calibrate_from_gram(gram, (dim, dim), v_val, seed + 2, q=Q_DEFAULT)
                    fit_c16 = cs8.realize(full, "C16")
                    mse_auto = eval_mse(cs8.apply(yy, fit_auto, gram=gram, tf32=tf32))
                    mse_c16 = eval_mse(cs8.apply(yy, fit_c16, gram=gram, tf32=tf32))
                except Exception:
                    chol_ok = False
                    fit_auto = None
                    mse_auto = None
                    mse_c16 = None
                del gram
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                mse_bbp = eval_mse(bbp_matrix(yy, v_val, tf32=tf32))
                comp[label] = {
                    "chol_ok": chol_ok,
                    "mse_auto": mse_auto,
                    "mse_c16": mse_c16,
                    "mse_bbp": mse_bbp,
                    "deployed": fit_auto.family if fit_auto else "FAILED",
                    "min_raw_eig": float(fit_auto.min_raw_eig) if fit_auto else None,
                    "psd_clamped": bool(fit_auto.psd_clamped) if fit_auto else None,
                    "sentinel_restarts": int(fit_auto.sentinel_restarts) if fit_auto else None,
                    "cond_gram": float(np.linalg.cond(full.gram)) if chol_ok else None,
                }
                del yy
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            # Relative MSE differences vs FP64
            ref_auto = comp["FP64"]["mse_auto"]
            ref_c16 = comp["FP64"]["mse_c16"]
            for label in ("FP32", "TF32"):
                comp[label]["rel_diff_auto_vs_fp64"] = (
                    (comp[label]["mse_auto"] - ref_auto) / ref_auto
                    if (comp[label]["mse_auto"] is not None and ref_auto is not None) else None
                )
                comp[label]["rel_diff_c16_vs_fp64"] = (
                    (comp[label]["mse_c16"] - ref_c16) / ref_c16
                    if (comp[label]["mse_c16"] is not None and ref_c16 is not None) else None
                )
            del x_ref, y64_ref
            return {"prior": prior, "v": v_val, "shape": [dim, dim], "seed": seed, "comparison": comp}

        run.case("V3-precision-audit", f"{prior}-v{v_val}-{n_base}x{n_base}", work_prec)


# ---------------------------------------------------------------------------
# V4: Complex Correlated Massive-MIMO (beta = 2, Fig. 4 + Table II)
# ---------------------------------------------------------------------------

def suite_v4(run):
    dev = run.device
    settings = [
        (nr, nc, v_val, law)
        for (nr, nc) in ((3072, 3072), (3072, 6144))
        for v_val in (0.05, 0.15, 0.30)
        for law in ("gaussian", "laplace", "uniform")
    ]
    for case, (nr, nc, v_val, law) in enumerate(settings):
        def work_mimo():
            dims = run.shape(nr, nc)
            rows = []
            timing = {}
            check_steinhaus = (nr == 3072 and nc == 6144 and v_val == 0.15 and law == "gaussian")
            for draw in range(run.draws(12)):
                seed = row_seed(4, case, draw)
                x, y = make_pair("kronecker", *dims, v_val, dev, seed, kind=law, dtype=torch.complex128)
                spec = compute_spectrum(y, x)
                gram = cs8.form_gram(y)
                edge, _, _ = cs8.estimate_edge_lanczos(gram, seed + 2)
                p_mat = cs8.probes(dims[0], Q_DEFAULT, y.dtype, dev, seed + 3, law="qpsk")
                tau, u_st, w_st, final_edge, restarts = cs8.probe_recurrence_gram(gram, p_mat, edge, 16)
                mom = cs8.moments_from_gram_recurrence(tau, u_st, w_st, dims[0], Q_DEFAULT)
                full = cs8.build_system(mom, final_edge, v_val, dims, 2)
                halves = tuple(cs8.build_system(h, final_edge, v_val, dims, 2) for h in mom.halves)
                cache = {}
                fit_auto, scores = cs8.select(full, halves, use_short_circuit=True, realized=cache)
                fit_nosc, _ = cs8.select(full, halves, use_short_circuit=False, realized=cache)
                fit_auto.sentinel_restarts = restarts
                fit_auto.min_raw_eig = mom.min_raw_eig
                fit_auto.psd_clamped = mom.psd_clamped

                mse_auto = mse(cs8.apply(y, fit_auto, gram=gram), x)
                mse_nosc = mse_auto if (fit_auto.family == fit_nosc.family and np.array_equal(fit_auto.coef, fit_nosc.coef)) else mse(cs8.apply(y, fit_nosc, gram=gram), x)
                bulk_sure = full.score(fit_auto.coef, regularized=False)

                row = {
                    "draw": draw, "seed": seed,
                    "s1_over_B_hat": float(spec.s[0] / final_edge),
                    "rel_sure_err": (bulk_sure - mse_auto) / max(abs(mse_auto), 1e-15),
                    "bbp_grid": bbp_mse_grid(spec, y, v_val, ETA_GRID),
                    "mse": {
                        "Genie": spec.genie,
                        M_LW: lw_mse_grid(spec, y, v_val, (1.0,))["1.0"],
                        M_CHEB: mse_auto,
                        M_CHEB_NOSC: mse_nosc,
                    },
                    "fit": {M_CHEB: fit_record(fit_auto, scores), M_CHEB_NOSC: fit_record(fit_nosc, scores)},
                }
                if check_steinhaus:
                    fit_st, _, _, _ = cs8.calibrate_from_gram(gram, dims, v_val, seed + 2, q=Q_DEFAULT, probe_law="steinhaus", edge=final_edge)
                    row["mse"]["Cheb-SURE m<=4 (Steinhaus)"] = mse(cs8.apply(y, fit_st, gram=gram), x)
                rows.append(row)

                if draw == 0 and law == "gaussian":
                    reps = run.reps(5)
                    bbp_t = timed(lambda: bbp_matrix(y, v_val), dev, reps=reps, warmups=1)
                    v8_t = breakdown_v8_timing(y, v_val, seed + 2, q=Q_DEFAULT, tf32=False, reps=reps, warmups=1)
                    timing = {
                        M_BBP: bbp_t, "v8": v8_t,
                        "speedup_auto_vs_bbp": bbp_t["median_ms"] / v8_t["total_auto"]["median_ms"],
                        "speedup_c16_vs_bbp": bbp_t["median_ms"] / v8_t["total_forced_c16"]["median_ms"],
                    }

            eta = oracle_bandwidth(rows, "bbp_grid", M_BBP, M_BBPO, ETA_GRID)
            g = group(rows, M_BBP, significance=(M_BBP, M_BBPO, M_LW))
            g["abs_rel_sure_err"] = stats([abs(r["rel_sure_err"]) for r in rows])
            return {
                "shape": list(dims), "v": v_val, "noise": law, "beta": 2,
                "rho_rx": 0.85, "rho_tx": 0.70, "q": Q_DEFAULT, "eta": eta,
                "timing_a100": timing, **g,
            }


        run.case("V4-complex-mimo", f"{nr}x{nc}-v{v_val}-{law}", work_mimo)

    # Extra complex GPU timing at 4096^2 and 4096x8192 (Gaussian, v=0.15)
    for t_idx, (nr, nc) in enumerate(((4096, 4096), (4096, 8192))):
        def work_cplx_time():
            dims = run.shape(nr, nc)
            seed = row_seed(4, 90 + t_idx, 0)
            _, y = make_pair("kronecker", *dims, 0.15, dev, seed, kind="gaussian", dtype=torch.complex128)
            reps = run.reps(3)
            bbp_t = timed(lambda: bbp_matrix(y, 0.15), dev, reps=reps, warmups=1)
            v8_t = breakdown_v8_timing(y, 0.15, seed + 2, q=Q_DEFAULT, tf32=False, reps=reps, warmups=1)
            del y
            return {
                "shape": list(dims), "v": 0.15, "beta": 2,
                M_BBP: bbp_t, "v8": v8_t,
                "speedup_auto_vs_bbp": bbp_t["median_ms"] / v8_t["total_auto"]["median_ms"],
                "speedup_c16_vs_bbp": bbp_t["median_ms"] / v8_t["total_forced_c16"]["median_ms"],
            }
        run.case("V4-complex-timing", f"{nr}x{nc}", work_cplx_time)


# ---------------------------------------------------------------------------
# V5: Supplement S-II/S-III Lightweight Streaming Benchmark (4 Scenarios + Timing)
# ---------------------------------------------------------------------------

def suite_v5(run):
    dev = run.device
    n_frames = 4 if run.smoke else 16
    scenarios = ("near_low_rank_ramp10", "asymmetric_ramp10", "isolated_rank1_spike25", "orthogonal_top_swap")

    for s_idx, scen in enumerate(scenarios):
        def work_stream():
            n = run.size(3072)
            n_draws = run.draws(8)
            prior = "near_low_rank" if scen == "near_low_rank_ramp10" else "asymmetric"
            ramp = np.linspace(1.0, 1.10, n_frames)
            frame_records = [[] for _ in range(n_frames)]
            action_counts_a = Counter()
            action_counts_ab = Counter()
            ritz_trace_agg = {
                "triggers": 0, "polish_triggered": 0, "polish_steps_total": 0,
                "accepted": 0, "rejected": 0, "max_r1_before": 0.0, "max_r1_after_accepted": 0.0,
            }

            for draw in range(n_draws):
                seed = row_seed(5, s_idx, draw)
                x0 = signal(prior, n, n, dev, seed)
                u0, s0, vh0 = svd_exact(x0)
                # Build orthogonal unit vectors for spike / orthogonal-swap scenarios
                g_spk = rng_for(dev, seed + 777)
                u_orth = torch.randn((n, 1), dtype=x0.dtype, device=dev, generator=g_spk)
                u_orth = u_orth - u0[:, :1] * (u0[:, :1].mH @ u_orth)
                u_orth = u_orth / torch.linalg.vector_norm(u_orth)
                v_orth = torch.randn((n, 1), dtype=x0.dtype, device=dev, generator=g_spk)
                v_orth = v_orth - vh0[:1, :].mH * (vh0[:1, :] @ v_orth)
                v_orth = v_orth / torch.linalg.vector_norm(v_orth)

                fit1 = None
                tau1 = None
                fit_guard = None
                u_a = None
                fit_a = None
                tau_a = None
                u_ab = None
                fit_ab = None
                tau_ab = None
                u_warm = None
                b1_edge = None

                for k in range(n_frames):
                    if scen in ("near_low_rank_ramp10", "asymmetric_ramp10"):
                        amp = float(ramp[k])
                        truth = amp * x0
                    elif scen == "isolated_rank1_spike25":
                        if k < (1 if run.smoke else 4):
                            truth = x0
                        else:
                            # Exact +25% clean top singular value (isolated rank-1 spike)
                            spk_amp = 1.25 * float(s0[0])
                            truth = x0 + (spk_amp - float(s0[0])) * (u0[:, :1] @ vh0[:1, :])
                    else:  # orthogonal_top_swap
                        if k < (1 if run.smoke else 4):
                            truth = x0
                        else:
                            # Remove original top direction and inject orthogonal +25% clean outlier
                            spk_amp = 1.25 * float(s0[0])
                            truth = x0 - float(s0[0]) * (u0[:, :1] @ vh0[:1, :]) + spk_amp * (u_orth @ v_orth.mH)

                    y_k = truth + noise((n, n), V_DEFAULT, "gaussian", x0.dtype, dev, seed + 50_000 + k)
                    gram_k = cs8.form_gram(y_k)
                    spec_k = compute_spectrum(y_k, truth, gram=gram_k)

                    if k == 0:
                        fit1, full1, u1_0, _ = cs8.calibrate_from_gram(gram_k, (n, n), V_DEFAULT, seed + 2, q=Q_DEFAULT)
                        tau1 = full1.tau_mean
                        b1_edge = fit1.scale
                        # Static widened-domain baseline (c_g=1.12, exterior weight 1/99, C16) on Frame 1
                        p_mat = cs8.probes(n, Q_DEFAULT, y_k.dtype, dev, seed + 3)
                        tau_g, u_g, w_g, edge_g, _ = cs8.probe_recurrence_gram(gram_k, p_mat, b1_edge, 16)
                        mom_g = cs8.moments_from_gram_recurrence(tau_g, u_g, w_g, n, Q_DEFAULT)
                        sys_g = cs7.build_system(cs7.Moments(mom_g.gram, mom_g.tau), edge_g, V_DEFAULT, (n, n), 1,
                                                 c_g=1.12, exterior_weight=1.0 / 99.0)
                        fit_guard_7 = cs7.realize(sys_g, "C16")
                        fit_guard = cs8.Fit("C16", fit_guard_7.graph, fit_guard_7.coef, fit_guard_7.scale)
                        u_a = u_ab = u_warm = u1_0
                        fit_a = fit_ab = fit1
                        tau_a = tau_ab = tau1

                    def recal_cb(g_mat, u_hint, _k=k, _seed=seed):
                        f_new, full_new, u_new, _ = cs8.calibrate_from_gram(
                            g_mat, (n, n), V_DEFAULT, _seed + 1000 + _k, q=Q_DEFAULT, warm_vec=u_hint)
                        return f_new, full_new, u_new

                    mon_seed = seed + 60_000 + k
                    tr_ab = {}
                    x_fixed = cs8.apply(y_k, fit1, gram=gram_k)
                    x_guard = cs8.apply(y_k, fit_guard, gram=gram_k)
                    x_a, act_a, u_a, fit_a, tau_a = cs8.streaming_step(
                        y_k, gram_k, fit_a, tau_a, V_DEFAULT, u_a, mon_seed,
                        mode="branch_a", recal_fn=recal_cb)
                    x_ab, act_ab, u_ab, fit_ab, tau_ab = cs8.streaming_step(
                        y_k, gram_k, fit_ab, tau_ab, V_DEFAULT, u_ab, mon_seed,
                        mode="branch_ab", recal_fn=recal_cb, trace=tr_ab)
                    if tr_ab.get("branch_b_triggered"):
                        ritz_trace_agg["triggers"] += 1
                        if tr_ab["polish_steps"] > 0:
                            ritz_trace_agg["polish_triggered"] += 1
                            ritz_trace_agg["polish_steps_total"] += int(tr_ab["polish_steps"])
                        ritz_trace_agg["max_r1_before"] = max(ritz_trace_agg["max_r1_before"], float(tr_ab["r1_before"]))
                        if tr_ab["accepted"]:
                            ritz_trace_agg["accepted"] += 1
                            ritz_trace_agg["max_r1_after_accepted"] = max(ritz_trace_agg["max_r1_after_accepted"], float(tr_ab["r1_after"]))
                        else:
                            ritz_trace_agg["rejected"] += 1
                    # Per-frame warm-started recalibration
                    if k == 0:
                        x_warm = x_fixed
                    else:
                        f_w, _, u_warm, _ = cs8.calibrate_from_gram(
                            gram_k, (n, n), V_DEFAULT, seed + 4000 + k, q=Q_DEFAULT, warm_vec=u_warm)
                        x_warm = cs8.apply(y_k, f_w, gram=gram_k)

                    action_counts_a[act_a] += 1
                    action_counts_ab[act_ab] += 1

                    frame_records[k].append({
                        "frame": k + 1,
                        "s1_over_B1": float(spec_k.s[0] / b1_edge),
                        "outside_B1": bool(spec_k.s[0] > b1_edge),
                        "ritz_guard_trace": dict(tr_ab),
                        "mse": {
                            "Genie": spec_k.genie,
                            "Fixed B1": mse(x_fixed, truth),
                            "Guard collar (v7)": mse(x_guard, truth),
                            "Branch A": mse(x_a, truth),
                            "Branch A+B": mse(x_ab, truth),
                            "Per-frame warm recal": mse(x_warm, truth),
                            M_BBP: bbp_mse_grid(spec_k, y_k, V_DEFAULT, (1.0,))["1.0"],
                        },
                    })

            by_frame = []
            for k in range(n_frames):
                recs = frame_records[k]
                by_frame.append({
                    "frame": k + 1,
                    "outside_B1_count": int(sum(r["outside_B1"] for r in recs)),
                    "s1_over_B1": stats([r["s1_over_B1"] for r in recs]),
                    "mse": group(recs)["mse"],
                })
            # Compute worst-frame and mean-frame excess over Genie (in %)
            methods = ("Fixed B1", "Guard collar (v7)", "Branch A", "Branch A+B", "Per-frame warm recal", M_BBP)
            summary_policies = {}
            for m in methods:
                excess_pct = [100.0 * (bf["mse"][m]["mean"] - bf["mse"]["Genie"]["mean"]) / bf["mse"]["Genie"]["mean"] for bf in by_frame]
                summary_policies[m] = {
                    "frame1_excess_pct": float(excess_pct[0]),
                    "mean_excess_pct": float(np.mean(excess_pct)),
                    "worst_frame_excess_pct": float(np.max(excess_pct)),
                    "worst_frame_idx": int(np.argmax(excess_pct) + 1),
                    "final_frame_mse": float(by_frame[-1]["mse"][m]["mean"]),
                }
            return {
                "scenario": scen, "shape": [n, n], "v": V_DEFAULT, "n_frames": n_frames, "n_draws": n_draws,
                "action_counts_branch_a": dict(action_counts_a),
                "action_counts_branch_ab": dict(action_counts_ab),
                "ritz_guard_trace": ritz_trace_agg,
                "policy_summary": summary_policies,
                "frames": by_frame,
            }

        run.case("V5-streaming", scen, work_stream)

    # V5-timing: REAL end-to-end K=16 streaming loop timing on A100 at 3072^2, 4096^2, 8192^2
    for idx, n_base in enumerate((3072, 4096, 8192)):
        def stream_timing():
            n = run.size(n_base)
            k_loop = 4 if run.smoke else 16
            seed = row_seed(5, 20 + idx, 0)
            _, y = make_pair("asymmetric", n, n, V_DEFAULT, dev, seed, fast=True)
            gram = cs8.form_gram(y)
            fit1, full1, u1, _ = cs8.calibrate_from_gram(gram, (n, n), V_DEFAULT, seed + 2, q=Q_DEFAULT)
            reps = run.reps(3 if n_base <= 4096 else 2)
            t_gram = timed(lambda: cs8.form_gram(y), dev, reps=reps, warmups=1)
            t_apply = timed(lambda: cs8.apply(y, fit1, gram=gram), dev, reps=reps, warmups=1)
            t_mon3 = timed(lambda: cs8.streaming_monitor_3vec(gram, u1, seed + 5, steps=4), dev, reps=reps, warmups=1)
            t_recal = timed(lambda: cs8.calibrate_from_gram(gram, (n, n), V_DEFAULT, seed + 6, q=Q_DEFAULT, warm_vec=u1)[0],
                            dev, reps=reps, warmups=1)
            t_bbp = timed(lambda: bbp_matrix(y, V_DEFAULT), dev, reps=reps, warmups=1)
            del gram

            # Real end-to-end K-frame measured GPU loop (Frame 1 calibrate + K-1 Branch A reuse/rescale frames,
            # with recalibration callback wired, matched seed+2, warmup=1, and repeated trials taking median)
            ramp_t = np.linspace(1.0, 1.10, k_loop)

            def run_k_branch_a():
                g0 = cs8.form_gram(y)
                f_cur, full_cur, u_cur, _ = cs8.calibrate_from_gram(g0, (n, n), V_DEFAULT, seed + 2, q=Q_DEFAULT)
                tau_cur = full_cur.tau_mean
                _ = cs8.apply(y, f_cur, gram=g0)

                def _recal(gm, uh):
                    fn, fln, un, _ = cs8.calibrate_from_gram(gm, (n, n), V_DEFAULT, seed + 500, q=Q_DEFAULT, warm_vec=uh)
                    return fn, fln, un

                for fk in range(1, k_loop):
                    yk = y * float(ramp_t[fk])
                    gk = cs8.form_gram(yk)
                    _, _, u_cur, f_cur, tau_cur = cs8.streaming_step(
                        yk, gk, f_cur, tau_cur, V_DEFAULT, u_cur, seed + 200 + fk,
                        mode="branch_a", recal_fn=_recal)
                    del yk, gk
                return f_cur

            def run_k_bbp():
                out = None
                for fk in range(k_loop):
                    yk = y * float(ramp_t[fk])
                    out = bbp_matrix(yk, V_DEFAULT)
                    del yk
                return out

            e2e_reps = run.reps(3 if n_base <= 4096 else 2)
            t_e2e_a = timed(run_k_branch_a, dev, reps=e2e_reps, warmups=1)
            t_e2e_bbp = timed(run_k_bbp, dev, reps=e2e_reps, warmups=1)
            e2e_a_per_frame = t_e2e_a["median_ms"] / k_loop
            e2e_bbp_per_frame = t_e2e_bbp["median_ms"] / k_loop

            # Also time K=16 Branch A+B and matched BBP-EVD on a +25% isolated rank-1 spike stream at 3072^2
            e2e_ab_per_frame = None
            e2e_bbp_spike_per_frame = None
            e2e_ab_speedup = None
            if n_base == 3072:
                g0_s = cs8.form_gram(y)
                lam_s, u_s = torch.linalg.eigh(g0_s)
                s_top = float(lam_s[-1].clamp_min(0.0).sqrt())
                u_top = u_s[:, -1:]
                v_top = (y.mH @ u_top) / max(s_top, 1e-12)
                y_spike = y + (0.25 * s_top) * (u_top @ v_top.mH)
                del g0_s, lam_s, u_s

                spike_start = 1 if run.smoke else 4

                def run_k_branch_ab():
                    g0 = cs8.form_gram(y)
                    f_cur, full_cur, u_cur, _ = cs8.calibrate_from_gram(g0, (n, n), V_DEFAULT, seed + 2, q=Q_DEFAULT)
                    tau_cur = full_cur.tau_mean
                    _ = cs8.apply(y, f_cur, gram=g0)

                    def _recal_ab(gm, uh):
                        fn, fln, un, _ = cs8.calibrate_from_gram(gm, (n, n), V_DEFAULT, seed + 500, q=Q_DEFAULT, warm_vec=uh)
                        return fn, fln, un

                    for fk in range(1, k_loop):
                        yk = y if fk < spike_start else y_spike
                        gk = cs8.form_gram(yk)
                        _, _, u_cur, f_cur, tau_cur = cs8.streaming_step(
                            yk, gk, f_cur, tau_cur, V_DEFAULT, u_cur, seed + 200 + fk,
                            mode="branch_ab", recal_fn=_recal_ab)
                        del gk
                    return f_cur

                def run_k_bbp_spike():
                    out = None
                    for fk in range(k_loop):
                        yk = y if fk < spike_start else y_spike
                        out = bbp_matrix(yk, V_DEFAULT)
                    return out

                t_e2e_ab = timed(run_k_branch_ab, dev, reps=e2e_reps, warmups=1)
                t_e2e_bbp_sp = timed(run_k_bbp_spike, dev, reps=e2e_reps, warmups=1)
                e2e_ab_per_frame = t_e2e_ab["median_ms"] / k_loop
                e2e_bbp_spike_per_frame = t_e2e_bbp_sp["median_ms"] / k_loop
                e2e_ab_speedup = e2e_bbp_spike_per_frame / e2e_ab_per_frame
                del y_spike

            per_frame_reuse = t_gram["median_ms"] + t_mon3["median_ms"] + t_apply["median_ms"]
            per_frame_warm_recal = t_gram["median_ms"] + t_recal["median_ms"] + t_apply["median_ms"]
            amortized = {}
            for k in (1, 4, 16):
                a_ms = (per_frame_warm_recal + (k - 1) * per_frame_reuse) / k
                amortized[str(k)] = {
                    "branch_a_reuse_ms": a_ms,
                    "per_frame_warm_recal_ms": per_frame_warm_recal,
                    "bbp_ms": t_bbp["median_ms"],
                    "branch_a_vs_bbp_speedup": t_bbp["median_ms"] / a_ms,
                    "warm_recal_vs_bbp_speedup": t_bbp["median_ms"] / per_frame_warm_recal,
                }
            del y
            out_row = {
                "shape": [n, n], "deployed_fit1": fit1.family, "k_measured": k_loop,
                "e2e_workload": "K=16 Branch A 10% ramp (matched seed+2, recal wired, warmup=1, median reps)",
                "gram_ms": t_gram["median_ms"], "monitor3_ms": t_mon3["median_ms"],
                "warm_recal_marginal_ms": t_recal["median_ms"], "apply_ms": t_apply["median_ms"],
                "bbp_ms": t_bbp["median_ms"],
                "e2e_branch_a_per_frame_ms": e2e_a_per_frame,
                "e2e_bbp_per_frame_ms": e2e_bbp_per_frame,
                "e2e_branch_a_vs_bbp_speedup": e2e_bbp_per_frame / e2e_a_per_frame,
                "warm_recal_over_apply": t_recal["median_ms"] / max(t_apply["median_ms"], 1e-6),
                "amortized": amortized,
            }
            if e2e_ab_per_frame is not None:
                out_row["e2e_branch_ab_spike_per_frame_ms"] = e2e_ab_per_frame
                out_row["e2e_bbp_spike_per_frame_ms"] = e2e_bbp_spike_per_frame
                out_row["e2e_branch_ab_spike_vs_bbp_speedup"] = e2e_ab_speedup
            return out_row

        run.case("V5-stream-timing", f"{n_base}x{n_base}", stream_timing)


# ---------------------------------------------------------------------------
# Runner, Checkpointing, and Compact Summary Export
# ---------------------------------------------------------------------------

def hardware_meta(device) -> dict:
    meta = {
        "os": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
        "cuda": torch.version.cuda, "cpu_logical_cores": os.cpu_count(),
        "thread_limit": THREADS, "device": str(device), "host_cpu": platform.processor(),
    }
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                meta["host_cpu"] = line.split(":", 1)[1].strip()
                break
    if device.type == "cuda":
        prop = torch.cuda.get_device_properties(device)
        meta.update({
            "gpu": prop.name, "vram_bytes": prop.total_memory,
            "gpu_compute_capability": list(torch.cuda.get_device_capability(device)),
            "nvidia_smi": subprocess.check_output(["nvidia-smi"], text=True).strip(),
        })
    return meta


def strip_draws(obj):
    """Create compact summary dict stripping raw per-draw arrays while keeping every aggregate."""
    if isinstance(obj, dict):
        return {k: strip_draws(v) for k, v in obj.items() if k not in ("draws", "samples_ms", "nvidia_smi")}
    if isinstance(obj, list):
        return [strip_draws(x) for x in obj]
    return obj


def write_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


class Run:
    def __init__(self, device, smoke: bool, output: Path, *, resume: bool = False):
        self.device = device
        self.smoke = smoke
        self.output = output
        self.output.mkdir(parents=True, exist_ok=True)
        self.path = output / ("v9_smoke.json" if smoke else "colab_v9_a100_3k_verified.json")
        self.summary_path = output / ("v9_smoke_summary.json" if smoke else "colab_v9_a100_3k_summary.json")
        self.partial = output / ("v9_smoke_ckpt.json" if smoke else "v9_checkpoint.json")
        self.journal = output / ("v9_smoke.jsonl" if smoke else "v9_progress.jsonl")
        self.seconds = 0.0
        src = Path(__file__).resolve().parent
        vp_backend = cs8.warmup_vp_c99()
        source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(src.glob("*.py"))}
        self.data = {
            "version": "v9_a100_3k", "status": "RUNNING",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "profile": "smoke" if smoke else "full",
            "hardware": hardware_meta(device),
            "source_sha256": source_hashes,
            "design": {
                "seed": SEED, "unit": "squared Frobenius error / N_r",
                "default_q": Q_DEFAULT, "m_max": 4, "d_max": 16,
                "edge": {"method": "block_lanczos_syncfree", "steps": 8, "width": 2, "margin": 1.025, "norm_sentinel": 1.02},
                "ridge_kappa_v": 0.35, "min_dim": 3072, "eps_tier": 0.001, "eps_deg": 0.0005, "eps_vp_short_circuit": 0.0005,
                "vp_backend": vp_backend, "vp_max_fev": 80, "vp_tol": 1e-9, "version_tag": "v9.3_c99_vp_unified_single_hash",
            },
            "cases": {}, "errors": {}, "case_seconds": {},
        }
        if resume and self.partial.exists():
            prev = json.loads(self.partial.read_text(encoding="utf-8"))
            if prev.get("source_sha256") == source_hashes and prev["hardware"].get("gpu") == self.data["hardware"].get("gpu"):
                self.seconds = prev.get("wall_clock_seconds", 0.0)
                for k in ("cases", "errors", "case_seconds", "created_utc"):
                    self.data[k] = prev[k]
                print(f"Resumed checkpoint with {sum(len(v) for v in self.data['cases'].values())} completed cases.", flush=True)
        self.started = perf_counter()
        print(f"V9 Hardware: {self.data['hardware'].get('gpu', 'CPU')} | {self.data['hardware']['host_cpu']}", flush=True)

    def size(self, n: int) -> int:
        return min(n, 192) if self.smoke else n

    def shape(self, nr: int, nc: int) -> tuple[int, int]:
        return (max(64, round(nr * 192 / nc)), 192) if self.smoke else (nr, nc)

    def draws(self, n: int) -> int:
        return 2 if self.smoke else n

    def reps(self, n: int) -> int:
        return 1 if self.smoke else n

    def elapsed(self) -> float:
        return self.seconds + perf_counter() - self.started

    def case(self, suite: str, label: str, fn):
        key = f"{suite}/{label}"
        sec = self.data["cases"].setdefault(suite, {})
        if label in sec:
            return
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()
        t0 = perf_counter()
        print(f"V9 START {key}", flush=True)
        try:
            res = fn()
            json.dumps(res, allow_nan=False)
            sec[label] = res
            self.data["errors"].pop(key, None)
            status = "OK"
        except Exception:
            if self.smoke or suite == "V0":
                raise
            self.data["errors"][key] = traceback.format_exc()
            status = "FAILED"
        dt = perf_counter() - t0
        self.data["case_seconds"][key] = dt
        self.data["wall_clock_seconds"] = self.elapsed()
        write_json(self.partial, self.data)
        with self.journal.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"case": key, "status": status, "seconds": dt}, allow_nan=False) + "\n")
        print(f"V9 {status} {key} ({dt:.2f}s | total {self.elapsed():.1f}s)", flush=True)
        if status == "FAILED":
            print(self.data["errors"][key], flush=True)

    def finish(self) -> int:
        self.data["status"] = "PARTIAL" if self.data["errors"] else "COMPLETED"
        self.data["wall_clock_seconds"] = self.elapsed()
        self.data["finished_utc"] = datetime.now(timezone.utc).isoformat()
        target = self.output / "colab_v9_a100_3k_partial.json" if self.data["errors"] else self.path
        write_json(target, self.data)
        compact = strip_draws(self.data)
        write_json(self.summary_path, compact)
        raw_full = target.read_bytes()
        raw_sum = self.summary_path.read_bytes()
        digest_full = hashlib.sha256(raw_full).hexdigest()
        digest_sum = hashlib.sha256(raw_sum).hexdigest()
        archive = target.with_suffix(".zip")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(target, target.name)
            zf.write(self.summary_path, self.summary_path.name)
            zf.write(self.journal, self.journal.name)
        drive = Path("/content/drive/MyDrive")
        backup = None
        if self.device.type == "cuda" and drive.is_dir():
            dest = drive / "tsp_cheb_v9_a100_3k" / "results"
            dest.mkdir(parents=True, exist_ok=True)
            for f in (target, self.summary_path, archive, self.journal):
                shutil.copy2(f, dest / f.name)
            backup = str(dest)
        meta_out = {
            "status": self.data["status"], "profile": self.data["profile"],
            "full_json_bytes": len(raw_full), "full_json_sha256": digest_full,
            "summary_json_bytes": len(raw_sum), "summary_json_sha256": digest_sum,
            "json_path": str(target), "summary_path": str(self.summary_path),
            "archive_path": str(archive), "drive_backup": backup,
            "gpu": self.data["hardware"].get("gpu"), "vram_bytes": self.data["hardware"].get("vram_bytes"),
            "wall_clock_seconds": self.data["wall_clock_seconds"],
            "completed_cases": {k: len(v) for k, v in self.data["cases"].items()},
            "errors": list(self.data["errors"]),
        }
        print("=== COLAB_JSON_BEGIN ===", flush=True)
        print(json.dumps(meta_out, allow_nan=False), flush=True)
        print("=== COLAB_JSON_END ===", flush=True)
        return int(bool(self.data["errors"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Fast end-to-end smoke check across all suites")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--resume", action="store_true", help="Resume from matching checkpoint")
    parser.add_argument("--suites", nargs="*", default=None, help="Optional subset: V0 V1 V2 V3 V4 V5")
    parser.add_argument("--out", type=Path, default=Path("/content/v9_results"))
    args = parser.parse_args()
    if args.device == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA unavailable")
        gpu_name = torch.cuda.get_device_name(0)
        if not ("A100" in gpu_name or "H100" in gpu_name):
            raise RuntimeError(f"HARD HARDWARE GATE FAILED: requires NVIDIA A100 or H100, got '{gpu_name}'!")
        print(f"HARD HARDWARE GATE PASSED: {gpu_name}", flush=True)
    torch.set_num_threads(THREADS)
    torch.backends.cuda.matmul.allow_tf32 = False
    suite_map = {"V0": suite_v0, "V1": suite_v1, "V2": suite_v2, "V3": suite_v3, "V4": suite_v4, "V5": suite_v5}
    wanted = args.suites if args.suites else ["V0", "V1", "V2", "V3", "V4", "V5"]
    with torch.inference_mode(), threadpool_limits(limits=THREADS):
        run = Run(torch.device(args.device), args.smoke, args.out, resume=args.resume)
        for s_name in wanted:
            suite_map[s_name](run)
        return run.finish()


if __name__ == "__main__":
    raise SystemExit(main())
