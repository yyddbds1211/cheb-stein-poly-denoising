"""R3 Stage-2 Targeted A100 Supplement (reuses exact matched.py + cheb_stein_v8.py).

Closes the three scientific gaps identified in the R3 audit:
  Part A: Full-scale P16 vs C16 timing & accuracy curve aligned with Table 1 & Table 2
          (3072x6144 real/complex + square 3072^2..16384^2 in FP64).
  Part B: Table 7 spiked_powerlaw attribution (16 paired trials at 3072^2, v=0.10):
          separates d=16 degree limit (P16 vs BBP) from C16 compression loss (C16 vs P16).
  Part C: High-SNR FP64/FP32/TF32 precision stability (near_low_rank, v=0.02, 3072^2 & 8192^2):
          compares Chebyshev block-Clenshaw (P16) vs monomial circuit (C16).
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "4"

import json
import math
import statistics as stat
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t as student
from threadpoolctl import threadpool_limits

import bench_large_scale_gpu as bls
import cheb_stein_v8 as cs
import matched as m
from design import PROFILES, digest, dump


def _paired_ci(diffs):
    arr = [float(x) for x in diffs]
    n = len(arr)
    mu = float(stat.mean(arr))
    se = float(stat.stdev(arr) / math.sqrt(n)) if n > 1 else 0.0
    half = float(student.ppf(0.975, n - 1)) * se if n > 1 else 0.0
    return dict(n=n, mean=mu, se=se, lo95=mu - half, hi95=mu + half,
                neg_count=sum(x < 0 for x in arr))


def _bbp_evd_gpu(y, x, v):
    """Exact Table 7 default BBP (Cauchy a=1) + Genie on GPU from shared Gram EVD."""
    n, N = y.shape
    gamma = n / float(N)
    gram = cs.form_gram(y)
    evals, U = torch.linalg.eigh(gram)
    evals = torch.clamp(evals, min=0.0)
    s = torch.sqrt(evals)
    # Thin right singular vectors V = Y^H U / s
    s_safe = torch.clamp(s, min=1e-12)
    V = (y.mH @ U) / s_safe.unsqueeze(0)
    # Genie overlaps Re(u_i^H X v_i)
    ov = torch.sum(U.conj() * (x @ V), dim=0).real
    x_genie = (U * ov.unsqueeze(0)) @ V.mH
    mse_genie = m.sq(x_genie - x)
    # Default Cauchy BBP (a = 1.0)
    ev_np = evals.cpu().numpy()
    s_np = s.cpu().numpy()
    eta = np.maximum(ev_np, v / 4.0) / math.sqrt(n)
    diff = ev_np[None, :] - ev_np[:, None]
    H = np.mean(diff / (diff * diff + eta[:, None] ** 2), axis=1)
    f_bbp = s_np * (1.0 + 2.0 * gamma * v * H) - (1.0 - gamma) * v / np.maximum(s_np, 1e-12)
    f_bbp = np.maximum(f_bbp, 0.0)
    f_t = torch.as_tensor(f_bbp, dtype=s.dtype, device=y.device)
    x_bbp = (U * f_t.unsqueeze(0)) @ V.mH
    mse_bbp = m.sq(x_bbp - x)
    del gram, evals, U, V, x_genie, x_bbp
    return dict(genie=mse_genie, bbp=mse_bbp)


def _make_spiked_powerlaw(n, N, v, seed, device):
    """Bit-exact replica of bench_v9_a100_3k.py spiked_powerlaw (Table 7)."""
    rank = min(12, n // 4)
    bulk = (np.arange(1, n - rank + 1) / float(n)) ** (-0.30)
    s = np.r_[np.linspace(8.0, 3.2, rank), bulk * (0.75 / math.sqrt(float(np.mean(bulk ** 2))))]
    s = s / math.sqrt(float(np.mean(s ** 2)))
    rng = torch.Generator(device=device).manual_seed(seed)
    def haar(nrow):
        u, r = torch.linalg.qr(torch.randn((nrow, n), dtype=torch.float64, device=device, generator=rng), mode="reduced")
        z = r.diagonal()
        return u * (z / z.abs().clamp_min(1e-30))
    left = haar(n)
    right = haar(N)
    x = (left * torch.as_tensor(s, dtype=torch.float64, device=device)) @ right.mH
    del left, right
    gen = torch.Generator(device=device).manual_seed(seed + 1)
    y = x + torch.randn((n, N), dtype=torch.float64, device=device, generator=gen) * math.sqrt(v / float(N))
    return x, y


def _make_fast_profile(prior, n, N, v, seed, device, dtype=torch.float64):
    """Fast orthogonal block-permutation spectrum generator matching Table 1 timing setup."""
    prof = np.array(PROFILES[prior])
    bounds = np.r_[0.0, np.cumsum(prof[:, 2])]
    u = (np.arange(n) + 0.5) / n
    idx = np.searchsorted(bounds[1:], u)
    a, b, w = prof[idx].T
    s = a + (b - a) * (u - bounds[idx]) / w
    s = s / np.sqrt(np.mean(s * s))
    s_t = torch.as_tensor(s, dtype=dtype, device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    x = bls._apply_fast_ortho_spectrum_gpu(s_t, n, N, dtype, device, gen)
    gen_n = torch.Generator(device=device).manual_seed(seed + 1)
    y = x + torch.randn((n, N), dtype=dtype, device=device, generator=gen_n) * math.sqrt(v / float(N))
    return x, y


def _ps6_generic_dtype(y, g, scale, blocks):
    """Generic dtype (FP32 / TF32 / FP64) 6-product Chebyshev block-Clenshaw evaluator."""
    r = 2.0 / (scale * scale)
    t = r * g
    t.diagonal().sub_(1.0)
    t2 = 2.0 * (t @ t)
    t2.diagonal().sub_(1.0)
    t3 = 2.0 * (t @ t2) - t
    t4 = 2.0 * (t2 @ t2)
    t4.diagonal().sub_(1.0)
    def combine(j, a, x_m, b, z_m, offset=0.0):
        c0, c1, c2, c3 = map(float, blocks[4 * j:4 * j + 4])
        val = c1 * t + c2 * t2 + c3 * t3
        val.add_(x_m, alpha=a)
        if b:
            val.add_(z_m, alpha=b)
        val.diagonal().add_(c0 + offset)
        return val
    top = float(blocks[16])
    b3 = combine(3, 2.0 * top, t4, 0.0, t4)
    b2 = combine(2, 2.0, t4 @ b3, 0.0, t, -top)
    b1 = combine(1, 2.0, t4 @ b2, -1.0, b3)
    gain = combine(0, 1.0, t4 @ b1, -1.0, b2)
    return gain @ y


@torch.no_grad()
def run_part_a_rect_and_scaling(device):
    print("\n=== PART A: 3072x6144 (Table 2/6) + Square Scaling 3072^2..16384^2 (FP64) ===", flush=True)
    rect_results = []
    # A1: 3072x6144 real & complex (aligned with Table 2 & Table 6)
    rect_specs = [
        dict(label="rect-asym-real", prior="asymmetric", n=3072, N=6144, v=0.10, beta=1, Q=8, draws=16, timed=4, exact=4, warm=2, reps=7, id=60),
        dict(label="rect-nlr-real", prior="near_low_rank", n=3072, N=6144, v=0.10, beta=1, Q=8, draws=16, timed=4, exact=4, warm=2, reps=7, id=61),
        dict(label="rect-asym-cplx", prior="asymmetric", n=3072, N=6144, v=0.10, beta=2, Q=8, draws=12, timed=4, exact=4, warm=2, reps=7, id=62),
        dict(label="rect-nlr-cplx", prior="near_low_rank", n=3072, N=6144, v=0.10, beta=2, Q=8, draws=12, timed=4, exact=4, warm=2, reps=7, id=63),
    ]
    for sp in rect_specs:
        t0 = time.perf_counter()
        rows_sp = [m.trial(sp, j, device) for j in range(sp["draws"])]
        p16_m = [r["methods"]["P16"]["mse"] for r in rows_sp]
        c16_m = [r["methods"]["C16"]["mse"] for r in rows_sp]
        auto_m = [r["methods"]["Auto"]["mse"] for r in rows_sp]
        tm_summ = {}
        for scope, arms in (("apply", ("P16", "C16", "C16via6", "P12", "Auto")), ("total", ("P16", "C16", "P12", "Auto"))):
            tm_summ[scope] = {}
            for a in arms:
                meds = [stat.median(r["timing"][scope]["ms"][a]) for r in rows_sp[:sp["timed"]]]
                p16_meds = [stat.median(r["timing"][scope]["ms"]["P16"]) for r in rows_sp[:sp["timed"]]]
                tm_summ[scope][a] = dict(
                    median_ms=float(np.median(meds)),
                    speedup_vs_P16=float(np.median(np.array(p16_meds) / np.array(meds))),
                )
        rec = dict(
            label=sp["label"], shape=[sp["n"], sp["N"]], beta=sp["beta"], prior=sp["prior"],
            draws=sp["draws"],
            mean_P16=float(stat.mean(p16_m)), mean_C16=float(stat.mean(c16_m)), mean_Auto=float(stat.mean(auto_m)),
            gap_C16_vs_P16_pct=100.0 * (stat.mean(c16_m) - stat.mean(p16_m)) / stat.mean(p16_m),
            paired_C16_minus_P16=_paired_ci([c - p for c, p in zip(c16_m, p16_m)]),
            mean_score_gap=float(stat.mean(r["methods"]["C16"]["score_gap"] for r in rows_sp)),
            max_circuit_rel=float(max(r["methods"]["C16"]["circuit_rel"] for r in rows_sp)),
            timing=tm_summ,
            wall_s=time.perf_counter() - t0,
        )
        rect_results.append(rec)
        print(f"  [{sp['label']}] gap={rec['gap_C16_vs_P16_pct']:+.4f}% | "
              f"apply C16/P16={tm_summ['apply']['C16']['speedup_vs_P16']:.3f}x "
              f"(C16via6/C16={tm_summ['apply']['C16via6']['median_ms']/tm_summ['apply']['C16']['median_ms']:.3f}x) | "
              f"total C16/P16={tm_summ['total']['C16']['speedup_vs_P16']:.3f}x ({rec['wall_s']:.1f}s)", flush=True)

    # A2: Square FP64 scaling curve 3072..16384 (asymmetric, v=0.10, Q=8)
    scale_results = []
    scale_grid = [
        (3072, 3, 2, 7),
        (4096, 3, 2, 7),
        (6144, 3, 2, 7),
        (8192, 3, 2, 5),
        (12288, 3, 2, 5),
        (16384, 2, 1, 4),
    ]
    for idx_s, (n, n_inputs, warm, reps) in enumerate(scale_grid):
        t0 = time.perf_counter()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        per_in_apply = {a: [] for a in ("P16", "C16", "C16via6", "P12")}
        per_in_total = {a: [] for a in ("P16", "C16", "P12", "Auto")}
        deltas = []
        gaps = []
        p16_mses = []
        c16_mses = []
        max_rel = 0.0
        for j in range(n_inputs):
            seed = 2026121290 + idx_s * 1000 + 10 * j
            x, y = _make_fast_profile("asymmetric", n, n, 0.10, seed, device)
            st = m.calibrate(y, 0.10, seed, 8, diagnose=False)
            fits = {a: m.choose(st, a) for a in ("P16", "C16", "P12", "Auto")}
            fits["C16via6"] = m.Choice(fits["C16"].coef, None, m.TRANSFORM @ fits["C16"].coef, 6, "C16via6")
            order = np.random.default_rng(seed + 4)
            # Time apply
            ap_ms = {a: [] for a in ("P16", "C16", "C16via6", "P12")}
            for k in range(-warm, reps):
                for a in list(map(str, order.permutation(list(ap_ms.keys())))):
                    m.sync(device)
                    ts = time.perf_counter_ns()
                    out = m.apply_choice(y, st, fits[a])
                    m.sync(device)
                    dt_ms = (time.perf_counter_ns() - ts) * 1e-6
                    if k >= 0:
                        ap_ms[a].append(dt_ms)
                    del out
            for a in ap_ms:
                per_in_apply[a].append(stat.median(ap_ms[a]))
            # Time total
            tot_ms = {a: [] for a in ("P16", "C16", "P12", "Auto")}
            for k in range(-warm, reps):
                for a in list(map(str, order.permutation(list(tot_ms.keys())))):
                    m.sync(device)
                    ts = time.perf_counter_ns()
                    out = m.end_to_end(y, 0.10, seed, 8, a)
                    m.sync(device)
                    dt_ms = (time.perf_counter_ns() - ts) * 1e-6
                    if k >= 0:
                        tot_ms[a].append(dt_ms)
                    del out
            for a in tot_ms:
                per_in_total[a].append(stat.median(tot_ms[a]))
            # Accuracy & parity
            y_p16 = m.apply_choice(y, st, fits["P16"])
            y_c16 = m.apply_choice(y, st, fits["C16"])
            y_c16v6 = m.apply_choice(y, st, fits["C16via6"])
            max_rel = max(max_rel, m.rel(y_c16, y_c16v6))
            ep = m.sq(y_p16 - x)
            ec = m.sq(y_c16 - x)
            p16_mses.append(ep)
            c16_mses.append(ec)
            deltas.append(ec - ep)
            target, r_chol = st.system.solve(16)
            gaps.append(float(np.linalg.norm(r_chol @ (fits["C16"].coef - target)) ** 2))
            del x, y, st, fits, y_p16, y_c16, y_c16v6
            torch.cuda.empty_cache()

        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        ap_s = {a: float(np.median(per_in_apply[a])) for a in per_in_apply}
        to_s = {a: float(np.median(per_in_total[a])) for a in per_in_total}
        rec = dict(
            n=n, inputs=n_inputs, reps=reps,
            apply_ms=ap_s, total_ms=to_s,
            apply_speedup_C16_vs_P16=float(np.median(np.array(per_in_apply["P16"]) / np.array(per_in_apply["C16"]))),
            apply_speedup_C16via6_over_C16=float(np.median(np.array(per_in_apply["C16via6"]) / np.array(per_in_apply["C16"]))),
            total_speedup_C16_vs_P16=float(np.median(np.array(per_in_total["P16"]) / np.array(per_in_total["C16"]))),
            total_speedup_Auto_vs_P16=float(np.median(np.array(per_in_total["P16"]) / np.array(per_in_total["Auto"]))),
            mean_P16=float(stat.mean(p16_mses)), mean_C16=float(stat.mean(c16_mses)),
            gap_C16_vs_P16_pct=100.0 * (stat.mean(c16_mses) - stat.mean(p16_mses)) / stat.mean(p16_mses),
            mean_score_gap=float(stat.mean(gaps)),
            max_circuit_rel=max_rel,
            peak_gb=peak_gb,
            wall_s=time.perf_counter() - t0,
        )
        scale_results.append(rec)
        print(f"  [n={n:5d}] apply: P16={ap_s['P16']:7.2f}ms C16={ap_s['C16']:7.2f}ms ({rec['apply_speedup_C16_vs_P16']:.3f}x, via6={rec['apply_speedup_C16via6_over_C16']:.3f}x) | "
              f"total: P16={to_s['P16']:7.2f}ms C16={to_s['C16']:7.2f}ms ({rec['total_speedup_C16_vs_P16']:.3f}x) | "
              f"gap={rec['gap_C16_vs_P16_pct']:+.4f}% rel={max_rel:.2e} VRAM={peak_gb:.2f}GB ({rec['wall_s']:.1f}s)", flush=True)
    return dict(rect_3072x6144=rect_results, square_scaling_fp64=scale_results)


@torch.no_grad()
def run_part_b_spikes(device):
    print("\n=== PART B: Table 7 spiked_powerlaw Attribution (3072^2, v=0.10, Q=8, 16 draws) ===", flush=True)
    t0 = time.perf_counter()
    rows_b = []
    for j in range(16):
        seed = 2026121350 + 10 * j
        x, y = _make_spiked_powerlaw(3072, 3072, 0.10, seed, device)
        st = m.calibrate(y, 0.10, seed, 8, diagnose=True)
        fits = {a: m.choose(st, a) for a in ("P16", "C16", "P12", "Auto")}
        target, r_chol = st.system.solve(16)
        ref = m.apply_choice(y, st, fits["P16"])
        err0 = ref - x
        base = m.sq(err0)
        entry = dict(draw=j, seed=seed, B=st.info["B"], retries=st.info["retries"])
        for a in ("P16", "C16", "P12", "Auto"):
            f = fits[a]
            z = ref if a == "P16" else m.apply_choice(y, st, f)
            d = z - ref
            disp = m.sq(d)
            cross = 2.0 * float(torch.vdot(err0.reshape(-1), d.reshape(-1)).real) / len(x)
            sgap = float(np.linalg.norm(r_chol @ (f.coef - target)) ** 2)
            ctrl = z if a == "P16" else m.ps6(y, st.gram, st.system.scale, m.TRANSFORM @ f.coef)
            entry[a] = dict(
                family=f.family, mse=m.sq(z - x), delta_vs_P16=m.sq(z - x) - base,
                score_gap=sgap, displacement=disp, cross=cross, metric_shift=disp - sgap,
                circuit_rel=m.rel(z, ctrl),
            )
            del z, d, ctrl
        # Exact-trace P16 & Genie & BBP
        ex = m.exact_diagnostic(y, x, st, dict(v=0.10, beta=1, Q=8))
        bb = _bbp_evd_gpu(y, x, 0.10)
        entry["exact_P16"] = ex["mse"]
        entry["covered"] = ex["covered"]
        entry["genie"] = bb["genie"]
        entry["bbp"] = bb["bbp"]
        rows_b.append(entry)
        del x, y, st, fits, ref, err0

    def _m(fn): return float(stat.mean(fn(r) for r in rows_b))
    m_genie = _m(lambda r: r["genie"])
    m_bbp = _m(lambda r: r["bbp"])
    m_p16 = _m(lambda r: r["P16"]["mse"])
    m_c16 = _m(lambda r: r["C16"]["mse"])
    m_p12 = _m(lambda r: r["P12"]["mse"])
    m_auto = _m(lambda r: r["Auto"]["mse"])
    m_ex16 = _m(lambda r: r["exact_P16"])
    summ = dict(
        draws=16,
        means=dict(genie=m_genie, bbp=m_bbp, exact_P16=m_ex16, P16=m_p16, C16=m_c16, P12=m_p12, Auto=m_auto),
        gap_P16_vs_BBP_pct=100.0 * (m_p16 - m_bbp) / m_bbp,
        gap_C16_vs_BBP_pct=100.0 * (m_c16 - m_bbp) / m_bbp,
        gap_Auto_vs_BBP_pct=100.0 * (m_auto - m_bbp) / m_bbp,
        gap_C16_vs_P16_pct=100.0 * (m_c16 - m_p16) / m_p16,
        paired_C16_minus_P16=_paired_ci([r["C16"]["mse"] - r["P16"]["mse"] for r in rows_b]),
        paired_P16_minus_BBP=_paired_ci([r["P16"]["mse"] - r["bbp"] for r in rows_b]),
        mean_C16_score_gap=_m(lambda r: r["C16"]["score_gap"]),
        mean_C16_displacement=_m(lambda r: r["C16"]["displacement"]),
        mean_C16_cross=_m(lambda r: r["C16"]["cross"]),
        max_circuit_rel=float(max(r["C16"]["circuit_rel"] for r in rows_b)),
        auto_families={fam: sum(r["Auto"]["family"] == fam for r in rows_b) for fam in sorted({r["Auto"]["family"] for r in rows_b})},
        wall_s=time.perf_counter() - t0,
    )
    print(f"  Spikes means: Genie={m_genie:.6f}, BBP={m_bbp:.6f}, exactP16={m_ex16:.6f}, P16={m_p16:.6f}, C16={m_c16:.6f}, Auto={m_auto:.6f}", flush=True)
    print(f"  Attribution: P16 vs BBP = {summ['gap_P16_vs_BBP_pct']:+.3f}% | C16 vs BBP = {summ['gap_C16_vs_BBP_pct']:+.3f}% | "
          f"C16 vs P16 = {summ['gap_C16_vs_P16_pct']:+.4f}% (score_gap={summ['mean_C16_score_gap']:.3e}) ({summ['wall_s']:.1f}s)", flush=True)
    return dict(summary=summ, rows=rows_b)


@torch.no_grad()
def run_part_c_tf32_stability(device):
    print("\n=== PART C: High-SNR FP64/FP32/TF32 Stability (near_low_rank, v=0.02, P16 vs C16) ===", flush=True)
    t0 = time.perf_counter()
    out_c = []
    for n, draws in [(3072, 4), (8192, 2)]:
        recs = []
        for j in range(draws):
            seed = 2026121400 + n + 10 * j
            x64, y64 = _make_fast_profile("near_low_rank", n, n, 0.02, seed, device, dtype=torch.float64)
            # Calibrate and solve in each mode cleanly, just like V3-precision-audit
            res_j = {}
            for mode in ("FP64", "FP32", "TF32"):
                tf32 = (mode == "TF32")
                torch.backends.cuda.matmul.allow_tf32 = tf32
                torch.backends.cudnn.allow_tf32 = tf32
                y_in = y64 if mode == "FP64" else y64.to(torch.float32)
                g_in = cs.form_gram(y_in, tf32=tf32)
                edge, _, _ = cs.estimate_edge_lanczos(g_in, seed + 2, width=2, steps=8, margin=1.025)
                prb = cs.probes(n, 8, g_in.dtype, device, seed + 3)
                tau, u, w, B, retries = cs.probe_recurrence_gram(g_in, prb, edge, 16, sentinel=1.02, max_restarts=3)
                mom = cs.moments_from_gram_recurrence(tau, u, w, n, 8)
                sys_m = cs.build_system(mom, B, 0.02, (n, n), 1, use_ustat=True, use_ridge=True, kappa_v=0.35, finite_n_ridge=True)
                c16_free = sys_m.solve(16)[0]
                fit_c16 = cs.realize(sys_m, "C16")
                # Evaluate P16 (Clenshaw) & C16 (4-prod circuit) & C16via6 (Clenshaw on C16 coeffs) in mode precision
                if mode == "FP64":
                    out_p16 = m.ps6(y_in, g_in, B, m.TRANSFORM @ c16_free)
                    out_c16 = cs.apply(y_in, fit_c16, gram=g_in, tf32=False)
                    out_c16v6 = m.ps6(y_in, g_in, B, m.TRANSFORM @ fit_c16.coef)
                else:
                    out_p16 = _ps6_generic_dtype(y_in, g_in, B, m.TRANSFORM @ c16_free)
                    out_c16 = cs.apply(y_in, fit_c16, gram=g_in, tf32=tf32)
                    out_c16v6 = _ps6_generic_dtype(y_in, g_in, B, m.TRANSFORM @ fit_c16.coef)
                res_j[mode] = dict(
                    mse_P16=m.sq(out_p16.to(torch.float64) - x64),
                    mse_C16=m.sq(out_c16.to(torch.float64) - x64),
                    mse_C16via6=m.sq(out_c16v6.to(torch.float64) - x64),
                    retries=retries,
                )
                del y_in, g_in, prb, out_p16, out_c16, out_c16v6
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            del x64, y64
            for mode in ("FP32", "TF32"):
                for arm in ("P16", "C16", "C16via6"):
                    e0 = res_j["FP64"][f"mse_{arm}"]
                    ep = res_j[mode][f"mse_{arm}"]
                    res_j[mode][f"rel_diff_{arm}_pct"] = 100.0 * abs(ep - e0) / e0
            recs.append(res_j)
        summ_n = dict(n=n, draws=draws)
        for mode in ("FP32", "TF32"):
            for arm in ("P16", "C16", "C16via6"):
                vals = [r[mode][f"rel_diff_{arm}_pct"] for r in recs]
                summ_n[f"{mode}_max_rel_{arm}_pct"] = float(max(vals))
                summ_n[f"{mode}_mean_rel_{arm}_pct"] = float(stat.mean(vals))
        out_c.append(dict(summary=summ_n, rows=recs))
        print(f"  [n={n}] FP32 max rel: P16={summ_n['FP32_max_rel_P16_pct']:.4f}%, C16={summ_n['FP32_max_rel_C16_pct']:.4f}%, C16via6={summ_n['FP32_max_rel_C16via6_pct']:.4f}% | "
              f"TF32 max rel: P16={summ_n['TF32_max_rel_P16_pct']:.3f}%, C16={summ_n['TF32_max_rel_C16_pct']:.3f}%, C16via6={summ_n['TF32_max_rel_C16via6_pct']:.3f}%", flush=True)
    return dict(results=out_c, wall_s=time.perf_counter() - t0)


def main():
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    c99_backend = cs.warmup_vp_c99()
    props = torch.cuda.get_device_properties(device)
    print(f"R3 Stage-2 Supplement on {props.name} ({props.total_memory/1024**3:.1f} GB), C99={c99_backend}", flush=True)
    t_all = time.perf_counter()
    with threadpool_limits(limits=4):
        part_a = run_part_a_rect_and_scaling(device)
        part_b = run_part_b_spikes(device)
        part_c = run_part_c_tf32_stability(device)
    payload = dict(
        version="R3-Stage2-Supplement-1",
        utc=datetime.now(timezone.utc).isoformat(),
        gpu=props.name,
        vram_gb=props.total_memory / (1024 ** 3),
        c99_backend=c99_backend,
        total_wall_s=time.perf_counter() - t_all,
        part_a=part_a,
        part_b=part_b,
        part_c=part_c,
    )
    out_path = Path("/content/r3_stage2_supplement_a100.json")
    out_path.write_bytes(dump(payload))
    print(f"\nSaved {out_path} ({out_path.stat().st_size} bytes, SHA256={digest(out_path.read_bytes())[:16]})", flush=True)
    # Print compact summary envelope for lossless snapshot readback
    compact = dict(
        gpu=payload["gpu"],
        c99=c99_backend,
        total_wall_s=round(payload["total_wall_s"], 1),
        part_a_rect=part_a["rect_3072x6144"],
        part_a_scale=part_a["square_scaling_fp64"],
        part_b_spikes=part_b["summary"],
        part_c_tf32=[x["summary"] for x in part_c["results"]],
    )
    print("=== COLAB_JSON_BEGIN ===")
    print(json.dumps(compact, ensure_ascii=False))
    print("=== COLAB_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
