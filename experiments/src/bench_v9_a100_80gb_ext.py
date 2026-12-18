"""A100-SXM4-80GB Ultra-Scale Companion Benchmark (N_r >= 6144 up to 20480^2).

Runs cleanly alongside bench_v9_a100_3k.py using the EXACT SAME cheb_stein_v8.py
solver in the same A100-80GB session (verified by identical source_sha256):
  E1-fp64-20k   : 20480x20480 FP64 single-frame timing (Cheb-SURE vs BBP-EVD).
  E2-complex-8k : 8192x8192 and 8192x16384 complex128 correlated MIMO GPU timing.
  E3-stream-16k : 16384x16384 FP64 real end-to-end K=16 Branch-A ramp streaming timing.
  E4-real-6k-acc: 6144x6144 real accuracy (8 paired draws) across 3 contrasting priors
                  vs Exact RIE, Genie, BBP-EVD (default & 10-scale oracle),
                  LW-Epan (default & 10-scale oracle), and SLQ-LW.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter
import zipfile

import numpy as np
from threadpoolctl import threadpool_limits
import torch

import bench_v9_a100_3k as b9
import cheb_stein_v8 as cs8


def run_ext(args) -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
    if not ("A100" in gpu_name or "H100" in gpu_name):
        raise RuntimeError(f"HARD HARDWARE GATE FAILED: requires A100/H100, got '{gpu_name}'")
    print(f"80GB EXT HARDWARE GATE PASSED: {gpu_name} ({vram_gb:.1f} GB)", flush=True)

    torch.set_num_threads(b9.THREADS)
    torch.backends.cuda.matmul.allow_tf32 = False
    vp_backend = cs8.warmup_vp_c99()
    print(f"80GB EXT VP backend: {vp_backend}", flush=True)

    src_dir = Path(__file__).resolve().parent
    source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(src_dir.glob("*.py"))}
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "version": "v9_a100_80gb_ext",
        "status": "RUNNING",
        "profile": "smoke" if args.smoke else "full",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": b9.hardware_meta(dev),
        "vp_backend": vp_backend,
        "source_sha256": source_hashes,
        "cases": {},
        "errors": {},
        "case_seconds": {},
    }
    t_start = perf_counter()

    def run_case(suite: str, label: str, fn):
        key = f"{suite}/{label}"
        torch.cuda.empty_cache()
        gc.collect()
        t0 = perf_counter()
        print(f"EXT START {key}", flush=True)
        res = fn()
        json.dumps(res, allow_nan=False)
        data["cases"].setdefault(suite, {})[label] = res
        dt = perf_counter() - t0
        data["case_seconds"][key] = dt
        print(f"EXT OK {key} ({dt:.2f}s | total {perf_counter() - t_start:.1f}s)", flush=True)

    with torch.inference_mode(), threadpool_limits(limits=b9.THREADS):
        # E1: 20480x20480 FP64 single-frame timing (requires >= 65 GB VRAM)
        if vram_gb >= 65.0 or args.smoke:
            def work_fp64_20k():
                dim = 192 if args.smoke else 20480
                seed = b9.row_seed(6, 1, 0)
                x, y = b9.make_pair("asymmetric", dim, dim, b9.V_DEFAULT, dev, seed, dtype=torch.float64, fast=True)
                del x
                torch.cuda.empty_cache()
                reps = 1 if args.smoke else 2
                warm = 1
                bbp_t = b9.timed(lambda: b9.bbp_matrix(y, b9.V_DEFAULT), dev, reps=reps, warmups=warm)
                v8_t = b9.breakdown_v8_timing(y, b9.V_DEFAULT, seed + 2, q=b9.Q_DEFAULT, tf32=False, reps=reps, warmups=warm)
                del y
                return {
                    "shape": [dim, dim], "precision": "FP64", "vram_gb": vram_gb,
                    b9.M_BBP: bbp_t, "v8": v8_t,
                    "speedup_auto_vs_bbp": bbp_t["median_ms"] / v8_t["total_auto"]["median_ms"],
                    "speedup_c16_vs_bbp": bbp_t["median_ms"] / v8_t["total_forced_c16"]["median_ms"],
                }
            run_case("E1-fp64-20k", "20480x20480", work_fp64_20k)

        # E2: Complex128 correlated MIMO GPU timing at 8192x8192 and 8192x16384
        for idx, (nr_b, nc_b) in enumerate(((8192, 8192), (8192, 16384))):
            def work_cplx_8k(_nr=nr_b, _nc=nc_b, _i=idx):
                dims = (128, 128 if _nr == _nc else 256) if args.smoke else (_nr, _nc)
                seed = b9.row_seed(6, 10 + _i, 0)
                x, y = b9.make_pair("kronecker", dims[0], dims[1], 0.15, dev, seed, kind="gaussian", dtype=torch.complex128)
                del x
                torch.cuda.empty_cache()
                reps = 1 if args.smoke else 3
                warm = 1
                bbp_t = b9.timed(lambda: b9.bbp_matrix(y, 0.15), dev, reps=reps, warmups=warm)
                v8_t = b9.breakdown_v8_timing(y, 0.15, seed + 2, q=b9.Q_DEFAULT, tf32=False, reps=reps, warmups=warm)
                del y
                return {
                    "shape": list(dims), "beta": 2, "v": 0.15, "vram_gb": vram_gb,
                    b9.M_BBP: bbp_t, "v8": v8_t,
                    "speedup_auto_vs_bbp": bbp_t["median_ms"] / v8_t["total_auto"]["median_ms"],
                    "speedup_c16_vs_bbp": bbp_t["median_ms"] / v8_t["total_forced_c16"]["median_ms"],
                }
            run_case("E2-complex-8k", f"{nr_b}x{nc_b}", work_cplx_8k)

        # E3: 16384x16384 FP64 real end-to-end K=16 Branch-A ramp streaming timing
        def work_stream_16k():
            dim = 192 if args.smoke else 16384
            k_loop = 4 if args.smoke else 16
            seed = b9.row_seed(6, 20, 0)
            _, y = b9.make_pair("asymmetric", dim, dim, b9.V_DEFAULT, dev, seed, fast=True)
            gram = cs8.form_gram(y)
            fit1, _, u1, _ = cs8.calibrate_from_gram(gram, (dim, dim), b9.V_DEFAULT, seed + 2, q=b9.Q_DEFAULT)
            reps = 1 if args.smoke else 2
            t_gram = b9.timed(lambda: cs8.form_gram(y), dev, reps=reps, warmups=1)
            t_apply = b9.timed(lambda: cs8.apply(y, fit1, gram=gram), dev, reps=reps, warmups=1)
            t_mon3 = b9.timed(lambda: cs8.streaming_monitor_3vec(gram, u1, seed + 5, steps=4), dev, reps=reps, warmups=1)
            t_recal = b9.timed(lambda: cs8.calibrate_from_gram(gram, (dim, dim), b9.V_DEFAULT, seed + 6, q=b9.Q_DEFAULT, warm_vec=u1)[0],
                               dev, reps=reps, warmups=1)
            t_bbp = b9.timed(lambda: b9.bbp_matrix(y, b9.V_DEFAULT), dev, reps=reps, warmups=1)
            del gram
            torch.cuda.empty_cache()

            ramp_t = np.linspace(1.0, 1.10, k_loop)

            def run_k_branch_a():
                g0 = cs8.form_gram(y)
                f_cur, full_cur, u_cur, _ = cs8.calibrate_from_gram(g0, (dim, dim), b9.V_DEFAULT, seed + 2, q=b9.Q_DEFAULT)
                tau_cur = full_cur.tau_mean
                _ = cs8.apply(y, f_cur, gram=g0)
                del g0

                def _recal(gm, uh):
                    fn, fln, un, _ = cs8.calibrate_from_gram(gm, (dim, dim), b9.V_DEFAULT, seed + 500, q=b9.Q_DEFAULT, warm_vec=uh)
                    return fn, fln, un

                for fk in range(1, k_loop):
                    yk = y * float(ramp_t[fk])
                    gk = cs8.form_gram(yk)
                    _, _, u_cur, f_cur, tau_cur = cs8.streaming_step(
                        yk, gk, f_cur, tau_cur, b9.V_DEFAULT, u_cur, seed + 200 + fk,
                        mode="branch_a", recal_fn=_recal)
                    del yk, gk
                return f_cur

            def run_k_bbp():
                out = None
                for fk in range(k_loop):
                    yk = y * float(ramp_t[fk])
                    out = b9.bbp_matrix(yk, b9.V_DEFAULT)
                    del yk
                return out

            t_e2e_a = b9.timed(run_k_branch_a, dev, reps=1 if args.smoke else 2, warmups=1)
            t_e2e_bbp = b9.timed(run_k_bbp, dev, reps=1 if args.smoke else 2, warmups=1)
            e2e_a_pf = t_e2e_a["median_ms"] / k_loop
            e2e_bbp_pf = t_e2e_bbp["median_ms"] / k_loop
            per_frame_reuse = t_gram["median_ms"] + t_mon3["median_ms"] + t_apply["median_ms"]
            per_frame_warm = t_gram["median_ms"] + t_recal["median_ms"] + t_apply["median_ms"]
            amort = {}
            for kk in (1, 4, 16):
                a_ms = (per_frame_warm + (kk - 1) * per_frame_reuse) / kk
                amort[str(kk)] = {
                    "branch_a_reuse_ms": a_ms,
                    "per_frame_warm_recal_ms": per_frame_warm,
                    "bbp_ms": t_bbp["median_ms"],
                    "branch_a_vs_bbp_speedup": t_bbp["median_ms"] / a_ms,
                }
            del y
            return {
                "shape": [dim, dim], "deployed_fit1": fit1.family, "k_measured": k_loop,
                "e2e_workload": "K=16 Branch A 10% ramp (matched seed+2, recal wired, warmup=1, median reps)",
                "gram_ms": t_gram["median_ms"], "monitor3_ms": t_mon3["median_ms"],
                "warm_recal_marginal_ms": t_recal["median_ms"], "apply_ms": t_apply["median_ms"],
                "bbp_ms": t_bbp["median_ms"],
                "e2e_branch_a_per_frame_ms": e2e_a_pf,
                "e2e_bbp_per_frame_ms": e2e_bbp_pf,
                "e2e_branch_a_vs_bbp_speedup": e2e_bbp_pf / e2e_a_pf,
                "amortized": amort,
            }
        run_case("E3-stream-16k", "16384x16384", work_stream_16k)

        # E4: 6144x6144 large-scale real accuracy verification across 3 contrasting priors
        for p_idx, prior in enumerate(("near_low_rank", "asymmetric", "equal_two_band")):
            def work_6k_acc(_prior=prior, _pi=p_idx):
                dim = 192 if args.smoke else 6144
                n_draws = 2 if args.smoke else 8
                law = b9.law_for(_prior, b9.V_DEFAULT, 1.0)
                rows = []
                for d in range(n_draws):
                    seed = b9.row_seed(6, 30 + _pi, d)
                    x, y = b9.make_pair(_prior, dim, dim, b9.V_DEFAULT, dev, seed, fast=True)
                    gram = cs8.form_gram(y)
                    spec = b9.compute_spectrum(y, x, gram=gram)
                    bbp_g = b9.bbp_mse_grid(spec, y, b9.V_DEFAULT, b9.ETA_GRID)
                    lw_g = b9.lw_mse_grid(spec, y, b9.V_DEFAULT, b9.H_GRID)
                    fit, full, _, _ = cs8.calibrate_from_gram(gram, (dim, dim), b9.V_DEFAULT, seed + 2, q=b9.Q_DEFAULT)
                    mse_cheb = spec.polynomial(fit.coef, fit.scale)
                    fit_slq = b9.slq_lw_fit(y, b9.V_DEFAULT, seed + 19)
                    mse_slq = spec.polynomial(fit_slq.coef, fit_slq.scale)
                    sure_c = float(full.score(fit.coef, regularized=False))
                    rows.append({
                        "draw": d, "seed": seed,
                        "rel_sure_err": (sure_c - mse_cheb) / max(abs(mse_cheb), 1e-15),
                        "bbp_grid": bbp_g,
                        "lw_grid": lw_g,
                        "mse": {
                            "Exact RIE": spec.error(law.oracle(spec.s)),
                            "Genie": spec.genie,
                            b9.M_SLQ: mse_slq,
                            b9.M_CHEB: mse_cheb,
                        },
                        "fit": {b9.M_CHEB: b9.fit_record(fit)},
                    })
                    del x, y, gram
                eta = b9.oracle_bandwidth(rows, "bbp_grid", b9.M_BBP, b9.M_BBPO, b9.ETA_GRID)
                h_opt = b9.oracle_bandwidth(rows, "lw_grid", b9.M_LW, b9.M_LWO, b9.H_GRID)
                g = b9.group(rows, "Exact RIE", significance=(b9.M_BBP, b9.M_BBPO, b9.M_LW, b9.M_LWO, b9.M_SLQ))
                g["abs_rel_sure_err"] = b9.stats([abs(r["rel_sure_err"]) for r in rows])
                return {
                    "prior": _prior, "shape": [dim, dim], "v": b9.V_DEFAULT, "n_draws": n_draws,
                    "eta": eta, "h_opt": h_opt, **g,
                }
            run_case("E4-real-6k-acc", f"{prior}-6144x6144-v0.1", work_6k_acc)

    data["status"] = "COMPLETED"
    data["wall_clock_seconds"] = perf_counter() - t_start
    data["finished_utc"] = datetime.now(timezone.utc).isoformat()
    full_p = out_dir / ("ext_smoke.json" if args.smoke else "colab_v9_a100_80gb_ext.json")
    sum_p = out_dir / ("ext_smoke_summary.json" if args.smoke else "colab_v9_a100_80gb_ext_summary.json")
    b9.write_json(full_p, data)
    b9.write_json(sum_p, b9.strip_draws(data))

    # If full core results are already in out_dir, repackage unified single-session ZIP containing BOTH!
    core_full = out_dir / "colab_v9_a100_3k_verified.json"
    core_sum = out_dir / "colab_v9_a100_3k_summary.json"
    core_log = out_dir / "v9_progress.jsonl"
    zip_p = out_dir / "colab_v9_a100_3k_verified.zip"
    if not args.smoke and core_full.is_file() and core_sum.is_file():
        with zipfile.ZipFile(zip_p, "w", zipfile.ZIP_DEFLATED) as zf:
            for fp in (core_full, core_sum, core_log, full_p, sum_p):
                if fp.is_file():
                    zf.write(fp, fp.name)
    meta = {
        "status": data["status"], "gpu": data["hardware"].get("gpu"),
        "cheb_stein_v8_sha256": source_hashes.get("cheb_stein_v8.py"),
        "ext_full_sha256": hashlib.sha256(full_p.read_bytes()).hexdigest(),
        "ext_summary_sha256": hashlib.sha256(sum_p.read_bytes()).hexdigest(),
        "unified_zip_bytes": zip_p.stat().st_size if zip_p.is_file() else 0,
        "unified_zip_sha256": hashlib.sha256(zip_p.read_bytes()).hexdigest() if zip_p.is_file() else None,
        "wall_clock_seconds": data["wall_clock_seconds"],
    }
    print("=== EXT_JSON_BEGIN ===", flush=True)
    print(json.dumps(meta, allow_nan=False), flush=True)
    print("=== EXT_JSON_END ===", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("/content/v92_results"))
    return run_ext(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
