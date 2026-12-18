"""Unified CPU (BLAS-3 + CBLAS DGEMMT) and GPU (CUDA FP64) kernels for Polynomial RIE."""
from __future__ import annotations

import ctypes
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import perf_counter
import numpy as np
from numpy.polynomial import chebyshev as ch
from scipy import linalg
from scipy.linalg import blas

try:
    from threadpoolctl import threadpool_info
except ImportError:
    threadpool_info = lambda: []

try:
    import torch
except ImportError:
    torch = None


# ---------------------------------------------------------------------------
# 1. Fast Upper-to-Lower Symmetry Mirror & Diagonal Shift (C/OpenMP or Blocked)
# ---------------------------------------------------------------------------
_FAST_SYM_LIB = None
_ACTIVE_THREADS = 1


def set_active_threads(n_threads: int) -> None:
    global _ACTIVE_THREADS
    _ACTIVE_THREADS = max(1, int(n_threads))


def _build_fast_sym_lib():
    global _FAST_SYM_LIB
    if _FAST_SYM_LIB is not None:
        return _FAST_SYM_LIB
    gcc = shutil.which("gcc")
    if gcc is None:
        _FAST_SYM_LIB = False
        return False
    c_src = r"""
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#endif
void mirror_upper_f(double *a, int64_t n, int32_t n_threads) {
    (void)n_threads;
    const int64_t B = 64;
    for (int64_t ii = 0; ii < n; ii += B) {
        int64_t i_end = (ii + B < n) ? (ii + B) : n;
        for (int64_t i = ii; i < i_end; ++i) {
            for (int64_t j = i + 1; j < i_end; ++j) {
                a[j + i * n] = a[i + j * n];
            }
        }
        for (int64_t jj = ii + B; jj < n; jj += B) {
            int64_t j_end = (jj + B < n) ? (jj + B) : n;
            for (int64_t j = jj; j < j_end; ++j) {
                for (int64_t i = ii; i < i_end; ++i) {
                    a[j + i * n] = a[i + j * n];
                }
            }
        }
    }
}
void add_diag_f(double *a, int64_t n, double c) {
    for (int64_t i = 0; i < n; ++i) {
        a[i + i * n] += c;
    }
}
void lincomb3_f(double *out, int64_t len, double c0,
                double c1, const double *x1,
                double c2, const double *x2,
                double c3, const double *x3,
                int64_t n_diag) {
    for (int64_t i = 0; i < len; ++i) {
        out[i] = c1 * x1[i] + c2 * x2[i] + c3 * x3[i];
    }
    if (c0 != 0.0 && n_diag > 0) {
        for (int64_t d = 0; d < n_diag; ++d) {
            out[d + d * n_diag] += c0;
        }
    }
}
void lincomb5_f(double *out, int64_t len, double c0,
                double c1, const double *x1,
                double c2, const double *x2,
                double c3, const double *x3,
                double c4, const double *x4,
                double c5, const double *x5,
                int64_t n_diag) {
    for (int64_t i = 0; i < len; ++i) {
        out[i] = c1 * x1[i] + c2 * x2[i] + c3 * x3[i] + c4 * x4[i] + c5 * x5[i];
    }
    if (c0 != 0.0 && n_diag > 0) {
        for (int64_t d = 0; d < n_diag; ++d) {
            out[d + d * n_diag] += c0;
        }
    }
}
"""
    try:
        tmpdir = Path(tempfile.gettempdir()) / "tsp_poly_rie_c"
        tmpdir.mkdir(parents=True, exist_ok=True)
        c_file = tmpdir / "fast_sym_v5.c"
        so_file = tmpdir / "fast_sym_v5.so"
        if not so_file.exists():
            c_file.write_text(c_src, encoding="utf-8")
            subprocess.run(
                [gcc, "-O3", "-fPIC", "-shared", str(c_file), "-o", str(so_file)],
                check=True,
                capture_output=True,
            )
        lib = ctypes.CDLL(str(so_file))
        p_f64 = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags=("F_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
        p_ro = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags=("F_CONTIGUOUS", "ALIGNED"))
        lib.mirror_upper_f.argtypes = [p_f64, ctypes.c_int64, ctypes.c_int32]
        lib.mirror_upper_f.restype = None
        lib.add_diag_f.argtypes = [p_f64, ctypes.c_int64, ctypes.c_double]
        lib.add_diag_f.restype = None
        lib.lincomb3_f.argtypes = [
            p_f64, ctypes.c_int64, ctypes.c_double,
            ctypes.c_double, p_ro, ctypes.c_double, p_ro, ctypes.c_double, p_ro,
            ctypes.c_int64,
        ]
        lib.lincomb3_f.restype = None
        lib.lincomb5_f.argtypes = [
            p_f64, ctypes.c_int64, ctypes.c_double,
            ctypes.c_double, p_ro, ctypes.c_double, p_ro, ctypes.c_double, p_ro,
            ctypes.c_double, p_ro, ctypes.c_double, p_ro,
            ctypes.c_int64,
        ]
        lib.lincomb5_f.restype = None
        _FAST_SYM_LIB = lib
        return lib
    except Exception:
        _FAST_SYM_LIB = False
        return False


def fast_mirror(a: np.ndarray) -> np.ndarray:
    """Mirror upper triangle (a[i, j], i <= j) into lower triangle in-place (Fortran order)."""
    n = a.shape[0]
    lib = _build_fast_sym_lib()
    if lib:
        lib.mirror_upper_f(a, n, _ACTIVE_THREADS)
        return a
    step = 128
    for i in range(0, n, step):
        i_end = min(i + step, n)
        blk = a[i:i_end, i:i_end]
        for k in range(1, i_end - i):
            blk[k, :k] = blk[:k, k]
        for j in range(i_end, n, step):
            j_end = min(j + step, n)
            a[j:j_end, i:i_end] = a[i:i_end, j:j_end].T
    return a


def fast_diag_add(a: np.ndarray, c: float) -> np.ndarray:
    if c == 0.0:
        return a
    lib = _build_fast_sym_lib()
    if lib:
        lib.add_diag_f(a, a.shape[0], float(c))
        return a
    a.flat[:: a.shape[0] + 1] += c
    return a


def _lincomb3(c0: float, c1: float, x1: np.ndarray, c2: float, x2: np.ndarray, c3: float, x3: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """Single-pass Fortran-contiguous linear combination c0*I + c1*x1 + c2*x2 + c3*x3."""
    n = x1.shape[0]
    if out is None:
        out = np.empty((n, n), dtype=np.float64, order="F")
    lib = _build_fast_sym_lib()
    if lib:
        lib.lincomb3_f(out, n * n, float(c0), float(c1), x1, float(c2), x2, float(c3), x3, n)
        return out
    res = c1 * x1 + c2 * x2 + c3 * x3
    out[:] = res
    return fast_diag_add(out, c0)


def _lincomb5(
    c0: float,
    c1: float, x1: np.ndarray,
    c2: float, x2: np.ndarray,
    c3: float, x3: np.ndarray,
    c4: float, x4: np.ndarray,
    c5: float, x5: np.ndarray,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Single-pass Fortran-contiguous linear combination c0*I + sum_{k=1}^5 c_k*x_k."""
    n = x1.shape[0]
    if out is None:
        out = np.empty((n, n), dtype=np.float64, order="F")
    lib = _build_fast_sym_lib()
    if lib:
        lib.lincomb5_f(out, n * n, float(c0), float(c1), x1, float(c2), x2, float(c3), x3, float(c4), x4, float(c5), x5, n)
        return out
    res = c1 * x1 + c2 * x2 + c3 * x3 + c4 * x4 + c5 * x5
    out[:] = res
    return fast_diag_add(out, c0)


# ---------------------------------------------------------------------------
# 2. Native CBLAS DGEMMT Auto-Detector (Supports Both LP64 and ILP64 '64_')
# ---------------------------------------------------------------------------
_GEMMT_CACHE = None


def detect_cblas_dgemmt():
    """Return (callable_or_None, description_string) for upper-triangle C = A @ B."""
    global _GEMMT_CACHE
    if _GEMMT_CACHE is not None:
        return _GEMMT_CACHE

    p_f64 = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags=("F_CONTIGUOUS", "ALIGNED"))
    candidates = []
    seen_paths = set()
    for entry in threadpool_info():
        if entry.get("user_api") != "blas":
            continue
        fp = entry.get("filepath", "")
        if not fp or fp in seen_paths:
            continue
        seen_paths.add(fp)
        candidates.append(fp)
    candidates.sort(key=lambda p: (0 if "scipy" in p.lower() and "numpy" not in p.lower() else 1))

    for fp in candidates:
        try:
            lib = ctypes.CDLL(fp)
        except Exception:
            continue
        is_ilp64_lib = ("64_" in Path(fp).name) or ("ilp64" in fp.lower())
        sym_specs = (
            [("scipy_cblas_dgemmt64_", True), ("cblas_dgemmt64_", True), ("scipy_cblas_dgemmt", True), ("cblas_dgemmt", True)]
            if is_ilp64_lib
            else [("scipy_cblas_dgemmt", False), ("cblas_dgemmt", False)]
        )
        for sym_name, use_i64 in sym_specs:
            if not hasattr(lib, sym_name):
                continue
            fn = getattr(lib, sym_name)
            c_enum = ctypes.c_int64 if use_i64 else ctypes.c_int
            c_idx = ctypes.c_int64 if use_i64 else ctypes.c_int
            c_dbl = ctypes.c_double
            fn.argtypes = [c_enum, c_enum, c_enum, c_enum, c_idx, c_idx, c_dbl, p_f64, c_idx, p_f64, c_idx, c_dbl, p_f64, c_idx]
            fn.restype = None
            try:
                rng = np.random.default_rng(77)
                g = rng.standard_normal((65, 65))
                a_t = np.asfortranarray(g @ g.T)
                b_t = np.asfortranarray(a_t @ a_t - 0.3 * a_t)
                c_t = np.zeros((65, 65), dtype=np.float64, order="F")
                # CblasColMajor=102, CblasUpper=121, CblasNoTrans=111
                fn(102, 121, 111, 111, 65, 65, 1.0, a_t, 65, b_t, 65, 0.0, c_t, 65)
                ref = np.triu(a_t @ b_t)
                err = np.linalg.norm(np.triu(c_t) - ref) / np.linalg.norm(ref)
                if np.isfinite(err) and err < 1e-13:
                    # Verify fn is a true BLAS-3 kernel (e.g. MKL) and not OpenBLAS's unblocked DGEMV loop:
                    nb = 512
                    gb = rng.standard_normal((nb, nb))
                    ab = np.asfortranarray(gb @ gb.T)
                    bb = np.asfortranarray(ab @ ab - 0.3 * ab)
                    cb = np.empty((nb, nb), dtype=np.float64, order="F")
                    fn(102, 121, 111, 111, nb, nb, 1.0, ab, nb, bb, nb, 0.0, cb, nb)
                    _recursive_upper_gemm(ab, bb, cb, 0, nb, leaf=128)
                    t_fn_list, t_rec_list = [], []
                    for _ in range(3):
                        t0 = perf_counter()
                        fn(102, 121, 111, 111, nb, nb, 1.0, ab, nb, bb, nb, 0.0, cb, nb)
                        t_fn_list.append(perf_counter() - t0)
                        t0 = perf_counter()
                        _recursive_upper_gemm(ab, bb, cb, 0, nb, leaf=128)
                        t_rec_list.append(perf_counter() - t0)
                    t_fn = float(np.median(t_fn_list))
                    t_rec = float(np.median(t_rec_list))
                    if t_fn <= 1.10 * t_rec:
                        desc = f"{sym_name} ({'ILP64' if use_i64 else 'LP64'}) in {Path(fp).name}"
                        _GEMMT_CACHE = (fn, desc)
                        return _GEMMT_CACHE
                    _GEMMT_CACHE = (
                        None,
                        f"Recursive block-upper DGEMM (BLAS-3; {sym_name} in {Path(fp).name} skipped as {t_fn / max(t_rec, 1e-9):.2f}x slower DGEMV loop)",
                    )
                    return _GEMMT_CACHE
            except Exception:
                continue

    _GEMMT_CACHE = (None, "Recursive block-upper DGEMM (BLAS-3, C-mirrored)")
    return _GEMMT_CACHE


def _recursive_upper_gemm(a: np.ndarray, b: np.ndarray, c: np.ndarray, i0: int, i1: int, leaf: int = 256):
    """Fill upper triangle of c[i0:i1, i0:i1] = a[i0:i1, :] @ b[:, i0:i1] using large BLAS-3 DGEMMs."""
    m = i1 - i0
    if m <= leaf:
        c[i0:i1, i0:i1] = blas.dgemm(1.0, a[:, i0:i1], b[:, i0:i1], trans_a=True)
        return
    mid = i0 + (m // 2)
    c[i0:mid, mid:i1] = blas.dgemm(1.0, a[:, i0:mid], b[:, mid:i1], trans_a=True)
    _recursive_upper_gemm(a, b, c, i0, mid, leaf)
    _recursive_upper_gemm(a, b, c, mid, i1, leaf)


def sym_commuting_product(a: np.ndarray, b: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """Compute symmetric product C = A @ B of two commuting symmetric matrices (1*N^3 leading flops)."""
    a_f = np.asfortranarray(a)
    b_f = np.asfortranarray(b)
    n = a_f.shape[0]
    c_f = np.empty((n, n), dtype=np.float64, order="F") if out is None else out
    if np.shares_memory(c_f, a_f) or np.shares_memory(c_f, b_f):
        raise ValueError("out must not alias a or b in sym_commuting_product")
    gemmt, _ = detect_cblas_dgemmt()
    if gemmt is not None:
        gemmt(102, 121, 111, 111, n, n, 1.0, a_f, n, b_f, n, 0.0, c_f, n)
    else:
        leaf = 128 if n <= 1024 else 256
        _recursive_upper_gemm(a_f, b_f, c_f, 0, n, leaf=leaf)
    return fast_mirror(c_f)


def sym_square(a: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Compute symmetric square alpha * A @ A^T via DSYRK + fast_mirror (1*N^3 leading flops)."""
    a_f = np.asfortranarray(a)
    c_f = blas.dsyrk(alpha, a_f, lower=0)
    return fast_mirror(c_f)


def kernel_summary() -> dict:
    _, gemmt_desc = detect_cblas_dgemmt()
    c_lib = bool(_build_fast_sym_lib())
    out = {"gemmt_backend": gemmt_desc, "c_openmp_mirror": c_lib}
    if torch is not None and torch.cuda.is_available():
        out["gpu_single_triangle"] = gpu_kernel_summary()
    return out


# ---------------------------------------------------------------------------
# 3. CPU BLAS-3 Evaluators (All Tiers m=0..4 + Baselines EVD/GESDD/RSVD64)
# ---------------------------------------------------------------------------
def cpu_poly_apply(Y: np.ndarray, M: float, program: dict) -> np.ndarray:
    """Evaluate stored m-product polynomial denoiser F_p(Y) = p(Y Y^T / M^2) Y on CPU."""
    if Y.shape[0] > Y.shape[1]:
        return cpu_poly_apply(Y.T, M, program).T
    obs = np.asfortranarray(Y)
    kind = program.get("kind", "circuit_storage")

    if kind == "const":
        return float(program["power"][0]) * obs
    if kind == "affine":
        a0, a1 = program["power"]
        t = fast_diag_add(sym_square(obs, 2.0 / (M * M)), -1.0)
        return blas.dgemm(1.0, fast_diag_add(a1 * t, a0), obs)
    if kind == "square":
        c0, c1, c2 = program["power"]
        h = float(program.get("shift", 0.0))
        t = fast_diag_add(sym_square(obs, 2.0 / (M * M)), h - 1.0)
        t2 = sym_square(t, 1.0)
        gain = _lincomb3(c0, c1, t, c2, t2, 0.0, t2, out=t2)
        return blas.dgemm(1.0, gain, obs)
    if kind == "quartic":
        c = program["power"]
        h = float(program.get("shift", 0.0))
        t = fast_diag_add(sym_square(obs, 2.0 / (M * M)), h - 1.0)
        t2 = sym_square(t, 1.0)
        if abs(c[3]) <= 1e-12:
            z2 = sym_square(t2, float(c[4]))
        else:
            rhs = _lincomb3(0.0, float(c[3]), t, float(c[4]), t2, 0.0, t2)
            z2 = sym_commuting_product(t2, rhs)
        gain = _lincomb3(c[0], c[1], t, c[2], t2, 1.0, z2, out=z2)
        return blas.dgemm(1.0, gain, obs)
    if kind == "sextic":
        c = program["power"]
        t = fast_diag_add(sym_square(obs, 2.0 / (M * M)), -1.0)
        t2 = sym_square(t, 1.0)
        t3 = sym_commuting_product(t, t2)
        z3 = sym_commuting_product(t3, c[4] * t + c[5] * t2 + c[6] * t3)
        return blas.dgemm(1.0, fast_diag_add(c[1] * t + c[2] * t2 + c[3] * t3 + z3, c[0]), obs)
    if kind == "SSM8_GEN":
        t = fast_diag_add(sym_square(obs, 2.0 / (M * M)), -1.0)
        t2 = sym_square(t, 1.0)
        alp, bet = program["u4"]
        u4 = sym_commuting_product(t2, alp * t2 + bet * t)
        sig = program["sigma"]
        l2, r2, l1, r1 = program["factors"]
        p8 = sym_commuting_product(u4 + l2 * t2 + l1 * t, sig * u4 + r2 * t2 + r1 * t)
        sc = float(program.get("scale", 1.0))
        w0, w1, w2, wu = program["readout"]
        return blas.dgemm(1.0, fast_diag_add(sc * p8 + wu * u4 + w2 * t2 + w1 * t, w0), obs)
    if kind == "PS9":
        t = fast_diag_add(sym_square(obs, 2.0 / (M * M)), float(program.get("shift", 0.0)) - 1.0)
        y2 = sym_square(t, 1.0)
        y3 = sym_commuting_product(y2, t)
        a = program["power"]
        b6 = fast_diag_add(a[7] * t + a[8] * y2, a[6])
        b3 = fast_diag_add(a[4] * t + a[5] * y2, a[3])
        val = sym_commuting_product(a[9] * y3 + b6, y3) + b3
        gain = fast_diag_add(sym_commuting_product(val, y3) + a[1] * t + a[2] * y2, a[0])
        return blas.dgemm(1.0, gain, obs)
    if kind in ("SSM8", "SSMM12", "SSMM16", "quotient"):
        t = fast_diag_add(sym_square(obs, 2.0 / (M * M)), float(program.get("shift", 0.0)) - 1.0)
        y2 = sym_square(t, 1.0)
        y4 = sym_square(y2, 1.0)
        r, l_f, m_f, n_f = program["factors"]
        b0, b1, b2, b4 = program["readout8"]
        f1 = _lincomb3(0.0, 1.0, y4, r, y2, m_f, t)
        f2 = _lincomb3(0.0, 1.0, y4, l_f, y2, n_f, t)
        q = sym_commuting_product(f1, f2)
        _lincomb5(b0, 1.0, q, b1, t, b2, y2, b4, y4, 0.0, y4, out=q)
        if kind == "SSM8":
            gain = _lincomb3(0.0, float(program["leading"]), q, 0.0, q, 0.0, q, out=f1)
        elif kind == "SSMM12":
            z = float(program["divisor_linear"])
            a0, b_c, c_c = program["remainder"]
            lead = float(program["leading"])
            _lincomb3(0.0, 1.0, y4, z, t, 0.0, t, out=f1)
            sym_commuting_product(q, f1, out=f2)
            gain = _lincomb3(lead * a0, lead, f2, lead * b_c, t, lead * c_c, y2, out=f1)
        elif kind == "quotient":
            a0, b_c, c_c, e_c, w_q, u_q, j_q, k_q, z_q = program["weights"]
            _lincomb5(0.0, u_q, t, j_q, y2, k_q, y4, z_q, q, 0.0, q, out=f1)
            sym_commuting_product(q, f1, out=f2)
            gain = _lincomb5(a0, 1.0, f2, w_q, q, b_c, t, c_c, y2, e_c, y4, out=f1)
        else:  # SSMM16
            d4, d2, d1 = program["delta"]
            a0, b_c, c_c, e_c, wm, wt = program["readout"]
            _lincomb5(0.0, 1.0, q, -d4, y4, -d2, y2, -d1, t, 0.0, t, out=f1)
            _lincomb5(0.0, 1.0, q, d4, y4, d2, y2, d1, t, 0.0, t, out=f2)
            z4 = sym_commuting_product(f1, f2)
            gain = _lincomb5(a0, wt, z4, wm, q, b_c, t, c_c, y2, e_c, y4, out=f1)
        return blas.dgemm(1.0, gain, obs)

    # Circuit storage dict from paper_circuits.fit_circuits (used in amortized ascent):
    mode = program.get("mode", "standard")
    if mode == "standard" and program.get("degree") in (8, 12, 16):
        t = fast_diag_add(sym_square(obs, 2.0 / (M * M)), float(program["shift"]) - 1.0)
        y2 = sym_square(t, 1.0)
        y4 = sym_square(y2, 1.0)
        r, l_f, m_f, n_f = program["factors"]
        b0, b1, b2, b4 = program["readout8"]
        f1 = _lincomb3(0.0, 1.0, y4, r, y2, m_f, t)
        f2 = _lincomb3(0.0, 1.0, y4, l_f, y2, n_f, t)
        q = sym_commuting_product(f1, f2)
        _lincomb5(b0, 1.0, q, b1, t, b2, y2, b4, y4, 0.0, y4, out=q)
        deg = program["degree"]
        if deg == 8:
            gain = _lincomb3(0.0, float(program["leading"]), q, 0.0, q, 0.0, q, out=f1)
        elif deg == 12:
            a0, a1, a2 = program["remainder"]
            lead = float(program["leading"])
            _lincomb3(0.0, 1.0, y4, float(program["cubic_root"]), t, 0.0, t, out=f1)
            sym_commuting_product(f1, q, out=f2)
            gain = _lincomb3(lead * a0, lead, f2, lead * a1, t, lead * a2, y2, out=f1)
        else:
            s_d, t_d, u_d = program["delta"]
            a0, a1, a2, a4 = program["affine"]
            lead = float(program["leading"])
            _lincomb5(0.0, 1.0, q, -s_d, y4, -t_d, y2, -u_d, t, 0.0, t, out=f1)
            _lincomb5(0.0, 1.0, q, s_d, y4, t_d, y2, u_d, t, 0.0, t, out=f2)
            z4 = sym_commuting_product(f1, f2)
            gain = _lincomb5(a0, lead, z4, lead * (s_d * s_d), q, a1, t, a2, y2, a4, y4, out=f1)
        return blas.dgemm(1.0, gain, obs)

    raise ValueError(f"Unsupported program kind/mode: {program}")


def cpu_nested_apply(Y: np.ndarray, M: float, c_cheb: np.ndarray) -> np.ndarray:
    """Evaluate lacunary nested-squaring Chebyshev polynomial (degrees 4, 8, 16) via DSYRK."""
    obs = np.asfortranarray(Y)
    t = fast_diag_add(sym_square(obs, 2.0 / (M * M)), -1.0)
    gain = float(c_cheb[1]) * t
    j = 2
    while j < len(c_cheb):
        t = fast_diag_add(sym_square(t, 2.0), -1.0)
        if c_cheb[j] != 0.0:
            gain = gain + float(c_cheb[j]) * t
        j *= 2
    return blas.dgemm(1.0, fast_diag_add(gain, float(c_cheb[0])), obs)


def cpu_evd_apply(Y: np.ndarray, lookup, symmetric: bool = True) -> np.ndarray:
    """Gram eigendecomposition via DSYRK + DSYEVD + either SYRK+DGEMM or 2-DGEMM."""
    if Y.shape[0] > Y.shape[1]:
        return cpu_evd_apply(Y.T, lookup, symmetric=symmetric).T
    obs = np.asfortranarray(Y)
    g_upper = blas.dsyrk(1.0, obs, lower=0)
    w, u_mat = linalg.eigh(g_upper, lower=False, driver="evd", check_finite=False, overwrite_a=True)
    s = np.sqrt(np.maximum(0.0, w))
    gain = lookup(s) / np.maximum(s, 1e-300)
    if symmetric:
        w_fac = np.asfortranarray(u_mat * np.sqrt(np.maximum(0.0, gain)))
        h_mat = fast_mirror(blas.dsyrk(1.0, w_fac, lower=0))
        return blas.dgemm(1.0, h_mat, obs)
    tmp = blas.dgemm(1.0, u_mat, obs, trans_a=True)
    return blas.dgemm(1.0, np.asfortranarray(u_mat * gain), tmp)


def cpu_gesdd_apply(Y: np.ndarray, lookup) -> np.ndarray:
    """Full divide-and-conquer thin SVD (DGESDD) + DGEMM reconstruction."""
    obs = np.asfortranarray(Y)
    u_mat, s, vt_mat = linalg.svd(obs, full_matrices=False, check_finite=False, lapack_driver="gesdd")
    return blas.dgemm(1.0, np.asfortranarray(u_mat * lookup(s)), np.asfortranarray(vt_mat))


def cpu_rsvd64_apply(Y: np.ndarray, lookup, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Rank-64 randomized SVD (72 sketch cols, q=2 power iterations)."""
    obs = np.asfortranarray(Y)
    omega = np.asfortranarray(rng.standard_normal((obs.shape[1], 72)))
    q_mat = np.asfortranarray(linalg.qr(blas.dgemm(1.0, obs, omega), mode="economic", check_finite=False)[0])
    for _ in range(2):
        w_mat = np.asfortranarray(linalg.qr(blas.dgemm(1.0, obs, q_mat, trans_a=True), mode="economic", check_finite=False)[0])
        q_mat = np.asfortranarray(linalg.qr(blas.dgemm(1.0, obs, w_mat), mode="economic", check_finite=False)[0])
    u_sub, s_sub, vt_sub = linalg.svd(blas.dgemm(1.0, q_mat, obs, trans_a=True), full_matrices=False, check_finite=False, lapack_driver="gesdd")
    f_vals = lookup(s_sub[:64])
    q_u = blas.dgemm(1.0, q_mat, np.asfortranarray(u_sub[:, :64]))
    est = blas.dgemm(1.0, np.asfortranarray(q_u * f_vals), np.asfortranarray(vt_sub[:64]))
    return est, int(np.sum(f_vals > 0.0))


# ---------------------------------------------------------------------------
# 4. Block-Krylov Outlier Screen (Remark 4) & Two-Probe SURE (Section VI-B)
# ---------------------------------------------------------------------------
def cpu_krylov_top(Y: np.ndarray, M: float, probe: np.ndarray, initial: int = 8, limit: int = 40, tolerance: float = 2e-10):
    """Two-column block-Krylov screen of Y^T Y (terminates at step=initial when Ritz s_1 <= M)."""
    nr, nc = Y.shape
    b = probe.shape[1]
    cap = initial if limit <= initial else initial
    v_bas = np.empty((nc, b * cap), dtype=np.float64, order="F")
    yv_bas = np.empty((nr, b * cap), dtype=np.float64, order="F")
    nv_bas = np.empty((nc, b * cap), dtype=np.float64, order="F")
    block = np.asfortranarray(probe)

    for step in range(1, limit + 1):
        i, j = (step - 1) * b, step * b
        if j > v_bas.shape[1]:
            new_v = np.empty((nc, b * limit), dtype=np.float64, order="F")
            new_yv = np.empty((nr, b * limit), dtype=np.float64, order="F")
            new_nv = np.empty((nc, b * limit), dtype=np.float64, order="F")
            new_v[:, :i] = v_bas[:, :i]
            new_yv[:, :i] = yv_bas[:, :i]
            new_nv[:, :i] = nv_bas[:, :i]
            v_bas, yv_bas, nv_bas = new_v, new_yv, new_nv
        v_bas[:, i:j] = block
        yv_cur = blas.dgemm(1.0, Y, block)
        yv_bas[:, i:j] = yv_cur
        nv_bas[:, i:j] = blas.dgemm(1.0, Y, yv_cur, trans_a=True)
        if step >= initial and ((step - initial) % 4 == 0 or step == limit):
            proj = yv_bas[:, :j].T @ yv_bas[:, :j]
            vals, small = linalg.eigh(proj, subset_by_index=(j - 2, j - 1), check_finite=False)
            s = np.sqrt(np.maximum(vals[::-1], 0.0))
            small = small[:, ::-1]
            v_vec = v_bas[:, :j] @ small
            u_vec = (yv_bas[:, :j] @ small) / np.maximum(s, 1e-300)
            resid = np.linalg.norm(nv_bas[:, :j] @ small / np.maximum(s, 1e-300) - v_vec * s, axis=0) / np.maximum(s, 1e-300)
            if s[0] <= M or resid[0] <= tolerance or step == limit:
                return s, u_vec, v_vec, resid, step
        if step < limit:
            work = nv_bas[:, i:j].copy()
            for _ in range(2):
                work -= v_bas[:, :j] @ (v_bas[:, :j].T @ work)
            block = np.asfortranarray(linalg.qr(work, mode="economic", check_finite=False)[0])
    raise RuntimeError("Unreachable Krylov termination")


def cpu_krylov_safeguard(Y: np.ndarray, M: float, program: dict, oracle_fn, probe: np.ndarray):
    s, u_vec, v_vec, resid, steps = cpu_krylov_top(Y, M, probe)
    triggered = bool(s[0] > M)
    if not triggered:
        return cpu_poly_apply(Y, M, program), False, steps
    reduced = blas.dger(-float(s[0]), u_vec[:, 0], v_vec[:, 0], a=np.array(Y, copy=True, order="F"), overwrite_a=1)
    bulk_out = np.asfortranarray(cpu_poly_apply(reduced, M, program))
    shrunk_spike = float(np.asarray(oracle_fn(s[:1]))[0])
    full_out = blas.dger(shrunk_spike, u_vec[:, 0], v_vec[:, 0], a=bulk_out, overwrite_a=1)
    return full_out, True, steps


class _Tangent:
    """Forward directional derivative pair (value, directional_derivative)."""
    __slots__ = ("x", "dx")

    def __init__(self, x, dx):
        self.x, self.dx = x, dx

    def __add__(self, other):
        return _Tangent(self.x + other.x, self.dx + other.dx)

    def __sub__(self, other):
        return _Tangent(self.x - other.x, self.dx - other.dx)

    def __rmul__(self, number):
        return _Tangent(number * self.x, number * self.dx)

    def __matmul__(self, other):
        return _Tangent(
            blas.dgemm(1.0, self.x, other.x),
            blas.dgemm(1.0, self.dx, other.x) + blas.dgemm(1.0, self.x, other.dx),
        )

    def shift(self, constant: float):
        x = self.x.copy()
        x.flat[:: len(x) + 1] += constant
        return _Tangent(x, self.dx)


def cpu_sure_direct_probe(Y: np.ndarray, Z: np.ndarray, M_cand: float, pg: dict) -> tuple[float, float]:
    """Forward-mode directional derivative of F_p(Y; M_cand) along probe Z."""
    y = _Tangent(Y, Z)
    yt = _Tangent(Y.T, Z.T)
    t = (2.0 / (M_cand * M_cand) * (y @ yt)).shift(pg["shift"] - 1.0)
    t2 = t @ t
    t4 = t2 @ t2
    r, l_f, m_f, n_f = pg["factors"]
    b0, b1, b2, b4 = pg["readout8"]
    q = ((t4 + r * t2 + m_f * t) @ (t4 + l_f * t2 + n_f * t) + b1 * t + b2 * t2 + b4 * t4).shift(b0)
    if pg["kind"] == "quotient":
        a0, b_c, c_c, e_c, w_q, u_q, j_q, k_q, z_q = pg["weights"]
        h = ((q @ (u_q * t + j_q * t2 + k_q * t4 + z_q * q)) + w_q * q + b_c * t + c_c * t2 + e_c * t4).shift(a0)
    else:
        d4, d2, d1 = pg["delta"]
        delta = d4 * t4 + d2 * t2 + d1 * t
        a0, b_c, c_c, e_c, w_q, z_q = pg["readout"]
        h = (z_q * ((q - delta) @ (q + delta)) + w_q * q + b_c * t + c_c * t2 + e_c * t4).shift(a0)
    val = h @ y
    return float(np.vdot(Z, val.dx)), float(np.vdot(val.x - Y, val.x - Y))


def cpu_sure_cheb_sweep(Y: np.ndarray, probes: np.ndarray, M_nom: float, v_noise: float, c_cheb: np.ndarray, scales: np.ndarray, rng: np.random.Generator):
    """51-scale two-probe SURE calibration via shared degree-16 Chebyshev tangent recurrence."""
    n = Y.shape[0]
    block = rng.standard_normal((n, 3))
    for _ in range(8):
        block = linalg.qr(Y @ (Y.T @ block), mode="economic", check_finite=False)[0]
    radius = 1.025 * float(linalg.svdvals(Y.T @ block, check_finite=False)[0])

    angles = (np.arange(17) + 0.5) * np.pi / 17.0
    interp = 2.0 * np.cos(np.outer(angles, np.arange(17))) / 17.0
    interp[:, 0] /= 2.0
    ratio = radius / M_nom
    inner = (ratio * ratio) * (1.0 + np.cos(angles)[None, :]) / (scales[:, None] ** 2) - 1.0
    weights = ch.chebval(inner, c_cheb) @ interp

    t_mat = fast_diag_add(sym_square(Y, 2.0 / (radius * radius)), -1.0)
    tangents = []
    for z in probes:
        zyt = blas.dgemm(1.0, z, Y, trans_b=True)
        tangents.append((2.0 / (radius * radius)) * np.asfortranarray(zyt + zyt.T))
    basis = [np.asfortranarray(Y), blas.dgemm(1.0, t_mat, Y)]
    probes_f = [np.asfortranarray(z) for z in probes]
    prior = list(probes_f)
    current = [blas.dgemm(1.0, dt, Y) + blas.dgemm(1.0, t_mat, z) for dt, z in zip(tangents, probes_f)]
    traces = [[float(np.vdot(z, z)), float(np.vdot(z, u))] for z, u in zip(probes_f, current)]
    for _ in range(2, 17):
        following = 2.0 * blas.dgemm(1.0, t_mat, basis[-1]) - basis[-2]
        for k, z in enumerate(probes_f):
            dx = 2.0 * (blas.dgemm(1.0, tangents[k], basis[-1]) + blas.dgemm(1.0, t_mat, current[k])) - prior[k]
            traces[k].append(float(np.vdot(z, dx)))
            prior[k], current[k] = current[k], dx
        basis.append(following)
    mat_flat = np.asarray(basis).reshape(17, -1)
    r_fac = linalg.qr(mat_flat.T, mode="r", check_finite=False)[0][:17]

    residual = weights.copy()
    residual[:, 0] -= 1.0
    sq_norms = np.sum((residual @ r_fac.T) ** 2, axis=1)
    div_est = weights @ np.asarray(traces).T
    sure_curve = sq_norms / n + 2.0 * v_noise * div_est.mean(axis=1) / (n * n) - v_noise
    idx = int(np.argmin(sure_curve))
    return float(scales[idx]), sure_curve


# ---------------------------------------------------------------------------
# 5. CUDA IEEE-754 Binary64 Single-Triangle cuBLAS (DSYRK / DSYRKX) + Fused Kernels
# ---------------------------------------------------------------------------
_CUBLAS_HANDLE_LIB = None
_FAST_GPU_SYM_LIB = None
_GPU_SYM_BACKEND_CACHE = {}

_CUBLAS_FILL_MODE_UPPER = 1
_CUBLAS_OP_N = 0
_CUBLAS_OP_T = 1


def _load_cublas_ctypes():
    """Locate the exact libcublas shared library already loaded by PyTorch and bind DSYRK/DSYRKX."""
    global _CUBLAS_HANDLE_LIB
    if _CUBLAS_HANDLE_LIB is not None:
        return _CUBLAS_HANDLE_LIB
    if torch is None or not torch.cuda.is_available():
        _CUBLAS_HANDLE_LIB = False
        return False

    # Force PyTorch to initialize CUDA context & cuBLAS handle on current device
    dev = torch.device("cuda", torch.cuda.current_device())
    _dummy = torch.ones((2, 2), dtype=torch.float64, device=dev)
    _ = torch.mm(_dummy, _dummy)

    candidates = []
    seen = set()

    def _add(p: str | None):
        if p and p not in seen:
            seen.add(p)
            candidates.append(p)

    # 1. Linux /proc/self/maps gives the exact libcublas.so mapped by PyTorch
    maps_file = Path("/proc/self/maps")
    if maps_file.exists():
        for line in maps_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "cublas" not in line.lower():
                continue
            parts = line.split()
            if len(parts) >= 6:
                fp = parts[-1]
                name = Path(fp).name.lower()
                if name.startswith("libcublas.so") and "cublaslt" not in name:
                    _add(fp)

    # 2. Search torch/lib and standard system library names
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if torch_lib.exists():
        for pat in ("libcublas.so*", "cublas64_*.dll"):
            for fp in sorted(torch_lib.glob(pat)):
                if "cublaslt" not in fp.name.lower():
                    _add(str(fp))

    for fallback_name in ("libcublas.so.13", "libcublas.so.12", "libcublas.so.11", "libcublas.so"):
        _add(fallback_name)

    c_vp = ctypes.c_void_p
    c_i = ctypes.c_int
    c_dp = ctypes.POINTER(ctypes.c_double)

    for cand in candidates:
        try:
            lib = ctypes.CDLL(cand)
            if not (hasattr(lib, "cublasDsyrk_v2") and hasattr(lib, "cublasSetStream_v2")):
                continue
            lib.cublasSetStream_v2.argtypes = [c_vp, c_vp]
            lib.cublasSetStream_v2.restype = c_i
            lib.cublasDsyrk_v2.argtypes = [c_vp, c_i, c_i, c_i, c_i, c_dp, c_vp, c_i, c_dp, c_vp, c_i]
            lib.cublasDsyrk_v2.restype = c_i
            has_syrkx = hasattr(lib, "cublasDsyrkx")
            if has_syrkx:
                lib.cublasDsyrkx.argtypes = [c_vp, c_i, c_i, c_i, c_i, c_dp, c_vp, c_i, c_vp, c_i, c_dp, c_vp, c_i]
                lib.cublasDsyrkx.restype = c_i
            _CUBLAS_HANDLE_LIB = (lib, Path(cand).name, has_syrkx)
            return _CUBLAS_HANDLE_LIB
        except Exception:
            continue

    _CUBLAS_HANDLE_LIB = False
    return False


def _build_fast_gpu_sym_lib(device=None):
    """Compile lightweight pure-CUDA shared-memory upper-to-lower mirror & fused lincomb3/5 kernels."""
    global _FAST_GPU_SYM_LIB
    if _FAST_GPU_SYM_LIB is not None:
        return _FAST_GPU_SYM_LIB
    if torch is None or not torch.cuda.is_available():
        _FAST_GPU_SYM_LIB = False
        return False
    nvcc = shutil.which("nvcc")
    if nvcc is None and Path("/usr/local/cuda/bin/nvcc").exists():
        nvcc = "/usr/local/cuda/bin/nvcc"
    if nvcc is None:
        _FAST_GPU_SYM_LIB = False
        return False

    cu_src = r"""
#include <stdint.h>
#include <cuda_runtime.h>

__global__ void mirror_upper_colmajor_kernel(double* a, int64_t n, double diag_add, int add_diag) {
    __shared__ double tile[32][33];
    int64_t bx = blockIdx.x;
    int64_t by = blockIdx.y;
    if (bx > by) return;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int64_t row_u = bx * 32 + tx;
    int64_t col_u = by * 32 + ty;

    if (row_u < n && col_u < n) {
        double val = a[row_u + col_u * n];
        if (add_diag && row_u == col_u) {
            val += diag_add;
            a[row_u + col_u * n] = val;
        }
        tile[ty][tx] = val;
    }
    __syncthreads();

    int64_t row_l = by * 32 + tx;
    int64_t col_l = bx * 32 + ty;
    if (row_l < n && col_l < n && row_l > col_l) {
        a[row_l + col_l * n] = tile[tx][ty];
    }
}

__global__ void add_diag_colmajor_kernel(double* a, int64_t n, double c) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        a[i + i * n] += c;
    }
}

__global__ void lincomb3_colmajor_kernel(
    double* out, int64_t len, int64_t n_diag, double c0,
    double c1, const double* x1,
    double c2, const double* x2,
    double c3, const double* x3
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t diag_step = n_diag + 1;
    for (int64_t i = idx; i < len; i += stride) {
        double v = 0.0;
        if (c1 != 0.0) v += c1 * x1[i];
        if (c2 != 0.0) v += c2 * x2[i];
        if (c3 != 0.0) v += c3 * x3[i];
        if (c0 != 0.0 && n_diag > 0 && (i % diag_step == 0)) v += c0;
        out[i] = v;
    }
}

__global__ void lincomb5_colmajor_kernel(
    double* out, int64_t len, int64_t n_diag, double c0,
    double c1, const double* x1,
    double c2, const double* x2,
    double c3, const double* x3,
    double c4, const double* x4,
    double c5, const double* x5
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t diag_step = n_diag + 1;
    for (int64_t i = idx; i < len; i += stride) {
        double v = 0.0;
        if (c1 != 0.0) v += c1 * x1[i];
        if (c2 != 0.0) v += c2 * x2[i];
        if (c3 != 0.0) v += c3 * x3[i];
        if (c4 != 0.0) v += c4 * x4[i];
        if (c5 != 0.0) v += c5 * x5[i];
        if (c0 != 0.0 && n_diag > 0 && (i % diag_step == 0)) v += c0;
        out[i] = v;
    }
}

extern "C" {
int launch_mirror_upper_f64(void* a, int64_t n, double diag_add, int add_diag, void* stream) {
    dim3 block(32, 32);
    int gn = (int)((n + 31) / 32);
    dim3 grid(gn, gn);
    mirror_upper_colmajor_kernel<<<grid, block, 0, (cudaStream_t)stream>>>((double*)a, n, diag_add, add_diag);
    return (int)cudaGetLastError();
}

int launch_add_diag_f64(void* a, int64_t n, double c, void* stream) {
    int block = 256;
    int grid = (int)((n + block - 1) / block);
    add_diag_colmajor_kernel<<<grid, block, 0, (cudaStream_t)stream>>>((double*)a, n, c);
    return (int)cudaGetLastError();
}

int launch_lincomb3_f64(
    void* out, int64_t len, int64_t n_diag, double c0,
    double c1, const void* x1,
    double c2, const void* x2,
    double c3, const void* x3,
    void* stream
) {
    int block = 256;
    int grid = (int)((len + block - 1) / block);
    if (grid > 4096) grid = 4096;
    lincomb3_colmajor_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (double*)out, len, n_diag, c0, c1, (const double*)x1, c2, (const double*)x2, c3, (const double*)x3
    );
    return (int)cudaGetLastError();
}

int launch_lincomb5_f64(
    void* out, int64_t len, int64_t n_diag, double c0,
    double c1, const void* x1,
    double c2, const void* x2,
    double c3, const void* x3,
    double c4, const void* x4,
    double c5, const void* x5,
    void* stream
) {
    int block = 256;
    int grid = (int)((len + block - 1) / block);
    if (grid > 4096) grid = 4096;
    lincomb5_colmajor_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (double*)out, len, n_diag, c0,
        c1, (const double*)x1, c2, (const double*)x2, c3, (const double*)x3,
        c4, (const double*)x4, c5, (const double*)x5
    );
    return (int)cudaGetLastError();
}
}
"""
    try:
        dev = torch.device("cuda", torch.cuda.current_device()) if device is None else device
        maj, minr = torch.cuda.get_device_capability(dev)
        tmpdir = Path(tempfile.gettempdir()) / "tsp_poly_rie_cuda"
        tmpdir.mkdir(parents=True, exist_ok=True)
        cu_file = tmpdir / "fast_gpu_sym_v1.cu"
        so_file = tmpdir / f"fast_gpu_sym_v1_sm{maj}{minr}.so"
        if not so_file.exists():
            cu_file.write_text(cu_src, encoding="utf-8")
            cmds = [
                [nvcc, "-O3", f"-arch=sm_{maj}{minr}", "--shared", "-Xcompiler", "-fPIC", str(cu_file), "-o", str(so_file)],
                [nvcc, "-O3", "--shared", "-Xcompiler", "-fPIC", str(cu_file), "-o", str(so_file)],
            ]
            compiled = False
            for cmd in cmds:
                res = subprocess.run(cmd, capture_output=True)
                if res.returncode == 0 and so_file.exists():
                    compiled = True
                    break
            if not compiled:
                _FAST_GPU_SYM_LIB = False
                return False

        lib = ctypes.CDLL(str(so_file))
        c_vp, c_i64, c_d, c_i = ctypes.c_void_p, ctypes.c_int64, ctypes.c_double, ctypes.c_int
        lib.launch_mirror_upper_f64.argtypes = [c_vp, c_i64, c_d, c_i, c_vp]
        lib.launch_mirror_upper_f64.restype = c_i
        lib.launch_add_diag_f64.argtypes = [c_vp, c_i64, c_d, c_vp]
        lib.launch_add_diag_f64.restype = c_i
        lib.launch_lincomb3_f64.argtypes = [c_vp, c_i64, c_i64, c_d, c_d, c_vp, c_d, c_vp, c_d, c_vp, c_vp]
        lib.launch_lincomb3_f64.restype = c_i
        lib.launch_lincomb5_f64.argtypes = [
            c_vp, c_i64, c_i64, c_d,
            c_d, c_vp, c_d, c_vp, c_d, c_vp, c_d, c_vp, c_d, c_vp,
            c_vp,
        ]
        lib.launch_lincomb5_f64.restype = c_i
        _FAST_GPU_SYM_LIB = lib
        return lib
    except Exception:
        _FAST_GPU_SYM_LIB = False
        return False


def _alloc_colmajor_sym(n: int, device) -> "torch.Tensor":
    """Allocate an (n, n) float64 tensor in native Column-Major layout: stride == (1, n)."""
    return torch.empty_strided((n, n), (1, n), dtype=torch.float64, device=device)


def _is_colmajor_sq(mat) -> bool:
    n = mat.shape[0]
    return mat.ndim == 2 and mat.shape[1] == n and mat.stride(0) == 1 and mat.stride(1) == n


def _gpu_mirror_upper(mat, diag_shift: float = 0.0):
    """Mirror Column-Major upper triangle (row <= col) into lower triangle (row > col) in-place."""
    n = mat.shape[0]
    lib = _build_fast_gpu_sym_lib(mat.device)
    if lib and _is_colmajor_sq(mat):
        stream = ctypes.c_void_p(int(torch.cuda.current_stream(mat.device).cuda_stream))
        err = lib.launch_mirror_upper_f64(
            ctypes.c_void_p(mat.data_ptr()),
            int(n),
            float(diag_shift),
            1 if diag_shift != 0.0 else 0,
            stream,
        )
        if err == 0:
            return mat
    # Fallback using PyTorch triangular copy
    upper = torch.triu(mat)
    mat.copy_(upper + torch.triu(mat, diagonal=1).T)
    if diag_shift != 0.0:
        mat.diagonal().add_(float(diag_shift))
    return mat


def _gpu_add_diag_inplace(mat, val: float):
    if val == 0.0:
        return mat
    lib = _build_fast_gpu_sym_lib(mat.device)
    if lib and _is_colmajor_sq(mat):
        stream = ctypes.c_void_p(int(torch.cuda.current_stream(mat.device).cuda_stream))
        err = lib.launch_add_diag_f64(ctypes.c_void_p(mat.data_ptr()), int(mat.shape[0]), float(val), stream)
        if err == 0:
            return mat
    mat.diagonal().add_(float(val))
    return mat


def _gpu_add_diag(mat, val: float):
    if val == 0.0:
        return mat
    out = mat.clone()
    out.diagonal().add_(val)
    return out


def _gpu_lincomb3(c0: float, c1: float, x1, c2: float, x2, c3: float, x3, out=None):
    """Single-pass fused Column-Major linear combination c0*I + c1*x1 + c2*x2 + c3*x3 on GPU."""
    n = x1.shape[0]
    if out is None:
        out = _alloc_colmajor_sym(n, x1.device)
    lib = _build_fast_gpu_sym_lib(x1.device)
    if lib and all(_is_colmajor_sq(m) for m in (out, x1, x2, x3)):
        stream = ctypes.c_void_p(int(torch.cuda.current_stream(x1.device).cuda_stream))
        err = lib.launch_lincomb3_f64(
            ctypes.c_void_p(out.data_ptr()),
            int(n * n),
            int(n),
            float(c0),
            float(c1), ctypes.c_void_p(x1.data_ptr()),
            float(c2), ctypes.c_void_p(x2.data_ptr()),
            float(c3), ctypes.c_void_p(x3.data_ptr()),
            stream,
        )
        if err == 0:
            return out
    res = float(c1) * x1 + float(c2) * x2 + float(c3) * x3
    out.copy_(res)
    return _gpu_add_diag_inplace(out, float(c0))


def _gpu_lincomb5(c0: float, c1: float, x1, c2: float, x2, c3: float, x3, c4: float, x4, c5: float, x5, out=None):
    """Single-pass fused Column-Major linear combination c0*I + sum_{k=1}^5 c_k*x_k on GPU."""
    n = x1.shape[0]
    if out is None:
        out = _alloc_colmajor_sym(n, x1.device)
    lib = _build_fast_gpu_sym_lib(x1.device)
    if lib and all(_is_colmajor_sq(m) for m in (out, x1, x2, x3, x4, x5)):
        stream = ctypes.c_void_p(int(torch.cuda.current_stream(x1.device).cuda_stream))
        err = lib.launch_lincomb5_f64(
            ctypes.c_void_p(out.data_ptr()),
            int(n * n),
            int(n),
            float(c0),
            float(c1), ctypes.c_void_p(x1.data_ptr()),
            float(c2), ctypes.c_void_p(x2.data_ptr()),
            float(c3), ctypes.c_void_p(x3.data_ptr()),
            float(c4), ctypes.c_void_p(x4.data_ptr()),
            float(c5), ctypes.c_void_p(x5.data_ptr()),
            stream,
        )
        if err == 0:
            return out
    res = float(c1) * x1 + float(c2) * x2 + float(c3) * x3 + float(c4) * x4 + float(c5) * x5
    out.copy_(res)
    return _gpu_add_diag_inplace(out, float(c0))


def gpu_sym_syrk(a, alpha: float = 1.0, mirror: bool = True, diag_shift: float = 0.0, out=None):
    """
    Single-triangle symmetric Gram update C = alpha * A @ A^T (+ diag_shift * I) via native cublasDsyrk_v2
    (1.0 * m^2 * k leading flops). Returns Column-Major (m, m) tensor with stride (1, m).
    """
    m, k = a.shape
    c = _alloc_colmajor_sym(m, a.device) if out is None else out
    cb = _load_cublas_ctypes()
    if cb:
        lib, _, _ = cb
        if a.stride(0) == 1 and a.stride(1) >= max(1, m):
            trans = _CUBLAS_OP_N
            lda = int(a.stride(1))
            a_use = a
        elif a.stride(1) == 1 and a.stride(0) >= max(1, k):
            trans = _CUBLAS_OP_T
            lda = int(a.stride(0))
            a_use = a
        else:
            a_use = a.contiguous()
            trans = _CUBLAS_OP_T
            lda = int(a_use.stride(0))

        handle = ctypes.c_void_p(int(torch.cuda.current_blas_handle()))
        stream = ctypes.c_void_p(int(torch.cuda.current_stream(a.device).cuda_stream))
        lib.cublasSetStream_v2(handle, stream)
        c_alpha = ctypes.c_double(float(alpha))
        c_beta = ctypes.c_double(0.0)
        st = lib.cublasDsyrk_v2(
            handle,
            _CUBLAS_FILL_MODE_UPPER,
            trans,
            int(m),
            int(k),
            ctypes.byref(c_alpha),
            ctypes.c_void_p(a_use.data_ptr()),
            lda,
            ctypes.byref(c_beta),
            ctypes.c_void_p(c.data_ptr()),
            int(m),
        )
        if st != 0:
            raise RuntimeError(f"cublasDsyrk_v2 failed with status {st}")
        if mirror:
            return _gpu_mirror_upper(c, diag_shift=diag_shift)
        if diag_shift != 0.0:
            _gpu_add_diag_inplace(c, diag_shift)
        return c

    # Fallback if libcublas ctypes is unavailable
    c.copy_(float(alpha) * (a @ a.T))
    if diag_shift != 0.0:
        _gpu_add_diag_inplace(c, diag_shift)
    return c


def _gpu_recursive_upper_gemm(a, b, c, i0: int, i1: int, leaf: int = 512):
    """Fill upper triangle of Column-Major c[i0:i1, i0:i1] = (a @ b)[i0:i1, i0:i1] via block-upper GEMMs."""
    m = i1 - i0
    if m <= leaf:
        c[i0:i1, i0:i1].copy_(a[i0:i1, :] @ b[:, i0:i1])
        return
    mid = i0 + (m // 2)
    c[i0:mid, mid:i1].copy_(a[i0:mid, :] @ b[:, mid:i1])
    _gpu_recursive_upper_gemm(a, b, c, i0, mid, leaf)
    _gpu_recursive_upper_gemm(a, b, c, mid, i1, leaf)


def _raw_cublas_syrkx(a, b, c) -> bool:
    """Invoke cublasDsyrkx on symmetric commuting (n, n) matrices A, B -> upper triangle of C."""
    cb = _load_cublas_ctypes()
    if not cb or not cb[2]:
        return False
    lib = cb[0]
    n = a.shape[0]
    a_ok = (a.stride(0) == 1 and a.stride(1) == n) or (a.stride(1) == 1 and a.stride(0) == n)
    b_ok = (b.stride(0) == 1 and b.stride(1) == n) or (b.stride(1) == 1 and b.stride(0) == n)
    a_use = a if a_ok else a.contiguous()
    b_use = b if b_ok else b.contiguous()
    handle = ctypes.c_void_p(int(torch.cuda.current_blas_handle()))
    stream = ctypes.c_void_p(int(torch.cuda.current_stream(a.device).cuda_stream))
    lib.cublasSetStream_v2(handle, stream)
    c_one = ctypes.c_double(1.0)
    c_zero = ctypes.c_double(0.0)
    st = lib.cublasDsyrkx(
        handle,
        _CUBLAS_FILL_MODE_UPPER,
        _CUBLAS_OP_N,
        int(n),
        int(n),
        ctypes.byref(c_one),
        ctypes.c_void_p(a_use.data_ptr()),
        int(n),
        ctypes.c_void_p(b_use.data_ptr()),
        int(n),
        ctypes.byref(c_zero),
        ctypes.c_void_p(c.data_ptr()),
        int(n),
    )
    if st != 0:
        raise RuntimeError(f"cublasDsyrkx failed with status {st}")
    return True


def detect_gpu_sym_backend(device=None) -> dict:
    """Verify < 1e-13 parity and auto-select fastest single-triangle commuting product on CUDA."""
    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    dev_idx = int(dev.index or 0)
    if dev_idx in _GPU_SYM_BACKEND_CACHE:
        return _GPU_SYM_BACKEND_CACHE[dev_idx]

    cb = _load_cublas_ctypes()
    cu_lib = bool(_build_fast_gpu_sym_lib(dev))
    if not cb:
        info = {
            "cublas_lib": None,
            "cuda_fused_mirror_lincomb": cu_lib,
            "syrk_backend": "fallback_gemm",
            "commuting_backend": "fallback_gemm",
        }
        _GPU_SYM_BACKEND_CACHE[dev_idx] = info
        return info

    _, lib_name, has_syrkx = cb

    # 1. Numerical parity verification (< 1e-13) on odd rectangular & commuting shapes
    gen = torch.Generator(device=dev)
    gen.manual_seed(20261207)
    y_rm = torch.randn((65, 113), generator=gen, dtype=torch.float64, device=dev)
    y_cm = y_rm.T.contiguous().T
    ref_gram = y_rm @ y_rm.T
    g_rm = gpu_sym_syrk(y_rm, alpha=1.3, mirror=True, diag_shift=-0.7)
    g_cm = gpu_sym_syrk(y_cm, alpha=1.3, mirror=True, diag_shift=-0.7)
    ref_g_shift = _gpu_add_diag(1.3 * ref_gram, -0.7)
    err_syrk = max(
        float(torch.linalg.norm(g_rm - ref_g_shift) / torch.linalg.norm(ref_g_shift)),
        float(torch.linalg.norm(g_cm - ref_g_shift) / torch.linalg.norm(ref_g_shift)),
    )
    assert err_syrk < 1e-13, f"GPU DSYRK parity failed: {err_syrk}"

    a_sym = gpu_sym_syrk(y_rm, alpha=0.5, mirror=True)
    b_sym = _gpu_lincomb3(0.25, 1.0, gpu_sym_syrk(a_sym, alpha=1.0, mirror=True), -0.35, a_sym, 0.0, a_sym)
    ref_ab = a_sym @ b_sym

    # 2. Benchmark cublasDsyrkx vs recursive block-upper DGEMM vs full DGEMM at N=1024
    nb = 1024
    yb = torch.randn((nb, nb), generator=gen, dtype=torch.float64, device=dev)
    ab = gpu_sym_syrk(yb, alpha=1.0 / nb, mirror=True)
    bb = _gpu_lincomb3(-0.2, 1.0, gpu_sym_syrk(ab, alpha=1.0, mirror=True), 0.4, ab, 0.0, ab)
    cb_out = _alloc_colmajor_sym(nb, dev)

    def _time_gpu_op(fn_call):
        fn_call()
        torch.cuda.synchronize(dev)
        ts = []
        for _ in range(3):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            fn_call()
            e1.record()
            torch.cuda.synchronize(dev)
            ts.append(float(e0.elapsed_time(e1)))
        return float(np.median(ts))

    t_full_gemm = _time_gpu_op(lambda: torch.mm(ab.T, bb.T))
    t_syrk = _time_gpu_op(lambda: gpu_sym_syrk(ab, alpha=1.0, mirror=True, out=cb_out))

    use_syrkx = False
    t_syrkx = None
    if has_syrkx:
        c_chk = _alloc_colmajor_sym(65, dev)
        _raw_cublas_syrkx(a_sym, b_sym, c_chk)
        _gpu_mirror_upper(c_chk)
        err_syrkx = float(torch.linalg.norm(c_chk - ref_ab) / torch.linalg.norm(ref_ab))
        assert err_syrkx < 1e-13, f"GPU DSYRKX parity failed: {err_syrkx}"
        t_syrkx = _time_gpu_op(lambda: (_raw_cublas_syrkx(ab, bb, cb_out), _gpu_mirror_upper(cb_out)))

    t_rec = _time_gpu_op(lambda: (_gpu_recursive_upper_gemm(ab, bb, cb_out, 0, nb, leaf=512), _gpu_mirror_upper(cb_out)))
    if t_syrkx is not None and t_syrkx <= 1.10 * t_rec:
        use_syrkx = True
        comm_desc = f"cublasDsyrkx in {lib_name} ({t_syrkx / max(t_full_gemm, 1e-6):.2f}x of full DGEMM at N={nb})"
    else:
        comm_desc = f"Recursive block-upper cublasDgemm ({t_rec / max(t_full_gemm, 1e-6):.2f}x of full DGEMM at N={nb})"

    info = {
        "cublas_lib": lib_name,
        "cuda_fused_mirror_lincomb": cu_lib,
        "syrk_backend": f"cublasDsyrk_v2 in {lib_name} ({t_syrk / max(t_full_gemm, 1e-6):.2f}x of full DGEMM at N={nb})",
        "commuting_backend": comm_desc,
        "use_syrkx": use_syrkx,
        "n1024_ms": {
            "full_dgemm": round(t_full_gemm, 3),
            "dsyrk_mirror": round(t_syrk, 3),
            "dsyrkx_mirror": round(t_syrkx, 3) if t_syrkx is not None else None,
            "rec_upper_mirror": round(t_rec, 3),
        },
    }
    _GPU_SYM_BACKEND_CACHE[dev_idx] = info
    return info


def gpu_kernel_summary() -> dict:
    if torch is None or not torch.cuda.is_available():
        return {"available": False}
    return detect_gpu_sym_backend()


def gpu_sym_commuting_product(a, b, out=None):
    """Single-triangle symmetric commuting product C = A @ B on GPU (1.0 * N^3 leading flops)."""
    n = a.shape[0]
    if out is None:
        c = _alloc_colmajor_sym(n, a.device)
    else:
        if out.data_ptr() == a.data_ptr() or out.data_ptr() == b.data_ptr():
            raise ValueError("out must not alias a or b in gpu_sym_commuting_product")
        c = out
    info = detect_gpu_sym_backend(a.device)
    if info.get("use_syrkx", False):
        _raw_cublas_syrkx(a, b, c)
        return _gpu_mirror_upper(c)
    if info.get("cublas_lib") is not None:
        _gpu_recursive_upper_gemm(a, b, c, 0, n, leaf=512)
        return _gpu_mirror_upper(c)
    c.copy_(a @ b)
    return c


def _gpu_sym_right_matmul(sym_colmajor, rhs):
    """Multiply symmetric Column-Major (nr, nr) matrix by (nr, nc) rhs with zero layout copies."""
    if _is_colmajor_sq(sym_colmajor) and rhs.is_contiguous():
        # sym_colmajor.T is a zero-copy C-contiguous Row-Major view of the exact same symmetric matrix!
        return torch.mm(sym_colmajor.T, rhs)
    return sym_colmajor @ rhs


def _gpu_poly_apply_fullgemm(Y_gpu, M: float, program: dict):
    """Legacy full-GEMM GPU polynomial evaluator (kept for before/after ablation verification)."""
    if Y_gpu.shape[0] > Y_gpu.shape[1]:
        return _gpu_poly_apply_fullgemm(Y_gpu.T, M, program).T
    kind = program.get("kind", "circuit_storage")
    scale2 = 2.0 / (M * M)
    if kind == "const":
        return float(program["power"][0]) * Y_gpu
    if kind == "affine":
        a0, a1 = program["power"]
        t = _gpu_add_diag(scale2 * (Y_gpu @ Y_gpu.T), -1.0)
        return _gpu_add_diag(a1 * t, a0) @ Y_gpu
    if kind == "square":
        c0, c1, c2 = program["power"]
        h = float(program.get("shift", 0.0))
        t = _gpu_add_diag(scale2 * (Y_gpu @ Y_gpu.T), h - 1.0)
        t2 = t @ t
        return _gpu_add_diag(c1 * t + c2 * t2, c0) @ Y_gpu
    if kind == "quartic":
        c = program["power"]
        h = float(program.get("shift", 0.0))
        t = _gpu_add_diag(scale2 * (Y_gpu @ Y_gpu.T), h - 1.0)
        t2 = t @ t
        z2 = c[4] * (t2 @ t2) if abs(c[3]) <= 1e-12 else t2 @ (c[3] * t + c[4] * t2)
        return _gpu_add_diag(c[1] * t + c[2] * t2 + z2, c[0]) @ Y_gpu
    if kind in ("SSM8", "SSMM12", "SSMM16", "quotient"):
        t = _gpu_add_diag(scale2 * (Y_gpu @ Y_gpu.T), float(program.get("shift", 0.0)) - 1.0)
        y2 = t @ t
        y4 = y2 @ y2
        r, l_f, m_f, n_f = program["factors"]
        b0, b1, b2, b4 = program["readout8"]
        q = _gpu_add_diag((y4 + r * y2 + m_f * t) @ (y4 + l_f * y2 + n_f * t) + b1 * t + b2 * y2 + b4 * y4, b0)
        if kind == "SSM8":
            gain = float(program["leading"]) * q
        elif kind == "SSMM12":
            z = float(program["divisor_linear"])
            a0, b_c, c_c = program["remainder"]
            gain = float(program["leading"]) * _gpu_add_diag(q @ (y4 + z * t) + b_c * t + c_c * y2, a0)
        elif kind == "quotient":
            a0, b_c, c_c, e_c, w_q, u_q, j_q, k_q, z_q = program["weights"]
            gain = _gpu_add_diag(q @ (u_q * t + j_q * y2 + k_q * y4 + z_q * q) + w_q * q + b_c * t + c_c * y2 + e_c * y4, a0)
        else:
            d4, d2, d1 = program["delta"]
            d_mat = d4 * y4 + d2 * y2 + d1 * t
            a0, b_c, c_c, e_c, wm, wt = program["readout"]
            gain = _gpu_add_diag(wt * ((q - d_mat) @ (q + d_mat)) + wm * q + b_c * t + c_c * y2 + e_c * y4, a0)
        return gain @ Y_gpu
    raise ValueError(f"Unsupported GPU program kind: {kind}")


def gpu_poly_apply(Y_gpu, M: float, program: dict, single_triangle: bool = True):
    """Evaluate m-product polynomial denoiser in torch.float64 on CUDA using single-triangle DSYRK/DSYRKX."""
    if not single_triangle:
        return _gpu_poly_apply_fullgemm(Y_gpu, M, program)
    if Y_gpu.shape[0] > Y_gpu.shape[1]:
        return gpu_poly_apply(Y_gpu.T, M, program, single_triangle=True).T

    kind = program.get("kind", "circuit_storage")
    scale2 = 2.0 / (M * M)

    if kind == "const":
        return float(program["power"][0]) * Y_gpu
    if kind == "affine":
        a0, a1 = program["power"]
        t = gpu_sym_syrk(Y_gpu, alpha=scale2, mirror=True, diag_shift=-1.0)
        gain = _gpu_lincomb3(float(a0), float(a1), t, 0.0, t, 0.0, t, out=t)
        return _gpu_sym_right_matmul(gain, Y_gpu)
    if kind == "square":
        c0, c1, c2 = program["power"]
        h = float(program.get("shift", 0.0))
        t = gpu_sym_syrk(Y_gpu, alpha=scale2, mirror=True, diag_shift=h - 1.0)
        t2 = gpu_sym_syrk(t, alpha=1.0, mirror=True)
        gain = _gpu_lincomb3(float(c0), float(c1), t, float(c2), t2, 0.0, t2, out=t2)
        return _gpu_sym_right_matmul(gain, Y_gpu)
    if kind == "quartic":
        c = program["power"]
        h = float(program.get("shift", 0.0))
        t = gpu_sym_syrk(Y_gpu, alpha=scale2, mirror=True, diag_shift=h - 1.0)
        t2 = gpu_sym_syrk(t, alpha=1.0, mirror=True)
        if abs(c[3]) <= 1e-12:
            z2 = gpu_sym_syrk(t2, alpha=float(c[4]), mirror=True)
        else:
            rhs = _gpu_lincomb3(0.0, float(c[3]), t, float(c[4]), t2, 0.0, t2)
            z2 = gpu_sym_commuting_product(t2, rhs)
        gain = _gpu_lincomb3(float(c[0]), float(c[1]), t, float(c[2]), t2, 1.0, z2, out=z2)
        return _gpu_sym_right_matmul(gain, Y_gpu)

    if kind in ("SSM8", "SSMM12", "SSMM16", "quotient"):
        t = gpu_sym_syrk(Y_gpu, alpha=scale2, mirror=True, diag_shift=float(program.get("shift", 0.0)) - 1.0)
        y2 = gpu_sym_syrk(t, alpha=1.0, mirror=True)
        y4 = gpu_sym_syrk(y2, alpha=1.0, mirror=True)
        r, l_f, m_f, n_f = program["factors"]
        b0, b1, b2, b4 = program["readout8"]
        f1 = _gpu_lincomb3(0.0, 1.0, y4, float(r), y2, float(m_f), t)
        f2 = _gpu_lincomb3(0.0, 1.0, y4, float(l_f), y2, float(n_f), t)
        q = gpu_sym_commuting_product(f1, f2)
        _gpu_lincomb5(float(b0), 1.0, q, float(b1), t, float(b2), y2, float(b4), y4, 0.0, y4, out=q)
        if kind == "SSM8":
            gain = _gpu_lincomb3(0.0, float(program["leading"]), q, 0.0, q, 0.0, q, out=f1)
        elif kind == "SSMM12":
            z = float(program["divisor_linear"])
            a0, b_c, c_c = program["remainder"]
            lead = float(program["leading"])
            _gpu_lincomb3(0.0, 1.0, y4, z, t, 0.0, t, out=f1)
            gpu_sym_commuting_product(q, f1, out=f2)
            gain = _gpu_lincomb3(lead * a0, lead, f2, lead * b_c, t, lead * c_c, y2, out=f1)
        elif kind == "quotient":
            a0, b_c, c_c, e_c, w_q, u_q, j_q, k_q, z_q = program["weights"]
            _gpu_lincomb5(0.0, u_q, t, j_q, y2, k_q, y4, z_q, q, 0.0, q, out=f1)
            gpu_sym_commuting_product(q, f1, out=f2)
            gain = _gpu_lincomb5(a0, 1.0, f2, w_q, q, b_c, t, c_c, y2, e_c, y4, out=f1)
        else:  # SSMM16
            d4, d2, d1 = program["delta"]
            a0, b_c, c_c, e_c, wm, wt = program["readout"]
            _gpu_lincomb5(0.0, 1.0, q, -d4, y4, -d2, y2, -d1, t, 0.0, t, out=f1)
            _gpu_lincomb5(0.0, 1.0, q, d4, y4, d2, y2, d1, t, 0.0, t, out=f2)
            z4 = gpu_sym_commuting_product(f1, f2)
            gain = _gpu_lincomb5(a0, wt, z4, wm, q, b_c, t, c_c, y2, e_c, y4, out=f1)
        return _gpu_sym_right_matmul(gain, Y_gpu)

    mode = program.get("mode", "standard")
    if mode == "standard" and program.get("degree") in (8, 12, 16):
        t = gpu_sym_syrk(Y_gpu, alpha=scale2, mirror=True, diag_shift=float(program["shift"]) - 1.0)
        y2 = gpu_sym_syrk(t, alpha=1.0, mirror=True)
        y4 = gpu_sym_syrk(y2, alpha=1.0, mirror=True)
        r, l_f, m_f, n_f = program["factors"]
        b0, b1, b2, b4 = program["readout8"]
        f1 = _gpu_lincomb3(0.0, 1.0, y4, float(r), y2, float(m_f), t)
        f2 = _gpu_lincomb3(0.0, 1.0, y4, float(l_f), y2, float(n_f), t)
        q = gpu_sym_commuting_product(f1, f2)
        _gpu_lincomb5(float(b0), 1.0, q, float(b1), t, float(b2), y2, float(b4), y4, 0.0, y4, out=q)
        deg = program["degree"]
        if deg == 8:
            gain = _gpu_lincomb3(0.0, float(program["leading"]), q, 0.0, q, 0.0, q, out=f1)
        elif deg == 12:
            a0, a1, a2 = program["remainder"]
            lead = float(program["leading"])
            _gpu_lincomb3(0.0, 1.0, y4, float(program["cubic_root"]), t, 0.0, t, out=f1)
            gpu_sym_commuting_product(f1, q, out=f2)
            gain = _gpu_lincomb3(lead * a0, lead, f2, lead * a1, t, lead * a2, y2, out=f1)
        else:
            s_d, t_d, u_d = program["delta"]
            a0, a1, a2, a4 = program["affine"]
            lead = float(program["leading"])
            _gpu_lincomb5(0.0, 1.0, q, -s_d, y4, -t_d, y2, -u_d, t, 0.0, t, out=f1)
            _gpu_lincomb5(0.0, 1.0, q, s_d, y4, t_d, y2, u_d, t, 0.0, t, out=f2)
            z4 = gpu_sym_commuting_product(f1, f2)
            gain = _gpu_lincomb5(a0, lead, z4, lead * (s_d * s_d), q, a1, t, a2, y2, a4, y4, out=f1)
        return _gpu_sym_right_matmul(gain, Y_gpu)

    raise ValueError(f"Unsupported GPU program kind: {program}")


def _gpu_interp_1d(x, xp, fp):
    idx = torch.searchsorted(xp, x).clamp(1, len(xp) - 1)
    x0, x1 = xp[idx - 1], xp[idx]
    f0, f1 = fp[idx - 1], fp[idx]
    w = ((x - x0) / (x1 - x0).clamp_min(1e-30)).clamp(0.0, 1.0)
    return f0 + w * (f1 - f0)


def gpu_evd_apply(Y_gpu, knots_gpu, vals_gpu, symmetric: bool = True, single_triangle: bool = True):
    """
    Gram eigendecomposition on GPU aligned to single-triangle symmetric BLAS/cuSOLVER:
      1) Single-triangle cublasDsyrk_v2 forms upper triangle of Column-Major G = Y Y^T (no mirror needed);
      2) cuSOLVER DSYEVD (torch.linalg.eigh(..., UPLO='U')) diagonalizes G from its upper triangle;
      3) If symmetric=True (EVD SYRK), single-triangle cublasDsyrk_v2 + mirror forms H = W W^T, then H @ Y;
         if symmetric=False (EVD 2-GEMM), (U * gain) @ (U^T @ Y).
    """
    if Y_gpu.shape[0] > Y_gpu.shape[1]:
        return gpu_evd_apply(Y_gpu.T, knots_gpu, vals_gpu, symmetric=symmetric, single_triangle=single_triangle).T
    if not single_triangle:
        g_mat = Y_gpu @ Y_gpu.T
        w, u_mat = torch.linalg.eigh(g_mat)
        s = torch.sqrt(torch.clamp_min(w, 0.0))
        f_s = _gpu_interp_1d(s, knots_gpu, vals_gpu)
        gain = f_s / torch.clamp_min(s, 1e-300)
        if symmetric:
            w_fac = u_mat * torch.sqrt(torch.clamp_min(gain, 0.0)).unsqueeze(0)
            return (w_fac @ w_fac.T) @ Y_gpu
        return (u_mat * gain.unsqueeze(0)) @ (u_mat.T @ Y_gpu)

    g_upper = gpu_sym_syrk(Y_gpu, alpha=1.0, mirror=False)
    w, u_mat = torch.linalg.eigh(g_upper, UPLO="U")
    s = torch.sqrt(torch.clamp_min(w, 0.0))
    f_s = _gpu_interp_1d(s, knots_gpu, vals_gpu)
    gain = f_s / torch.clamp_min(s, 1e-300)
    if symmetric:
        w_fac = u_mat * torch.sqrt(torch.clamp_min(gain, 0.0)).unsqueeze(0)
        h_mat = gpu_sym_syrk(w_fac, alpha=1.0, mirror=True)
        return _gpu_sym_right_matmul(h_mat, Y_gpu)
    return (u_mat * gain.unsqueeze(0)) @ (u_mat.T @ Y_gpu)


def gpu_gesvd_apply(Y_gpu, knots_gpu, vals_gpu):
    u_mat, s, vh_mat = torch.linalg.svd(Y_gpu, full_matrices=False, driver="gesvd")
    f_s = _gpu_interp_1d(s, knots_gpu, vals_gpu)
    return (u_mat * f_s.unsqueeze(0)) @ vh_mat


def gpu_rsvd64_apply(Y_gpu, knots_gpu, vals_gpu, omega_gpu):
    q_mat, _ = torch.linalg.qr(Y_gpu @ omega_gpu, mode="reduced")
    for _ in range(2):
        w_mat, _ = torch.linalg.qr(Y_gpu.T @ q_mat, mode="reduced")
        q_mat, _ = torch.linalg.qr(Y_gpu @ w_mat, mode="reduced")
    u_sub, s_sub, vh_sub = torch.linalg.svd(q_mat.T @ Y_gpu, full_matrices=False, driver="gesvd")
    f_vals = _gpu_interp_1d(s_sub[:64], knots_gpu, vals_gpu)
    return ((q_mat @ u_sub[:, :64]) * f_vals.unsqueeze(0)) @ vh_sub[:64]
