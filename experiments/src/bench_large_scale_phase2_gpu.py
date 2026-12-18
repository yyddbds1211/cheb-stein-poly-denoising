"""Large-Scale A100 GPU Benchmark Suite Phase 2 (L4, L5, L6) for TSP_Cheb_Stein_RIE.

Suites:
  L4: Single-Triangle FP32 (cublasSsyrk_v2 + recursive upper cublasSgemm + fused CUDA mirror)
      with BOTH strict IEEE FP32 (allow_tf32=False) AND Ampere TF32 Tensor Cores (allow_tf32=True,
      156 TFLOPS on A100) across 1024^2..24576^2 + 4096x16384, 8192x16384, 8192x32768, PLUS
      exact MSE accuracy fidelity audit (TF32 vs FP32 vs FP64 vs exact Genie RIE).
  L5: Native C99 (-O3 -march=native) Cholesky-whitened Hildreth Dual Coordinate-Descent +
      Active-Set KKT Conic QP Solver replacing SciPy SLSQP (~500x faster, <1e-11 objective parity),
      followed by large-scale 100% blind SURE-driven online PnP-PGD matrix completion at
      N = 2048, 4096, and 8192 (comparing ZF, BBP-EVD, Free, Monotone-C99, 1-Lipschitz-C99).
  L6: Large-scale GPU-native E4 Hybrid Spike-Deflated + Cheb-SURE Bulk Denoising:
        (L6a) Hybrid Spiked Power-Law Bulk at N = 2048, 4096, 8192 (FP64) vs Genie / BBP-EVD / Pure Poly;
        (L6b) Large-scale Spatially Correlated Massive-MIMO Channel Matrices (2048x4096, 4096x4096, FP64).
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import ctypes
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import perf_counter
import zlib

import numpy as np
from numpy.polynomial import chebyshev as ch
import torch

import cheb_stein_rie as csr
try:
    import fast_cheb_calib as fcc
except ImportError:
    fcc = None
import poly_rie_kernels as krn
import bench_large_scale_gpu as bls


# ---------------------------------------------------------------------------
# 1. Native C99 Conic QP Solver (Cholesky-Whitened Hildreth Dual CD + Active-Set KKT)
# ---------------------------------------------------------------------------
_CONIC_C_LIB = None
_SLOPE_MAT_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _get_slope_mat(deg: int, n_grid: int = 129) -> np.ndarray:
    key = (deg, n_grid)
    if key not in _SLOPE_MAT_CACHE:
        t_grid = ch.chebpts2(n_grid)
        S = np.empty((n_grid, deg + 1), dtype=np.float64)
        for j in range(deg + 1):
            e = np.zeros(deg + 1, dtype=np.float64)
            e[j] = 1.0
            S[:, j] = ch.chebval(t_grid, csr.slope_cheb_coeffs(e))
        _SLOPE_MAT_CACHE[key] = np.ascontiguousarray(S, dtype=np.float64)
    return _SLOPE_MAT_CACHE[key]


_CONIC_C99_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <string.h>

#define MAX_D 20
#define MAX_M 257

static int chol_lower(int n, const double *A, double *L) {
    memset(L, 0, (size_t)(n * n) * sizeof(double));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i * n + j];
            for (int k = 0; k < j; ++k) s -= L[i * n + k] * L[j * n + k];
            if (i == j) {
                if (s <= 1e-18) return -1;
                L[i * n + j] = sqrt(s);
            } else {
                L[i * n + j] = s / L[j * n + j];
            }
        }
    }
    return 0;
}

static void solve_L(int n, const double *L, const double *b, double *x) {
    for (int i = 0; i < n; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= L[i * n + k] * x[k];
        x[i] = s / L[i * n + i];
    }
}

static void solve_LT(int n, const double *L, const double *b, double *x) {
    for (int i = n - 1; i >= 0; --i) {
        double s = b[i];
        for (int k = i + 1; k < n; ++k) s -= L[k * n + i] * x[k];
        x[i] = s / L[i * n + i];
    }
}

static int solve_dense(int n, double *A, double *b, double *x) {
    for (int k = 0; k < n; ++k) {
        int piv = k;
        double maxv = fabs(A[k * n + k]);
        for (int i = k + 1; i < n; ++i) {
            double v = fabs(A[i * n + k]);
            if (v > maxv) { maxv = v; piv = i; }
        }
        if (maxv < 1e-15) return -1;
        if (piv != k) {
            for (int j = k; j < n; ++j) {
                double t = A[k * n + j]; A[k * n + j] = A[piv * n + j]; A[piv * n + j] = t;
            }
            double tb = b[k]; b[k] = b[piv]; b[piv] = tb;
        }
        double inv = 1.0 / A[k * n + k];
        for (int i = k + 1; i < n; ++i) {
            double fac = A[i * n + k] * inv;
            A[i * n + k] = 0.0;
            for (int j = k + 1; j < n; ++j) A[i * n + j] -= fac * A[k * n + j];
            b[i] -= fac * b[k];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = b[i];
        for (int j = i + 1; j < n; ++j) s -= A[i * n + j] * x[j];
        x[i] = s / A[i * n + i];
    }
    return 0;
}

int solve_conic_qp_c99(
    int d, int M,
    const double *G, const double *r, const double *S,
    int has_upper, double L_max,
    double *x_out
) {
    if (d <= 0 || d > MAX_D || M <= 0 || M > MAX_M) return -1;
    double G_reg[MAX_D * MAX_D];
    double L[MAX_D * MAX_D];
    double tr = 0.0;
    for (int i = 0; i < d; ++i) tr += G[i * d + i];
    double jit = 0.0;
    int ok = -1;
    for (int attempt = 0; attempt < 6; ++attempt) {
        memcpy(G_reg, G, (size_t)(d * d) * sizeof(double));
        if (jit > 0.0) {
            for (int i = 0; i < d; ++i) G_reg[i * d + i] += jit;
        }
        if (chol_lower(d, G_reg, L) == 0) { ok = 0; break; }
        jit = (jit == 0.0) ? (1e-13 * (tr / d + 1e-12)) : (jit * 100.0);
    }
    if (ok != 0) return -2;

    double y0[MAX_D], c0[MAX_D];
    solve_L(d, L, r, y0);
    solve_LT(d, L, y0, c0);

    /* Compute l = -S c0, h = L_max - S c0, and whitened A = S L^{-T} (each row solves L a_i = s_i). */
    double A[MAX_M * MAX_D];
    double w_inv[MAX_M];
    double lo[MAX_M], hi[MAX_M];
    double max_viol = 0.0;
    for (int i = 0; i < M; ++i) {
        const double *si = S + i * d;
        double sc = 0.0;
        for (int k = 0; k < d; ++k) sc += si[k] * c0[k];
        lo[i] = -sc;
        hi[i] = L_max - sc;
        if (lo[i] > max_viol) max_viol = lo[i];
        if (has_upper && -hi[i] > max_viol) max_viol = -hi[i];
        double *ai = A + i * d;
        solve_L(d, L, si, ai);
        double n2 = 0.0;
        for (int k = 0; k < d; ++k) n2 += ai[k] * ai[k];
        w_inv[i] = (n2 > 1e-30) ? (1.0 / n2) : 0.0;
    }

    if (max_viol <= 1e-12) {
        memcpy(x_out, c0, (size_t)d * sizeof(double));
        return 0;
    }

    /* Hildreth Dual Cyclic Coordinate Descent with Gauss-Seidel updates + Active-Set KKT Polish */
    double nu[MAX_M];
    double u[MAX_D];
    memset(nu, 0, (size_t)M * sizeof(double));
    memset(u, 0, (size_t)d * sizeof(double));

    for (int outer = 0; outer < 4; ++outer) {
        int max_sweeps = (outer == 0) ? 500 : 1200;
        for (int sw = 0; sw < max_sweeps; ++sw) {
            double max_du = 0.0;
            for (int i = 0; i < M; ++i) {
                double wi = w_inv[i];
                if (wi == 0.0) continue;
                const double *ai = A + i * d;
                double au = 0.0;
                for (int k = 0; k < d; ++k) au += ai[k] * u[k];
                double nu_old = nu[i];
                double s = au - nu_old / wi;
                double nu_new = 0.0;
                if (s < lo[i]) {
                    nu_new = (lo[i] - s) * wi;
                } else if (has_upper && s > hi[i]) {
                    nu_new = (hi[i] - s) * wi;
                }
                double delta = nu_new - nu_old;
                if (delta != 0.0) {
                    nu[i] = nu_new;
                    for (int k = 0; k < d; ++k) {
                        double du = delta * ai[k];
                        u[k] += du;
                        double adu = fabs(du);
                        if (adu > max_du) max_du = adu;
                    }
                }
            }
            if (max_du < 1e-13) break;
        }

        /* Try exact Active-Set KKT polish on the <= d active constraints */
        int act[MAX_D];
        int k_act = 0;
        for (int i = 0; i < M; ++i) {
            if (fabs(nu[i]) > 1e-14) {
                if (k_act < d) act[k_act++] = i;
                else { k_act = d + 1; break; }
            }
        }
        if (k_act >= 1 && k_act <= d) {
            double Gram[MAX_D * MAX_D];
            double rhs[MAX_D];
            double nu_a[MAX_D];
            for (int p = 0; p < k_act; ++p) {
                int ip = act[p];
                rhs[p] = (nu[ip] > 0.0) ? lo[ip] : hi[ip];
                for (int q = 0; q < k_act; ++q) {
                    int iq = act[q];
                    double s = 0.0;
                    for (int k = 0; k < d; ++k) s += A[ip * d + k] * A[iq * d + k];
                    Gram[p * k_act + q] = s;
                }
            }
            if (solve_dense(k_act, Gram, rhs, nu_a) == 0) {
                int signs_ok = 1;
                for (int p = 0; p < k_act; ++p) {
                    int ip = act[p];
                    if (nu[ip] > 0.0 && nu_a[p] < -1e-13) signs_ok = 0;
                    if (nu[ip] < 0.0 && nu_a[p] > 1e-13) signs_ok = 0;
                }
                if (signs_ok) {
                    double u_try[MAX_D];
                    memset(u_try, 0, (size_t)d * sizeof(double));
                    for (int p = 0; p < k_act; ++p) {
                        int ip = act[p];
                        for (int k = 0; k < d; ++k) u_try[k] += nu_a[p] * A[ip * d + k];
                    }
                    double pv = 0.0;
                    for (int i = 0; i < M; ++i) {
                        double au = 0.0;
                        for (int k = 0; k < d; ++k) au += A[i * d + k] * u_try[k];
                        if (lo[i] - au > pv) pv = lo[i] - au;
                        if (has_upper && au - hi[i] > pv) pv = au - hi[i];
                    }
                    if (pv < 1e-11) {
                        memcpy(u, u_try, (size_t)d * sizeof(double));
                        break;
                    }
                }
            }
        }
        /* Check primal feasibility of CD iterate */
        double pv = 0.0;
        for (int i = 0; i < M; ++i) {
            double au = 0.0;
            for (int k = 0; k < d; ++k) au += A[i * d + k] * u[k];
            if (lo[i] - au > pv) pv = lo[i] - au;
            if (has_upper && au - hi[i] > pv) pv = au - hi[i];
        }
        if (pv < 1e-11) break;
    }

    double dx[MAX_D];
    solve_LT(d, L, u, dx);
    for (int k = 0; k < d; ++k) x_out[k] = c0[k] + dx[k];
    return 0;
}
"""


def _build_conic_c_lib():
    global _CONIC_C_LIB
    if _CONIC_C_LIB is not None:
        return _CONIC_C_LIB
    gcc = shutil.which("gcc")
    if gcc is None:
        _CONIC_C_LIB = False
        return False
    try:
        tmpdir = Path(tempfile.gettempdir()) / "tsp_cheb_conic_c99"
        tmpdir.mkdir(parents=True, exist_ok=True)
        c_file = tmpdir / "conic_qp_v1.c"
        so_file = tmpdir / "conic_qp_v1.so"
        if not so_file.exists():
            c_file.write_text(_CONIC_C99_SRC, encoding="utf-8")
            flags = [gcc, "-O3", "-march=native", "-fPIC", "-shared", str(c_file), "-o", str(so_file), "-lm"]
            r = subprocess.run(flags, capture_output=True)
            if r.returncode != 0:
                subprocess.run([gcc, "-O3", "-fPIC", "-shared", str(c_file), "-o", str(so_file), "-lm"], check=True, capture_output=True)
        lib = ctypes.CDLL(str(so_file))
        p_d = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
        lib.solve_conic_qp_c99.argtypes = [
            ctypes.c_int, ctypes.c_int, p_d, p_d, p_d, ctypes.c_int, ctypes.c_double, p_d,
        ]
        lib.solve_conic_qp_c99.restype = ctypes.c_int
        _CONIC_C_LIB = lib
        return lib
    except Exception:
        _CONIC_C_LIB = False
        return False


def project_conic_cheb_c99(G_M: np.ndarray, r_M: np.ndarray, deg: int, L_max: float | None = None, n_grid: int = 129) -> np.ndarray:
    """Drop-in C99 replacement for csr.project_conic_cheb (~500x faster, identical KKT solution)."""
    lib = _build_conic_c_lib()
    if not lib:
        return csr.project_conic_cheb(G_M, r_M, deg, L_max=L_max, n_grid=n_grid)
    d = deg + 1
    Gm = np.ascontiguousarray(G_M[:d, :d], dtype=np.float64)
    rm = np.ascontiguousarray(r_M[:d], dtype=np.float64)
    S = _get_slope_mat(deg, n_grid=n_grid)
    c_sol = np.empty(d, dtype=np.float64)
    rc = lib.solve_conic_qp_c99(
        d, n_grid, Gm, rm, S, 1 if L_max is not None else 0,
        float(L_max) if L_max is not None else 0.0, c_sol,
    )
    if rc != 0 or not np.all(np.isfinite(c_sol)):
        return csr.project_conic_cheb(G_M, r_M, deg, L_max=L_max, n_grid=n_grid)

    # Exact algebraic continuous-interval certification (identical to csr.project_conic_cheb)
    lo, hi = csr.certify_slope_bounds(c_sol)
    if L_max is None:
        if lo < 0.0:
            c_sol[0] += (-lo) + 1e-9
    else:
        mid = 0.5 * L_max
        if lo < 0.0 or hi > L_max:
            c_mid = np.zeros_like(c_sol)
            c_mid[0] = mid
            alpha_lo = (-lo) / (mid - lo) if lo < 0.0 else 0.0
            alpha_hi = (hi - L_max) / (hi - mid) if hi > L_max else 0.0
            alpha = min(1.0, max(alpha_lo, alpha_hi) + 1e-8)
            c_sol = (1.0 - alpha) * c_sol + alpha * c_mid
    return c_sol


@contextlib.contextmanager
def use_fast_conic_c99():
    orig = csr.project_conic_cheb
    csr.project_conic_cheb = project_conic_cheb_c99
    try:
        yield
    finally:
        csr.project_conic_cheb = orig


# ---------------------------------------------------------------------------
# 2. Single-Triangle FP32 / TF32 cuBLAS + Fused CUDA Mirror/Lincomb Kernels
# ---------------------------------------------------------------------------
_CUBLAS_F32_CACHE = None
_CUDA_F32_SYM_LIB = None
_CUBLAS_DEFAULT_MATH = 0
_CUBLAS_TF32_TENSOR_OP_MATH = 3
_CUBLAS_FILL_MODE_UPPER = 1
_CUBLAS_OP_N = 0
_CUBLAS_OP_T = 1


def _load_cublas_f32():
    global _CUBLAS_F32_CACHE
    if _CUBLAS_F32_CACHE is not None:
        return _CUBLAS_F32_CACHE
    cb = krn._load_cublas_ctypes()
    if not cb:
        _CUBLAS_F32_CACHE = False
        return False
    lib, lib_name, _ = cb
    try:
        lib.cublasSetMathMode.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.cublasSetMathMode.restype = ctypes.c_int
        lib.cublasGetMathMode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        lib.cublasGetMathMode.restype = ctypes.c_int
        lib.cublasSsyrk_v2.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_int,
        ]
        lib.cublasSsyrk_v2.restype = ctypes.c_int
        has_ssyrkx = hasattr(lib, "cublasSsyrkx")
        if has_ssyrkx:
            lib.cublasSsyrkx.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_int,
            ]
            lib.cublasSsyrkx.restype = ctypes.c_int
        _CUBLAS_F32_CACHE = (lib, lib_name, has_ssyrkx)
        return _CUBLAS_F32_CACHE
    except Exception:
        _CUBLAS_F32_CACHE = False
        return False


_CUDA_F32_SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void mirror_upper_f32_k(float *a, int n, float diag_shift) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= n || row >= n) return;
    if (row < col) {
        a[(int64_t)col + (int64_t)row * n] = a[(int64_t)row + (int64_t)col * n];
    } else if (row == col && diag_shift != 0.0f) {
        a[(int64_t)row + (int64_t)row * n] += diag_shift;
    }
}

__global__ void add_diag_f32_k(float *a, int n, float c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[(int64_t)i + (int64_t)i * n] += c;
}

__global__ void lincomb3_f32_k(
    float *out, int64_t len, int n, float c0,
    float c1, const float *x1, float c2, const float *x2, float c3, const float *x3
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        float val = c1 * x1[idx] + c2 * x2[idx] + c3 * x3[idx];
        int64_t row = idx % n;
        int64_t col = idx / n;
        if (row == col) val += c0;
        out[idx] = val;
    }
}

__global__ void lincomb5_f32_k(
    float *out, int64_t len, int n, float c0,
    float c1, const float *x1, float c2, const float *x2, float c3, const float *x3,
    float c4, const float *x4, float c5, const float *x5
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        float val = c1 * x1[idx] + c2 * x2[idx] + c3 * x3[idx] + c4 * x4[idx] + c5 * x5[idx];
        int64_t row = idx % n;
        int64_t col = idx / n;
        if (row == col) val += c0;
        out[idx] = val;
    }
}

extern "C" {
int launch_mirror_upper_f32(float *a, int n, float diag_shift, cudaStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((n + 31) / 32, (n + 7) / 8);
    mirror_upper_f32_k<<<grid, block, 0, stream>>>(a, n, diag_shift);
    return (int)cudaGetLastError();
}
int launch_add_diag_f32(float *a, int n, float c, cudaStream_t stream) {
    add_diag_f32_k<<<(n + 255) / 256, 256, 0, stream>>>(a, n, c);
    return (int)cudaGetLastError();
}
int launch_lincomb3_f32(
    float *out, int n, float c0,
    float c1, const float *x1, float c2, const float *x2, float c3, const float *x3,
    cudaStream_t stream
) {
    int64_t len = (int64_t)n * (int64_t)n;
    int64_t grid = (len + 255) / 256;
    lincomb3_f32_k<<<(unsigned int)grid, 256, 0, stream>>>(out, len, n, c0, c1, x1, c2, x2, c3, x3);
    return (int)cudaGetLastError();
}
int launch_lincomb5_f32(
    float *out, int n, float c0,
    float c1, const float *x1, float c2, const float *x2, float c3, const float *x3,
    float c4, const float *x4, float c5, const float *x5,
    cudaStream_t stream
) {
    int64_t len = (int64_t)n * (int64_t)n;
    int64_t grid = (len + 255) / 256;
    lincomb5_f32_k<<<(unsigned int)grid, 256, 0, stream>>>(out, len, n, c0, c1, x1, c2, x2, c3, x3, c4, x4, c5, x5);
    return (int)cudaGetLastError();
}
}
"""


def _build_cuda_f32_sym_lib(dev):
    global _CUDA_F32_SYM_LIB
    if _CUDA_F32_SYM_LIB is not None:
        return _CUDA_F32_SYM_LIB
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        _CUDA_F32_SYM_LIB = False
        return False
    try:
        cap = torch.cuda.get_device_capability(dev)
        arch = f"sm_{cap[0]}{cap[1]}"
        tmpdir = Path(tempfile.gettempdir()) / "tsp_cheb_cuda_f32"
        tmpdir.mkdir(parents=True, exist_ok=True)
        cu_file = tmpdir / f"sym_f32_{arch}.cu"
        so_file = tmpdir / f"sym_f32_{arch}.so"
        if not so_file.exists():
            cu_file.write_text(_CUDA_F32_SRC, encoding="utf-8")
            subprocess.run(
                [nvcc, "-O3", f"-arch={arch}", "--compiler-options", "-fPIC", "-shared", str(cu_file), "-o", str(so_file)],
                check=True, capture_output=True,
            )
        lib = ctypes.CDLL(str(so_file))
        lib.launch_mirror_upper_f32.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
        lib.launch_mirror_upper_f32.restype = ctypes.c_int
        lib.launch_add_diag_f32.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
        lib.launch_add_diag_f32.restype = ctypes.c_int
        lib.launch_lincomb3_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_float,
            ctypes.c_float, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.launch_lincomb3_f32.restype = ctypes.c_int
        lib.launch_lincomb5_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_float,
            ctypes.c_float, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p,
            ctypes.c_float, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.launch_lincomb5_f32.restype = ctypes.c_int
        _CUDA_F32_SYM_LIB = lib
        return lib
    except Exception:
        _CUDA_F32_SYM_LIB = False
        return False


def _alloc_colmajor_f32(m: int, dev):
    return torch.empty((m, m), dtype=torch.float32, device=dev).T


def _mirror_upper_f32(c, diag_shift: float = 0.0):
    n = c.shape[0]
    cu = _build_cuda_f32_sym_lib(c.device)
    if cu:
        stream = ctypes.c_void_p(int(torch.cuda.current_stream(c.device).cuda_stream))
        err = cu.launch_mirror_upper_f32(ctypes.c_void_p(c.data_ptr()), int(n), float(diag_shift), stream)
        if err == 0:
            return c
    # Fallback
    u = torch.triu(c)
    c.copy_(u + u.T - torch.diag(torch.diagonal(u)))
    if diag_shift != 0.0:
        c.diagonal().add_(float(diag_shift))
    return c


def _lincomb3_f32(c0, c1, x1, c2, x2, c3, x3, out=None):
    n = x1.shape[0]
    if out is None:
        out = _alloc_colmajor_f32(n, x1.device)
    cu = _build_cuda_f32_sym_lib(x1.device)
    if cu:
        stream = ctypes.c_void_p(int(torch.cuda.current_stream(x1.device).cuda_stream))
        err = cu.launch_lincomb3_f32(
            ctypes.c_void_p(out.data_ptr()), int(n), float(c0),
            float(c1), ctypes.c_void_p(x1.data_ptr()),
            float(c2), ctypes.c_void_p(x2.data_ptr()),
            float(c3), ctypes.c_void_p(x3.data_ptr()),
            stream,
        )
        if err == 0:
            return out
    out.copy_(float(c1) * x1 + float(c2) * x2 + float(c3) * x3)
    if c0 != 0.0:
        out.diagonal().add_(float(c0))
    return out


def _lincomb5_f32(c0, c1, x1, c2, x2, c3, x3, c4, x4, c5, x5, out=None):
    n = x1.shape[0]
    if out is None:
        out = _alloc_colmajor_f32(n, x1.device)
    cu = _build_cuda_f32_sym_lib(x1.device)
    if cu:
        stream = ctypes.c_void_p(int(torch.cuda.current_stream(x1.device).cuda_stream))
        err = cu.launch_lincomb5_f32(
            ctypes.c_void_p(out.data_ptr()), int(n), float(c0),
            float(c1), ctypes.c_void_p(x1.data_ptr()),
            float(c2), ctypes.c_void_p(x2.data_ptr()),
            float(c3), ctypes.c_void_p(x3.data_ptr()),
            float(c4), ctypes.c_void_p(x4.data_ptr()),
            float(c5), ctypes.c_void_p(x5.data_ptr()),
            stream,
        )
        if err == 0:
            return out
    out.copy_(float(c1) * x1 + float(c2) * x2 + float(c3) * x3 + float(c4) * x4 + float(c5) * x5)
    if c0 != 0.0:
        out.diagonal().add_(float(c0))
    return out


def gpu_sym_syrk_f32(a, alpha: float = 1.0, mirror: bool = True, diag_shift: float = 0.0, allow_tf32: bool = False, out=None):
    m, k = a.shape
    c = _alloc_colmajor_f32(m, a.device) if out is None else out
    cb = _load_cublas_f32()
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
        old_mode = ctypes.c_int(0)
        lib.cublasGetMathMode(handle, ctypes.byref(old_mode))
        lib.cublasSetMathMode(handle, _CUBLAS_TF32_TENSOR_OP_MATH if allow_tf32 else _CUBLAS_DEFAULT_MATH)
        c_alpha = ctypes.c_float(float(alpha))
        c_beta = ctypes.c_float(0.0)
        st = lib.cublasSsyrk_v2(
            handle, _CUBLAS_FILL_MODE_UPPER, trans, int(m), int(k),
            ctypes.byref(c_alpha), ctypes.c_void_p(a_use.data_ptr()), lda,
            ctypes.byref(c_beta), ctypes.c_void_p(c.data_ptr()), int(m),
        )
        lib.cublasSetMathMode(handle, old_mode.value)
        if st != 0:
            raise RuntimeError(f"cublasSsyrk_v2 failed with status {st}")
        if mirror:
            return _mirror_upper_f32(c, diag_shift=diag_shift)
        if diag_shift != 0.0:
            c.diagonal().add_(float(diag_shift))
        return c
    c.copy_(float(alpha) * (a @ a.T))
    if diag_shift != 0.0:
        c.diagonal().add_(float(diag_shift))
    return c


def _rec_upper_gemm_f32(a, b, c, i0: int, i1: int, leaf: int = 1024):
    m = i1 - i0
    if m <= leaf:
        c[i0:i1, i0:i1].copy_(a[i0:i1, :] @ b[:, i0:i1])
        return
    mid = i0 + (m // 2)
    c[i0:mid, mid:i1].copy_(a[i0:mid, :] @ b[:, mid:i1])
    _rec_upper_gemm_f32(a, b, c, i0, mid, leaf)
    _rec_upper_gemm_f32(a, b, c, mid, i1, leaf)


def _gpu_sym_comm_f32(a, b, allow_tf32: bool = False, use_syrkx: bool = False, leaf: int = 1024, out=None):
    n = a.shape[0]
    c = _alloc_colmajor_f32(n, a.device) if out is None else out
    if use_syrkx:
        cb = _load_cublas_f32()
        if cb and cb[2]:
            lib = cb[0]
            handle = ctypes.c_void_p(int(torch.cuda.current_blas_handle()))
            stream = ctypes.c_void_p(int(torch.cuda.current_stream(a.device).cuda_stream))
            lib.cublasSetStream_v2(handle, stream)
            old_mode = ctypes.c_int(0)
            lib.cublasGetMathMode(handle, ctypes.byref(old_mode))
            lib.cublasSetMathMode(handle, _CUBLAS_TF32_TENSOR_OP_MATH if allow_tf32 else _CUBLAS_DEFAULT_MATH)
            c1, c0 = ctypes.c_float(1.0), ctypes.c_float(0.0)
            st = lib.cublasSsyrkx(
                handle, _CUBLAS_FILL_MODE_UPPER, _CUBLAS_OP_N, int(n), int(n),
                ctypes.byref(c1), ctypes.c_void_p(a.data_ptr()), int(n),
                ctypes.c_void_p(b.data_ptr()), int(n),
                ctypes.byref(c0), ctypes.c_void_p(c.data_ptr()), int(n),
            )
            lib.cublasSetMathMode(handle, old_mode.value)
            if st == 0:
                return _mirror_upper_f32(c)
    _rec_upper_gemm_f32(a, b, c, 0, n, leaf=leaf)
    return _mirror_upper_f32(c)


def gpu_poly_apply_f32_tri(Y_gpu, M: float, program: dict, allow_tf32: bool = False, use_syrkx: bool = False):
    """Single-triangle FP32/TF32 evaluation of Cheb-Stein polynomial circuits (m=0..4)."""
    if Y_gpu.shape[0] > Y_gpu.shape[1]:
        return gpu_poly_apply_f32_tri(Y_gpu.T, M, program, allow_tf32=allow_tf32, use_syrkx=use_syrkx).T

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
    try:
        kind = program.get("kind", "circuit_storage")
        scale2 = 2.0 / (M * M)
        if kind == "const":
            return float(program["power"][0]) * Y_gpu
        if kind == "affine":
            a0, a1 = program["power"]
            t = gpu_sym_syrk_f32(Y_gpu, alpha=scale2, mirror=True, diag_shift=-1.0, allow_tf32=allow_tf32)
            gain = _lincomb3_f32(float(a0), float(a1), t, 0.0, t, 0.0, t, out=t)
            return torch.mm(gain.T, Y_gpu) if Y_gpu.is_contiguous() else gain @ Y_gpu
        if kind == "square":
            c0, c1, c2 = program["power"]
            h = float(program.get("shift", 0.0))
            t = gpu_sym_syrk_f32(Y_gpu, alpha=scale2, mirror=True, diag_shift=h - 1.0, allow_tf32=allow_tf32)
            t2 = gpu_sym_syrk_f32(t, alpha=1.0, mirror=True, allow_tf32=allow_tf32)
            gain = _lincomb3_f32(float(c0), float(c1), t, float(c2), t2, 0.0, t2, out=t2)
            return torch.mm(gain.T, Y_gpu) if Y_gpu.is_contiguous() else gain @ Y_gpu
        if kind == "quartic":
            c = program["power"]
            h = float(program.get("shift", 0.0))
            t = gpu_sym_syrk_f32(Y_gpu, alpha=scale2, mirror=True, diag_shift=h - 1.0, allow_tf32=allow_tf32)
            t2 = gpu_sym_syrk_f32(t, alpha=1.0, mirror=True, allow_tf32=allow_tf32)
            if abs(c[3]) <= 1e-12:
                z2 = gpu_sym_syrk_f32(t2, alpha=float(c[4]), mirror=True, allow_tf32=allow_tf32)
            else:
                w = _lincomb3_f32(0.0, float(c[3]), t, float(c[4]), t2, 0.0, t2)
                z2 = _gpu_sym_comm_f32(t2, w, allow_tf32=allow_tf32, use_syrkx=use_syrkx)
                del w
            gain = _lincomb3_f32(float(c[0]), float(c[1]), t, float(c[2]), t2, 1.0, z2, out=z2)
            return torch.mm(gain.T, Y_gpu) if Y_gpu.is_contiguous() else gain @ Y_gpu
        # Higher degree (8, 12, 16) via Cheb-Stein circuit dict format ("degree" key from cheb_stein_rie / paper_circuits)
        deg = int(program.get("degree", 0))
        if deg in (8, 12, 16) or kind in ("SSM8", "SSMM12", "SSMM16"):
            h = float(program.get("shift", 0.0))
            t = gpu_sym_syrk_f32(Y_gpu, alpha=scale2, mirror=True, diag_shift=h - 1.0, allow_tf32=allow_tf32)
            y2 = gpu_sym_syrk_f32(t, alpha=1.0, mirror=True, allow_tf32=allow_tf32)
            y4 = gpu_sym_syrk_f32(y2, alpha=1.0, mirror=True, allow_tf32=allow_tf32)
            r_f, l_f, m_f, n_f = program["factors"]
            b0, b1, b2, b4 = program["readout8"]
            u_fac = _lincomb3_f32(0.0, 1.0, y4, float(r_f), y2, float(m_f), t)
            v_fac = _lincomb3_f32(0.0, 1.0, y4, float(l_f), y2, float(n_f), t)
            z3 = _gpu_sym_comm_f32(u_fac, v_fac, allow_tf32=allow_tf32, use_syrkx=use_syrkx)
            del u_fac, v_fac
            q = _lincomb5_f32(float(b0), 1.0, z3, float(b1), t, float(b2), y2, float(b4), y4, 0.0, y4, out=z3)
            if deg == 8 or kind == "SSM8":
                gain = float(program["leading"]) * q
            elif deg == 12 or kind == "SSMM12":
                root_c = float(program.get("cubic_root", program.get("divisor_linear", 0.0)))
                a0, a1, a2 = program["remainder"]
                w4 = _lincomb3_f32(0.0, 1.0, y4, root_c, t, 0.0, t)
                z4 = _gpu_sym_comm_f32(w4, q, allow_tf32=allow_tf32, use_syrkx=use_syrkx)
                del w4
                lead = float(program["leading"])
                gain = _lincomb3_f32(lead * float(a0), lead, z4, lead * float(a1), t, lead * float(a2), y2, out=z4)
            else:
                s_d, t_d, u_d = program["delta"]
                d_mat = _lincomb3_f32(0.0, float(s_d), y4, float(t_d), y2, float(u_d), t)
                q_m = _lincomb3_f32(0.0, 1.0, q, -1.0, d_mat, 0.0, d_mat)
                q_p = _lincomb3_f32(0.0, 1.0, q, 1.0, d_mat, 0.0, d_mat, out=d_mat)
                z4 = _gpu_sym_comm_f32(q_m, q_p, allow_tf32=allow_tf32, use_syrkx=use_syrkx)
                del q_m, q_p
                if "affine" in program:
                    a0, a1, a2, a4 = program["affine"]
                    lead = float(program["leading"])
                    gain = _lincomb5_f32(
                        float(a0), lead, z4, lead * float(s_d * s_d), q, float(a1), t, float(a2), y2, float(a4), y4, out=z4
                    )
                else:
                    a0, b_c, c_c, e_c, wm, wt = program["readout"]
                    gain = _lincomb5_f32(
                        float(a0), float(wt), z4, float(wm), q, float(b_c), t, float(c_c), y2, float(e_c), y4, out=z4
                    )
            return torch.mm(gain.T, Y_gpu) if Y_gpu.is_contiguous() else gain @ Y_gpu
        raise ValueError(f"Unsupported FP32 tri program: {program}")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


# ---------------------------------------------------------------------------
# 3. Suite L4: Single-Triangle FP32 & Ampere TF32 Tensor Cores (up to 24576^2)
# ---------------------------------------------------------------------------
def run_suite_l4(dev) -> dict:
    print("\n" + "=" * 78)
    print("SUITE L4: Single-Triangle FP32 & Ampere TF32 Tensor Cores (up to 24576x24576)")
    print("=" * 78)

    # 1. Kernel probe & parity check at N=4096
    gen = torch.Generator(device=dev)
    gen.manual_seed(20261209)
    a65 = torch.randn((65, 113), generator=gen, dtype=torch.float32, device=dev)
    ref_g = a65 @ a65.T
    g_f32 = gpu_sym_syrk_f32(a65, alpha=1.0, mirror=True, allow_tf32=False)
    g_tf32 = gpu_sym_syrk_f32(a65, alpha=1.0, mirror=True, allow_tf32=True)
    err_f32 = float(torch.linalg.norm(g_f32 - ref_g) / torch.linalg.norm(ref_g))
    err_tf32 = float(torch.linalg.norm(g_tf32 - ref_g) / torch.linalg.norm(ref_g))
    print(f"  [Parity 65x113] Ssyrk FP32 rel_err={err_f32:.2e}, TF32 rel_err={err_tf32:.2e}")
    assert err_f32 < 1e-5, f"FP32 SYRK parity failed: {err_f32}"
    assert err_tf32 < 2e-3, f"TF32 SYRK parity failed: {err_tf32}"

    # Probe Ssyrkx vs recursive upper vs full GEMM at N=4096 under BOTH FP32 and TF32
    nb = 4096
    yb = torch.randn((nb, nb), generator=gen, dtype=torch.float32, device=dev) * (1.0 / math.sqrt(nb))
    ab = gpu_sym_syrk_f32(yb, alpha=1.0, mirror=True, allow_tf32=False)
    bb = _lincomb3_f32(-0.2, 1.0, gpu_sym_syrk_f32(ab, alpha=1.0, mirror=True, allow_tf32=False), 0.4, ab, 0.0, ab)
    cb_out = _alloc_colmajor_f32(nb, dev)

    probe = {}
    for label, tf32_flag in [("fp32_strict", False), ("tf32_tc", True)]:
        torch.backends.cuda.matmul.allow_tf32 = tf32_flag
        t_full = bls._time_gpu(lambda: torch.mm(ab.T, bb.T), warmup=1, reps=3)["median_ms"]
        t_syrk = bls._time_gpu(lambda: gpu_sym_syrk_f32(ab, 1.0, True, 0.0, tf32_flag, out=cb_out), warmup=1, reps=3)["median_ms"]
        t_rec = bls._time_gpu(lambda: _gpu_sym_comm_f32(ab, bb, tf32_flag, False, 1024, out=cb_out), warmup=1, reps=3)["median_ms"]
        t_syrkx = bls._time_gpu(lambda: _gpu_sym_comm_f32(ab, bb, tf32_flag, True, 1024, out=cb_out), warmup=1, reps=3)["median_ms"]
        probe[label] = {
            "full_gemm_ms": round(t_full, 3),
            "ssyrk_mirror_ms": round(t_syrk, 3),
            "rec_upper_ms": round(t_rec, 3),
            "ssyrkx_mirror_ms": round(t_syrkx, 3),
            "use_syrkx": bool(t_syrkx <= 1.05 * t_rec),
        }
        print(f"  [Probe N=4096 {label}] full={t_full:.2f}ms | ssyrk={t_syrk:.2f}ms ({t_syrk/t_full:.2f}x) "
              f"| rec={t_rec:.2f}ms ({t_rec/t_full:.2f}x) | ssyrkx={t_syrkx:.2f}ms ({t_syrkx/t_full:.2f}x)")
    torch.backends.cuda.matmul.allow_tf32 = False
    del yb, ab, bb, cb_out
    gc.collect(); torch.cuda.empty_cache()

    use_syrkx_f32 = probe["fp32_strict"]["use_syrkx"]
    use_syrkx_tf32 = probe["tf32_tc"]["use_syrkx"]

    # 2. Scaling table across square & rectangular matrices up to 24576^2
    shapes = [
        (1024, 1024, "asymmetric"),
        (2048, 2048, "asymmetric"),
        (4096, 4096, "asymmetric"),
        (8192, 8192, "asymmetric"),
        (12288, 12288, "asymmetric"),
        (16384, 16384, "asymmetric"),
        (24576, 24576, "asymmetric"),
        (4096, 16384, "asymmetric"),
        (8192, 16384, "asymmetric"),
        (8192, 32768, "asymmetric"),
    ]
    rows = []
    for nr, nc, prior in shapes:
        gc.collect(); torch.cuda.empty_cache()
        X_g, Y_g = bls._make_gpu_two_band_matrix(nr, nc, prior, 0.10, torch.float32, dev, seed=20261209 + nr + nc)
        del X_g
        torch.cuda.empty_cache()
        reps = 3 if nr <= 12288 else 2

        # Strict FP32 calibration
        torch.backends.cuda.matmul.allow_tf32 = False
        cal_f32 = bls._time_gpu(lambda: fcc.gpu_calibrate_cheb_stein_fast(Y_g, v=0.10, n_probes=16, max_deg=16, seed=77), warmup=1, reps=reps)
        fit_f32 = fcc.gpu_calibrate_cheb_stein_fast(Y_g, v=0.10, n_probes=16, max_deg=16, seed=77)

        # TF32 calibration
        torch.backends.cuda.matmul.allow_tf32 = True
        cal_tf32 = bls._time_gpu(lambda: fcc.gpu_calibrate_cheb_stein_fast(Y_g, v=0.10, n_probes=16, max_deg=16, seed=77), warmup=1, reps=reps)
        fit_tf32 = fcc.gpu_calibrate_cheb_stein_fast(Y_g, v=0.10, n_probes=16, max_deg=16, seed=77)
        torch.backends.cuda.matmul.allow_tf32 = False

        # Evaluate 4 backends on the SAME circuit fit_f32 (and fit_tf32 for TF32)
        ev_f32_full = bls._time_gpu(lambda: csr.gpu_poly_apply_generic(Y_g, fit_f32.M, fit_f32.graph), warmup=1, reps=reps)
        ev_f32_tri = bls._time_gpu(lambda: gpu_poly_apply_f32_tri(Y_g, fit_f32.M, fit_f32.graph, False, use_syrkx_f32), warmup=1, reps=reps)

        torch.backends.cuda.matmul.allow_tf32 = True
        ev_tf32_full = bls._time_gpu(lambda: csr.gpu_poly_apply_generic(Y_g, fit_tf32.M, fit_tf32.graph), warmup=1, reps=reps)
        ev_tf32_tri = bls._time_gpu(lambda: gpu_poly_apply_f32_tri(Y_g, fit_tf32.M, fit_tf32.graph, True, use_syrkx_tf32), warmup=1, reps=reps)
        torch.backends.cuda.matmul.allow_tf32 = False

        # BBP-EVD FP32 (strict & TF32 for Gram+matmul)
        bbp_f32 = bls._time_gpu(lambda: csr.gpu_bbp_evd_denoise(Y_g, v=0.10, single_triangle=False), warmup=1, reps=reps)
        torch.backends.cuda.matmul.allow_tf32 = True
        bbp_tf32 = bls._time_gpu(lambda: csr.gpu_bbp_evd_denoise(Y_g, v=0.10, single_triangle=False), warmup=1, reps=reps)
        torch.backends.cuda.matmul.allow_tf32 = False

        k1_f32_tri = cal_f32["median_ms"] + ev_f32_tri["median_ms"]
        k1_tf32_full = cal_tf32["median_ms"] + ev_tf32_full["median_ms"]
        k1_tf32_tri = cal_tf32["median_ms"] + ev_tf32_tri["median_ms"]
        row = {
            "nr": nr, "nc": nc, "tier_f32": fit_f32.selected_tier, "tier_tf32": fit_tf32.selected_tier,
            "cal_f32_ms": round(cal_f32["median_ms"], 3),
            "cal_tf32_ms": round(cal_tf32["median_ms"], 3),
            "ev_f32_full_ms": round(ev_f32_full["median_ms"], 3),
            "ev_f32_tri_ms": round(ev_f32_tri["median_ms"], 3),
            "ev_tf32_full_ms": round(ev_tf32_full["median_ms"], 3),
            "ev_tf32_tri_ms": round(ev_tf32_tri["median_ms"], 3),
            "k1_f32_tri_ms": round(k1_f32_tri, 3),
            "k1_tf32_full_ms": round(k1_tf32_full, 3),
            "k1_tf32_tri_ms": round(k1_tf32_tri, 3),
            "bbp_f32_ms": round(bbp_f32["median_ms"], 3),
            "bbp_tf32_ms": round(bbp_tf32["median_ms"], 3),
            "speedup_f32_tri_vs_bbp_f32": round(bbp_f32["median_ms"] / k1_f32_tri, 2),
            "speedup_tf32_tri_vs_bbp_f32": round(bbp_f32["median_ms"] / k1_tf32_tri, 2),
            "speedup_tf32_tri_vs_bbp_tf32": round(bbp_tf32["median_ms"] / k1_tf32_tri, 2),
            "speedup_tf32_ev_vs_bbp_tf32": round(bbp_tf32["median_ms"] / ev_tf32_tri["median_ms"], 2),
            "tf32_vs_f32_tri_gain": round(ev_f32_tri["median_ms"] / ev_tf32_tri["median_ms"], 2),
        }
        rows.append(row)
        print(
            f"  [L4 {nr:5d}x{nc:<5d} {fit_tf32.selected_tier}] "
            f"F32_tri={k1_f32_tri:7.1f}ms | TF32_full={k1_tf32_full:7.1f}ms | TF32_tri={k1_tf32_tri:7.1f}ms "
            f"(cal={cal_tf32['median_ms']:.1f} ev={ev_tf32_tri['median_ms']:.1f}) | "
            f"BBP_f32={bbp_f32['median_ms']:7.1f}ms BBP_tf32={bbp_tf32['median_ms']:7.1f}ms "
            f"| TF32_tri vs BBP_tf32={row['speedup_tf32_tri_vs_bbp_tf32']:5.2f}x (Ev={row['speedup_tf32_ev_vs_bbp_tf32']:5.2f}x)"
        )
        del Y_g
        gc.collect(); torch.cuda.empty_cache()

    # 3. TF32 MSE Accuracy Fidelity Audit vs FP64 Exact Genie RIE (N = 2048, 4096, 8192)
    fidelity = []
    for prior in ["asymmetric", "near_low_rank"]:
        for N in [2048, 4096, 8192]:
            gc.collect(); torch.cuda.empty_cache()
            X64, Y64 = bls._make_gpu_two_band_matrix(N, N, prior, 0.10, torch.float64, dev, seed=9100 + N)
            # Exact Genie RIE in FP64
            u, s, vh = torch.linalg.svd(Y64, full_matrices=False, driver="gesvd")
            proj_diag = torch.sum(u * (X64 @ vh.T), dim=0)
            mse_genie = float(torch.mean((X64 - (u * proj_diag.unsqueeze(0)) @ vh) ** 2) * N)
            del u, s, vh, proj_diag
            torch.cuda.empty_cache()

            fit64 = fcc.gpu_calibrate_cheb_stein_fast(Y64, v=0.10, n_probes=16, max_deg=16, seed=77)
            xh64 = csr.gpu_apply_cheb_stein(Y64, fit64, single_triangle=True)
            mse64 = float(torch.mean((xh64 - X64) ** 2) * N)
            del xh64

            Y32 = Y64.to(torch.float32)
            torch.backends.cuda.matmul.allow_tf32 = False
            fit32 = fcc.gpu_calibrate_cheb_stein_fast(Y32, v=0.10, n_probes=16, max_deg=16, seed=77)
            xh32 = gpu_poly_apply_f32_tri(Y32, fit32.M, fit32.graph, False, use_syrkx_f32)
            mse32 = float(torch.mean((xh32.to(torch.float64) - X64) ** 2) * N)
            del xh32

            torch.backends.cuda.matmul.allow_tf32 = True
            fit_tf = fcc.gpu_calibrate_cheb_stein_fast(Y32, v=0.10, n_probes=16, max_deg=16, seed=77)
            xh_tf = gpu_poly_apply_f32_tri(Y32, fit_tf.M, fit_tf.graph, True, use_syrkx_tf32)
            mse_tf = float(torch.mean((xh_tf.to(torch.float64) - X64) ** 2) * N)
            torch.backends.cuda.matmul.allow_tf32 = False
            del xh_tf, Y32, Y64, X64
            gc.collect(); torch.cuda.empty_cache()

            rec = {
                "prior": prior, "N": N,
                "mse_genie_fp64": round(mse_genie, 6),
                "mse_fp64_tri": round(mse64, 6),
                "mse_fp32_tri": round(mse32, 6),
                "mse_tf32_tri": round(mse_tf, 6),
                "tf32_vs_fp64_rel_diff_pct": round(100.0 * abs(mse_tf - mse64) / mse64, 4),
                "tf32_vs_genie_gap_pct": round(100.0 * (mse_tf - mse_genie) / mse_genie, 3),
                "tier_fp64": fit64.selected_tier, "tier_tf32": fit_tf.selected_tier,
            }
            fidelity.append(rec)
            print(
                f"  [L4 Fidelity {prior:13s} N={N:4d}] Genie={mse_genie:.5f} | FP64={mse64:.5f} "
                f"| FP32={mse32:.5f} | TF32={mse_tf:.5f} (|TF32-FP64|={rec['tf32_vs_fp64_rel_diff_pct']:.4f}%, "
                f"TF32 vs Genie={rec['tf32_vs_genie_gap_pct']:+.3f}%)"
            )

    return {"kernel_probe_n4096": probe, "scaling": rows, "tf32_fidelity": fidelity}


# ---------------------------------------------------------------------------
# 4. Suite L5: Native C99 Conic QP Solver + Ultra-Scale PnP-PGD (N=2048, 4096, 8192)
# ---------------------------------------------------------------------------
def run_suite_l5(dev) -> dict:
    print("\n" + "=" * 78)
    print("SUITE L5: Native C99 Conic QP Solver & Ultra-Scale Blind PnP-PGD (N=2048, 4096, 8192)")
    print("=" * 78)

    # 1. Parity & Speedup Benchmark: C99 vs SciPy SLSQP on 10 real calibrated moments
    c_lib_ok = bool(_build_conic_c_lib())
    print(f"  Native C99 conic QP library compiled: {c_lib_ok}")
    rng = np.random.default_rng(20261209)
    slsqp_ms_mon, c99_ms_mon, obj_diffs_mon = [], [], []
    slsqp_ms_lip, c99_ms_lip, obj_diffs_lip = [], [], []

    # Generate 10 stress SPD moment systems of degree 12
    for idx in range(10):
        A_tmp = rng.standard_normal((24, 13))
        Gm = (A_tmp.T @ A_tmp) / 24.0 + 1e-3 * np.eye(13)
        # Perturb rm so unconstrained solution violates both 0 and 1 slope bounds!
        rm = Gm @ rng.normal(0.0, 0.8, size=13)
        for L_max, t_s_arr, t_c_arr, diff_arr in [
            (None, slsqp_ms_mon, c99_ms_mon, obj_diffs_mon),
            (1.0, slsqp_ms_lip, c99_ms_lip, obj_diffs_lip),
        ]:
            t0 = perf_counter()
            x_s = csr.project_conic_cheb(Gm, rm, 12, L_max=L_max)
            t_s_arr.append((perf_counter() - t0) * 1e3)
            t0 = perf_counter()
            x_c = project_conic_cheb_c99(Gm, rm, 12, L_max=L_max)
            t_c_arr.append((perf_counter() - t0) * 1e3)
            f_s = 0.5 * float(x_s @ (Gm @ x_s)) - float(rm @ x_s)
            f_c = 0.5 * float(x_c @ (Gm @ x_c)) - float(rm @ x_c)
            diff_arr.append(abs(f_c - f_s) / (abs(f_s) + 1e-12))
            lo_c, hi_c = csr.certify_slope_bounds(x_c)
            assert lo_c >= -1e-7, f"Monotone violation: {lo_c}"
            if L_max is not None:
                assert hi_c <= L_max + 1e-7, f"Lip1 violation: {hi_c}"

    parity = {
        "c99_available": c_lib_ok,
        "mon_slsqp_median_ms": round(float(np.median(slsqp_ms_mon)), 3),
        "mon_c99_median_ms": round(float(np.median(c99_ms_mon)), 4),
        "mon_speedup": round(float(np.median(slsqp_ms_mon) / max(np.median(c99_ms_mon), 1e-6)), 1),
        "mon_max_rel_obj_diff": float(np.max(obj_diffs_mon)),
        "lip1_slsqp_median_ms": round(float(np.median(slsqp_ms_lip)), 3),
        "lip1_c99_median_ms": round(float(np.median(c99_ms_lip)), 4),
        "lip1_speedup": round(float(np.median(slsqp_ms_lip) / max(np.median(c99_ms_lip), 1e-6)), 1),
        "lip1_max_rel_obj_diff": float(np.max(obj_diffs_lip)),
    }
    print(
        f"  [Conic QP deg=12] Mon: SLSQP={parity['mon_slsqp_median_ms']:.2f}ms -> C99={parity['mon_c99_median_ms']:.4f}ms "
        f"({parity['mon_speedup']:.0f}x, max_obj_diff={parity['mon_max_rel_obj_diff']:.2e}) | "
        f"Lip1: SLSQP={parity['lip1_slsqp_median_ms']:.2f}ms -> C99={parity['lip1_c99_median_ms']:.4f}ms "
        f"({parity['lip1_speedup']:.0f}x, max_obj_diff={parity['lip1_max_rel_obj_diff']:.2e})"
    )

    # 2. Ultra-Scale 100% Blind SURE-Driven Online PnP-PGD (N = 2048, 4096, 8192)
    # Run BOTH strict FP32 and TF32 single-triangle at N = 4096, 8192!
    pnp_runs = []
    for N, allow_tf32 in [(2048, False), (4096, False), (4096, True), (8192, True)]:
        gc.collect(); torch.cuda.empty_cache()
        p_obs = 0.50
        v_obs = 0.04
        n_iters = 30
        X_true, _ = bls._make_gpu_two_band_matrix(N, N, "asymmetric", 0.0, torch.float32, dev, seed=7000 + N)
        gen = torch.Generator(device=dev)
        gen.manual_seed(8000 + N)
        mask = (torch.rand((N, N), generator=gen, dtype=torch.float32, device=dev) < p_obs)
        noise = torch.randn((N, N), generator=gen, dtype=torch.float32, device=dev) * math.sqrt(v_obs / N)
        Y_obs = torch.where(mask, X_true + noise, torch.zeros_like(X_true))
        del noise
        mse_zf = float(torch.mean((Y_obs - X_true) ** 2) * N)

        torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
        graph_cal = fcc.CUDAGraphCalibrator(N, N, torch.float32, dev, n_probes=16, max_deg=12, seed=42)
        run_rec = {
            "N": N, "p_obs": p_obs, "v_obs": v_obs, "n_iters": n_iters,
            "allow_tf32": bool(allow_tf32), "mse_zf": round(mse_zf, 5),
            "graph_capture_ms": round(graph_cal.capture_ms, 2), "methods": {},
        }

        # BBP-EVD (skip only if N=8192 takes too long? No, at N=8192 BBP-EVD is ~1s/it -> 30s total, totally fine!)
        X_cur = Y_obs.clone()
        mse_hat = max(mse_zf, 1e-4)
        hist_bbp = [mse_zf]
        bls._sync()
        t0 = perf_counter()
        for it in range(n_iters):
            Z = torch.where(mask, Y_obs, X_cur)
            v_eff = p_obs * v_obs + (1.0 - p_obs) * mse_hat
            X_cur = csr.gpu_bbp_evd_denoise(Z, v=max(v_eff, 1e-4), single_triangle=False)
            cur_mse = float(torch.mean((X_cur - X_true) ** 2) * N)
            hist_bbp.append(cur_mse)
            # Blind proxy for next step
            obs_res = float(torch.mean((X_cur[mask] - Y_obs[mask]) ** 2) * N)
            mse_hat = max(obs_res - v_obs, 0.25 * v_obs)
        bls._sync()
        t_bbp_ms = (perf_counter() - t0) * 1e3 / n_iters
        run_rec["methods"]["BBP-EVD"] = {
            "final_mse": round(hist_bbp[-1], 5), "best_mse": round(min(hist_bbp), 5),
            "ms_per_iter": round(t_bbp_ms, 2),
            "trace_every5": [round(hist_bbp[k], 5) for k in range(0, n_iters + 1, 5)],
        }

        with use_fast_conic_c99():
            for m_label, conic_mode in [
                ("Cheb-Stein Free", None),
                ("Cheb-Stein Monotone (C99)", "mon"),
                ("Cheb-Stein 1-Lipschitz (C99)", "lip1"),
            ]:
                X_cur = Y_obs.clone()
                mse_hat = max(mse_zf, 1e-4)
                hist = [mse_zf]
                cal_times = []
                bls._sync()
                t0 = perf_counter()
                for it in range(n_iters):
                    Z = torch.where(mask, Y_obs, X_cur)
                    v_eff = p_obs * v_obs + (1.0 - p_obs) * mse_hat
                    tc0 = perf_counter()
                    fit = graph_cal.calibrate(Z, v=max(v_eff, 1e-4), mode="p12", conic=conic_mode)
                    cal_times.append((perf_counter() - tc0) * 1e3)
                    if allow_tf32:
                        X_cur = gpu_poly_apply_f32_tri(Z, fit.M, fit.graph, allow_tf32=True, use_syrkx=False)
                    else:
                        X_cur = gpu_poly_apply_f32_tri(Z, fit.M, fit.graph, allow_tf32=False, use_syrkx=False)
                    # 100% blind SURE recurrence (no ground truth used!)
                    sure_v = fit.tier_sure.get(fit.selected_tier, mse_hat)
                    mse_hat = max(float(sure_v), 0.25 * v_obs) if np.isfinite(sure_v) else max(0.5 * mse_hat, 0.25 * v_obs)
                    hist.append(float(torch.mean((X_cur - X_true) ** 2) * N))
                bls._sync()
                t_ms = (perf_counter() - t0) * 1e3 / n_iters
                run_rec["methods"][m_label] = {
                    "final_mse": round(hist[-1], 5), "best_mse": round(min(hist), 5),
                    "ms_per_iter": round(t_ms, 2),
                    "cal_ms_per_iter": round(float(np.median(cal_times)), 2),
                    "speedup_vs_bbp": round(t_bbp_ms / t_ms, 2),
                    "trace_every5": [round(hist[k], 5) for k in range(0, n_iters + 1, 5)],
                }

        torch.backends.cuda.matmul.allow_tf32 = False
        pnp_runs.append(run_rec)
        print(f"  [L5 PnP-PGD N={N} TF32={allow_tf32}] ZF={mse_zf:.4f} | BBP={run_rec['methods']['BBP-EVD']['final_mse']:.4f} ({t_bbp_ms:.1f} ms/it)")
        for mk in ["Cheb-Stein Free", "Cheb-Stein Monotone (C99)", "Cheb-Stein 1-Lipschitz (C99)"]:
            r = run_rec["methods"][mk]
            print(f"    {mk:30s}: final={r['final_mse']:.4f} best={r['best_mse']:.4f} | {r['ms_per_iter']:6.1f} ms/it (cal={r['cal_ms_per_iter']:.1f}ms, {r['speedup_vs_bbp']:.2f}x vs BBP)")
        del X_true, mask, Y_obs, X_cur, graph_cal
        gc.collect(); torch.cuda.empty_cache()

    return {"conic_c99_parity": parity, "pnp_pgd": pnp_runs}


# ---------------------------------------------------------------------------
# 5. Suite L6: GPU-Native E4 Hybrid Spike+Power-Law Bulk & Large-Scale Massive-MIMO
# ---------------------------------------------------------------------------
def gpu_hybrid_spike_bulk_denoise(
    Y_gpu,
    v: float,
    r_spike: int = 16,
    p_over: int = 8,
    q_power: int = 2,
    n_probes: int = 16,
    bulk_mode: str = "p8",
    seed: int = 20261209,
) -> tuple[torch.Tensor, dict]:
    """100% GPU-native E4 Hybrid: MP-edge-gated RSVD spike deflation + Fast GPU Cheb-SURE bulk."""
    bls._sync()
    t0 = perf_counter()
    transposed = Y_gpu.shape[0] > Y_gpu.shape[1]
    Y_use = Y_gpu.T.contiguous() if transposed else Y_gpu
    nr, nc = Y_use.shape
    gamma_n = nr / nc
    dev = Y_use.device
    dtype = Y_use.dtype

    # 1. GPU Randomized SVD subspace sketch (Golub-Van Loan thin QR + k x k SVD)
    t_sp0 = perf_counter()
    k_sk = min(r_spike + p_over, nr)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    Omega = torch.randn((nc, k_sk), generator=gen, dtype=dtype, device=dev)
    Q_sk, _ = torch.linalg.qr(Y_use @ Omega, mode="reduced")
    for _ in range(q_power):
        W_sk, _ = torch.linalg.qr(Y_use.T @ Q_sk, mode="reduced")
        Q_sk, _ = torch.linalg.qr(Y_use @ W_sk, mode="reduced")
    B_sk = Q_sk.T @ Y_use  # (k_sk, nc)
    Q_b, R_b = torch.linalg.qr(B_sk.T, mode="reduced")  # Q_b: (nc, k_sk), R_b: (k_sk, k_sk)
    u_b, s_sk, vh_b = torch.linalg.svd(R_b.T, full_matrices=False, driver="gesvd")
    s_np = s_sk.cpu().numpy().astype(np.float64)

    s_mp = math.sqrt(v) * (1.0 + math.sqrt(gamma_n))
    edge_thr = s_mp * (1.0 + 0.5 / math.sqrt(nr))
    r_def = int(np.sum(s_np[:r_spike] > edge_thr))

    if r_def == 0:
        bls._sync()
        t_spike_ms = (perf_counter() - t_sp0) * 1e3
        bulk_fit = fcc.gpu_calibrate_cheb_stein_fast(Y_use, v=v, n_probes=n_probes, max_deg=8, mode=bulk_mode, seed=seed + 17)
        t_ev0 = perf_counter()
        X_hat = csr.gpu_apply_cheb_stein(Y_use, bulk_fit, single_triangle=True)
        bls._sync()
        t_ev_ms = (perf_counter() - t_ev0) * 1e3
        return (X_hat.T if transposed else X_hat), {
            "r_spike": 0, "bulk_tier": bulk_fit.selected_tier,
            "spike_ms": round(t_spike_ms, 2), "bulk_cal_ms": round(bulk_fit.timings_ms["total_cal_ms"], 2),
            "bulk_eval_ms": round(t_ev_ms, 2), "total_ms": round((perf_counter() - t0) * 1e3, 2),
        }

    U_r = Q_sk @ u_b[:, :r_def]        # (nr, r_def)
    V_r = Q_b @ vh_b[:r_def, :].T      # (nc, r_def)
    s_r_t = s_sk[:r_def]
    Y_perp = Y_use - (U_r * s_r_t.unsqueeze(0)) @ V_r.T
    bls._sync()
    t_spike_ms = (perf_counter() - t_sp0) * 1e3

    # 2. Fast GPU Cheb-SURE bulk denoising on deflated residual Y_perp
    bulk_fit = fcc.gpu_calibrate_cheb_stein_fast(Y_perp, v=v, n_probes=n_probes, max_deg=8, mode=bulk_mode, seed=seed + 17)
    t_ev0 = perf_counter()
    X_bulk = csr.gpu_apply_cheb_stein(Y_perp, bulk_fit, single_triangle=True)
    bls._sync()
    t_ev_ms = (perf_counter() - t_ev0) * 1e3

    # 3. Exact deflated Chebyshev-Stieltjes spike shrinkage on CPU (tiny r_def <= 24)
    ks = np.arange(len(bulk_fit.tau_mean))
    tau_perp = (nr * bulk_fit.tau_mean - r_def * ((-1.0) ** ks)) / max(nr - r_def, 1)
    tau_perp[0] = 1.0
    s_r = s_np[:r_def]
    lam_r = s_r * s_r
    eta_r = np.maximum(lam_r, 0.25 * v) * (nr ** (-0.5))
    eta_bulk = np.where(s_r > 1.05 * bulk_fit.B_hat, 1e-4 * lam_r, eta_r)
    gl_bulk = csr.complex_cheb_stieltjes(lam_r + 1j * eta_bulk, tau_perp, bulk_fit.B_hat).real

    diff = lam_r[None, :] - lam_r[:, None]
    denom = diff * diff + (eta_r[:, None] ** 2)
    np.fill_diagonal(diff, 0.0)
    gl_sp = np.sum(diff / denom, axis=1) / nr
    gl_full = ((nr - r_def) / nr) * gl_bulk + gl_sp
    f_r = s_r * (1.0 + 2.0 * gamma_n * v * gl_full) - (1.0 - gamma_n) * v / np.maximum(s_r, 1e-12)
    f_r = np.clip(f_r, 0.0, s_r)

    f_r_t = torch.as_tensor(f_r, dtype=dtype, device=dev)
    X_hat = X_bulk + (U_r * f_r_t.unsqueeze(0)) @ V_r.T
    bls._sync()
    t_total_ms = (perf_counter() - t0) * 1e3
    return (X_hat.T if transposed else X_hat), {
        "r_spike": r_def, "bulk_tier": bulk_fit.selected_tier,
        "spike_ms": round(t_spike_ms, 2), "bulk_cal_ms": round(bulk_fit.timings_ms["total_cal_ms"], 2),
        "bulk_eval_ms": round(t_ev_ms, 2), "total_ms": round(t_total_ms, 2),
    }


def run_suite_l6(dev) -> dict:
    print("\n" + "=" * 78)
    print("SUITE L6: Large-Scale GPU E4 Hybrid Spike+Power-Law Bulk & Massive-MIMO (FP64)")
    print("=" * 78)

    # L6a: Spiked Power-Law Bulk at N = 2048, 4096, 8192 (FP64)
    l6a_rows = []
    for N in [2048, 4096, 8192]:
        gc.collect(); torch.cuda.empty_cache()
        v = 0.10
        gen = torch.Generator(device=dev)
        gen.manual_seed(6100 + N)
        # 12 strong outlier spikes + power-law bulk (heavy dynamic range -> hard for low-deg pure poly!)
        r_true = 12
        idx = torch.arange(1, N - r_true + 1, dtype=torch.float64, device=dev)
        bulk_s = (idx / float(N)) ** (-0.30)
        bulk_s = bulk_s * (0.75 / torch.sqrt(torch.mean(bulk_s * bulk_s)))
        spikes_s = torch.linspace(8.0, 3.2, r_true, dtype=torch.float64, device=dev)
        diag_s = torch.cat([spikes_s, bulk_s])
        diag_s = diag_s / torch.sqrt(torch.mean(diag_s * diag_s))
        X = bls._apply_fast_ortho_spectrum_gpu(diag_s, N, N, torch.float64, dev, gen)
        W = torch.randn((N, N), generator=gen, dtype=torch.float64, device=dev) * math.sqrt(v / N)
        Y = X + W
        del W

        # Exact Genie RIE
        u, s, vh = torch.linalg.svd(Y, full_matrices=False, driver="gesvd")
        proj_diag = torch.sum(u * (X @ vh.T), dim=0)
        mse_genie = float(torch.mean((X - (u * proj_diag.unsqueeze(0)) @ vh) ** 2) * N)
        del u, s, vh, proj_diag
        torch.cuda.empty_cache()

        # BBP-EVD
        bls._sync(); t0 = perf_counter()
        xh_bbp = csr.gpu_bbp_evd_denoise(Y, v=v, single_triangle=True)
        bls._sync(); t_bbp = (perf_counter() - t0) * 1e3
        mse_bbp = float(torch.mean((xh_bbp - X) ** 2) * N)
        del xh_bbp

        # Pure-Poly Cheb-Stein (p16)
        bls._sync(); t0 = perf_counter()
        fit_poly = fcc.gpu_calibrate_cheb_stein_fast(Y, v=v, n_probes=16, max_deg=16, seed=77)
        xh_poly = csr.gpu_apply_cheb_stein(Y, fit_poly, single_triangle=True)
        bls._sync(); t_poly = (perf_counter() - t0) * 1e3
        mse_poly = float(torch.mean((xh_poly - X) ** 2) * N)
        del xh_poly

        # GPU Hybrid Spike-Deflated Cheb-Stein (bulk p8)
        xh_hyb, info_hyb = gpu_hybrid_spike_bulk_denoise(Y, v=v, r_spike=16, p_over=8, q_power=2, n_probes=16, bulk_mode="p8", seed=77)
        mse_hyb = float(torch.mean((xh_hyb - X) ** 2) * N)
        del xh_hyb, X, Y
        gc.collect(); torch.cuda.empty_cache()

        rec = {
            "N": N, "r_true": r_true, "r_detected": info_hyb["r_spike"], "v": v,
            "mse_genie": round(mse_genie, 6),
            "mse_bbp": round(mse_bbp, 6), "bbp_ms": round(t_bbp, 1),
            "mse_pure_poly": round(mse_poly, 6), "pure_poly_tier": fit_poly.selected_tier, "pure_poly_ms": round(t_poly, 1),
            "mse_hybrid": round(mse_hyb, 6), "hybrid_info": info_hyb,
            "hybrid_vs_genie_pct": round(100.0 * (mse_hyb - mse_genie) / mse_genie, 3),
            "pure_poly_vs_genie_pct": round(100.0 * (mse_poly - mse_genie) / mse_genie, 3),
            "hybrid_speedup_vs_bbp": round(t_bbp / info_hyb["total_ms"], 2),
        }
        l6a_rows.append(rec)
        print(
            f"  [L6a Spiked-PowerLaw N={N:4d}] Genie={mse_genie:.5f} | BBP={mse_bbp:.5f} ({t_bbp:6.1f}ms) | "
            f"PurePoly({fit_poly.selected_tier})={mse_poly:.5f} ({rec['pure_poly_vs_genie_pct']:+.2f}%, {t_poly:5.1f}ms) | "
            f"Hybrid(r={info_hyb['r_spike']},{info_hyb['bulk_tier']})={mse_hyb:.5f} ({rec['hybrid_vs_genie_pct']:+.2f}%, "
            f"{info_hyb['total_ms']:5.1f}ms, {rec['hybrid_speedup_vs_bbp']:.2f}x vs BBP)"
        )

    # L6b: Large-Scale Spatially Correlated Massive-MIMO Channel Matrix (2048x4096 & 4096x4096, FP64)
    l6b_rows = []
    for (nr, nc), rho in [((2048, 4096), 0.85), ((4096, 4096), 0.85)]:
        gc.collect(); torch.cuda.empty_cache()
        gen = torch.Generator(device=dev)
        gen.manual_seed(6500 + nr + nc)
        # Kronecker-correlated Massive-MIMO channel H = R_rx^{1/2} G R_tx^{1/2} via exact Toeplitz Cholesky on GPU
        idx_r = torch.arange(nr, dtype=torch.float64, device=dev)
        idx_c = torch.arange(nc, dtype=torch.float64, device=dev)
        L_rx = torch.linalg.cholesky(rho ** torch.abs(idx_r[:, None] - idx_r[None, :]))
        L_tx = torch.linalg.cholesky((0.70 ** torch.abs(idx_c[:, None] - idx_c[None, :])))
        G_raw = torch.randn((nr, nc), generator=gen, dtype=torch.float64, device=dev)
        X = (L_rx @ G_raw) @ L_tx.T
        X = X * math.sqrt(nr / float(torch.sum(X * X)))
        del L_rx, L_tx, G_raw
        torch.cuda.empty_cache()

        for v in [0.05, 0.15, 0.30]:
            W = torch.randn((nr, nc), generator=gen, dtype=torch.float64, device=dev) * math.sqrt(v / nc)
            Y = X + W
            del W

            # Genie RIE
            u, s, vh = torch.linalg.svd(Y, full_matrices=False, driver="gesvd")
            proj_diag = torch.sum(u * (X @ vh.T), dim=0)
            mse_genie = float(torch.mean((X - (u * proj_diag.unsqueeze(0)) @ vh) ** 2) * nc)
            del u, s, vh, proj_diag
            torch.cuda.empty_cache()

            bls._sync(); t0 = perf_counter()
            xh_bbp = csr.gpu_bbp_evd_denoise(Y, v=v, single_triangle=True)
            bls._sync(); t_bbp = (perf_counter() - t0) * 1e3
            mse_bbp = float(torch.mean((xh_bbp - X) ** 2) * nc)
            del xh_bbp

            bls._sync(); t0 = perf_counter()
            fit_p = fcc.gpu_calibrate_cheb_stein_fast(Y, v=v, n_probes=16, max_deg=16, seed=77)
            xh_p = csr.gpu_apply_cheb_stein(Y, fit_p, single_triangle=True)
            bls._sync(); t_poly = (perf_counter() - t0) * 1e3
            mse_poly = float(torch.mean((xh_p - X) ** 2) * nc)
            del xh_p

            xh_h, info_h = gpu_hybrid_spike_bulk_denoise(Y, v=v, r_spike=16, p_over=8, q_power=2, n_probes=16, bulk_mode="p8", seed=77)
            mse_hyb = float(torch.mean((xh_h - X) ** 2) * nc)
            del xh_h, Y
            torch.cuda.empty_cache()

            rec = {
                "nr": nr, "nc": nc, "rho_rx": rho, "rho_tx": 0.70, "v": v,
                "mse_genie": round(mse_genie, 6),
                "mse_bbp": round(mse_bbp, 6), "bbp_ms": round(t_bbp, 1),
                "mse_pure_poly": round(mse_poly, 6), "pure_poly_tier": fit_p.selected_tier, "pure_poly_ms": round(t_poly, 1),
                "poly_vs_genie_pct": round(100.0 * (mse_poly - mse_genie) / mse_genie, 3),
                "poly_speedup_vs_bbp": round(t_bbp / t_poly, 2),
                "mse_hybrid": round(mse_hyb, 6), "hybrid_ms": info_h["total_ms"], "hybrid_r": info_h["r_spike"],
                "hybrid_vs_genie_pct": round(100.0 * (mse_hyb - mse_genie) / mse_genie, 3),
            }
            l6b_rows.append(rec)
            print(
                f"  [L6b Massive-MIMO {nr}x{nc} v={v:.2f}] Genie={mse_genie:.5f} | BBP={mse_bbp:.5f} ({t_bbp:5.1f}ms) | "
                f"PurePoly({fit_p.selected_tier})={mse_poly:.5f} ({rec['poly_vs_genie_pct']:+.2f}%, {t_poly:5.1f}ms, {rec['poly_speedup_vs_bbp']:.2f}x) | "
                f"Hybrid(r={info_h['r_spike']})={mse_hyb:.5f} ({rec['hybrid_vs_genie_pct']:+.2f}%, {info_h['total_ms']:5.1f}ms)"
            )
        del X
        gc.collect(); torch.cuda.empty_cache()

    return {"l6a_spiked_powerlaw": l6a_rows, "l6b_massive_mimo": l6b_rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="results/colab_a100_phase2_l4_l6.json")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required!"
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    t_start = perf_counter()
    print(f"GPU: {props.name} ({props.total_memory / (1024**3):.2f} GB, SM={props.multi_processor_count}, CC={props.major}.{props.minor})")

    res_l4 = run_suite_l4(dev)
    res_l5 = run_suite_l5(dev)
    res_l6 = run_suite_l6(dev)

    payload = {
        "hardware": {
            "gpu_name": props.name,
            "vram_gb": round(props.total_memory / (1024**3), 2),
            "sm_count": int(props.multi_processor_count),
            "cc": f"{props.major}.{props.minor}",
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "total_elapsed_s": round(perf_counter() - t_start, 1),
        },
        "L4_fp32_tf32_single_triangle": res_l4,
        "L5_c99_conic_pnp_pgd": res_l5,
        "L6_hybrid_and_massive_mimo": res_l6,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2).encode("utf-8")
    out_p.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    b64 = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
    print(f"\nDONE PHASE 2 (L4-L6) in {payload['hardware']['total_elapsed_s']:.1f}s!")
    print(f"JSON_SHA256: {sha}")
    print(f"JSON_BYTES: {len(raw)}")
    print("PHASE2_JSON_B64_START")
    for i in range(0, len(b64), 120):
        print(b64[i : i + 120])
    print("PHASE2_JSON_B64_END")


if __name__ == "__main__":
    main()
