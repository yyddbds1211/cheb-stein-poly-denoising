"""Self-contained Prior-Free SVD-Free Matrix Denoising via Chebyshev-Stein Trace Moments.

Core modules (CPU BLAS-3 + CUDA GPU FP64/FP32):
  1. Exact finite-dimensional Chebyshev-Stein divergence & U-statistic debiasing (Theorems 1-2)
  2. Guaranteed-PSD empirical Gram matrix + analytic exterior Stieltjes continuation
  3. 17x17 Cholesky-compressed VP+LM degree-16 circuit synthesis + CV-SURE tier selector
  4. Certified monotone (K_mon) and firmly nonexpansive / unit-Lipschitz (K_cap(1)) conic solver (Theorem 4)
  5. Optional E4 experimental track: MP-edge-gated small-rank spike deflation + low-degree bulk Cheb-SURE
  6. Fair prior-free CPU & CUDA GPU baselines (BBP-EVD, LW-EVD, GESDD/GESVD, GD-EVD, RSVD64, Genie)
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
import numpy as np
from numpy.polynomial import Chebyshev, Polynomial, chebyshev as ch
from scipy import linalg
from scipy.linalg import blas
from scipy.optimize import least_squares, minimize
from scipy.special import roots_legendre

try:
    import torch
except ImportError:
    torch = None

import paper_circuits as pc
import poly_rie_kernels as krn


# ---------------------------------------------------------------------------
# 1. Exact Closed-Form Integer Chebyshev-Stein Operators (Theorem 1)
# ---------------------------------------------------------------------------
def build_exact_stein_operators(max_deg: int = 16) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Precompute exact integer vectors d_j and matrices K^{(j)} for j = 0..max_deg."""
    d_vecs: list[np.ndarray] = []
    k_mats: list[np.ndarray] = []
    eps = np.array([1.0] + [2.0] * max_deg, dtype=np.float64)
    for j in range(max_deg + 1):
        d = np.zeros(j + 1, dtype=np.float64)
        if j >= 1:
            d[0] = float(j)
            d[j] = float(j)
            if j >= 2:
                d[1:j] = 2.0 * float(j)
        d_vecs.append(d)

        K = np.zeros((j + 1, j + 1), dtype=np.float64)
        if j == 0:
            K[0, 0] = 1.0
        else:
            for p in range(j + 1):
                for q in range(j + 1):
                    if p + q <= j - 1:
                        K[p, q] = eps[p] * eps[q]
                    elif p + q == j:
                        K[p, q] = 0.5 * eps[p] * eps[q]
        k_mats.append(K)
    return d_vecs, k_mats


_D_VECS, _K_MATS = build_exact_stein_operators(24)
_LOBATTO_17 = ch.chebpts2(17)
_INV_V17 = np.linalg.inv(ch.chebvander(_LOBATTO_17, 16))


def exact_cheb_basis_change(B_hat: float, M: float, deg: int) -> np.ndarray:
    """Exact upper-triangular map C_{B<-M}: T_k(2 s^2/M^2 - 1) = sum_{l<=k} C[l, k] T_l(2 s^2/B_hat^2 - 1)."""
    rho = (B_hat / M) ** 2
    C = np.zeros((deg + 1, deg + 1), dtype=np.float64)
    C[0, 0] = 1.0
    if deg >= 1:
        C[0, 1] = rho - 1.0
        C[1, 1] = rho
    for k in range(2, deg + 1):
        prev = C[:, k - 1]
        t_prev = np.zeros(deg + 1, dtype=np.float64)
        t_prev[1] += prev[0]
        if deg >= 1:
            t_prev[0] += 0.5 * prev[1]
            if deg >= 2:
                t_prev[2] += 0.5 * prev[1]
        for l in range(2, deg):
            t_prev[l - 1] += 0.5 * prev[l]
            t_prev[l + 1] += 0.5 * prev[l]
        if deg >= 2:
            t_prev[deg - 1] += 0.5 * prev[deg]
        C[:, k] = 2.0 * (rho * t_prev + (rho - 1.0) * prev) - C[:, k - 2]
    return C


def complex_cheb_stieltjes(z: np.ndarray, tau_mean: np.ndarray, B_hat: float) -> np.ndarray:
    """Exact complex exterior/upper-half-plane Chebyshev expansion of G_L(z) = (1/N_r) tr((Y Y^T - z I)^{-1})."""
    z_c = np.asarray(z, dtype=np.complex128)
    scale = 2.0 / (B_hat * B_hat)
    w = scale * z_c - 1.0
    sq = np.sqrt(w * w - 1.0)
    rho_plus = w + sq
    rho_minus = w - sq
    use_minus = np.abs(rho_minus) <= np.abs(rho_plus)
    rho = np.where(use_minus, rho_minus, rho_plus)
    s_root = np.where(use_minus, sq, -sq)
    d = len(tau_mean) - 1
    acc = np.ones_like(z_c, dtype=np.complex128)
    rk = np.ones_like(z_c, dtype=np.complex128)
    for k in range(1, d + 1):
        rk = rk * rho
        acc += (2.0 * tau_mean[k]) * rk
    return -(scale / s_root) * acc


def exterior_stieltjes_from_cheb_moments(
    s_ext: np.ndarray, tau_mean: np.ndarray, B_hat: float, v: float, gamma_n: float
) -> np.ndarray:
    """Exact zero-smoothing analytic exterior RIE shrinker f*(s) for s > B_hat."""
    s = np.asarray(s_ext, dtype=np.float64)
    tg = 2.0 * (s / B_hat) ** 2 - 1.0
    if np.any(tg <= 1.0):
        raise ValueError(f"Exterior Stieltjes series requires s > B_hat (w > 1), got min(w)={float(np.min(tg)):.6f}")
    sq = np.sqrt(tg * tg - 1.0)
    rho = tg - sq
    acc = np.ones_like(tg)
    rk = np.ones_like(tg)
    for k in range(1, len(tau_mean)):
        rk = rk * rho
        acc += (2.0 * tau_mean[k]) * rk
    gl = -(2.0 / (B_hat * B_hat * sq)) * acc
    f_ext = s * (1.0 + 2.0 * gamma_n * v * gl) - (1.0 - gamma_n) * v / np.maximum(s, 1e-12)
    return np.clip(f_ext, 0.0, s)


# ---------------------------------------------------------------------------
# 2. Low-Tier Compilers & Compressed 17x17 VP+LM Degree-16 Circuit Fitter
# ---------------------------------------------------------------------------
def compile_low_tier_graph(c_cheb: np.ndarray, M: float, m_tier: int) -> dict:
    """Compile m in {0, 1, 2} Chebyshev coefficients into centered BLAS-3 program dict."""
    if m_tier == 0:
        return {"kind": "affine", "power": [float(c_cheb[0]), float(c_cheb[1])]}
    if m_tier == 1:
        p_t = Chebyshev(c_cheb[:3]).convert(kind=Polynomial).coef
        p_t = np.pad(p_t, (0, max(0, 3 - len(p_t))))[:3]
        return {"kind": "square", "shift": 0.0, "power": [float(x) for x in p_t]}
    if m_tier == 2:
        p_t = Chebyshev(c_cheb[:5]).convert(kind=Polynomial).coef
        p_t = np.pad(p_t, (0, max(0, 5 - len(p_t))))[:5]
        if abs(p_t[4]) > 1e-10:
            shift = float(p_t[3] / (4.0 * p_t[4]))
            centered = Polynomial(p_t)(Polynomial([-shift, 1.0])).coef
            centered = np.pad(centered, (0, max(0, 5 - len(centered))))[:5]
            centered[3] = 0.0
            return {"kind": "quartic", "shift": shift, "power": [float(x) for x in centered]}
        return {"kind": "quartic", "shift": 0.0, "power": [float(x) for x in p_t]}
    raise ValueError(f"Unsupported low tier m={m_tier}")


def _features_and_jac17(t_pts: np.ndarray, params: np.ndarray, want_jac: bool = False):
    h = params[0]
    p1, p2, p3, p4, p5, p6, p7 = params[1:8]
    s, t_d, u_d = params[8:11]
    y = t_pts + h
    y2 = y * y
    y3 = y2 * y
    y4 = y2 * y2
    y5 = y4 * y
    y6 = y4 * y2
    octic = (y4 * y4) + p7 * y6 + p6 * y5 + p5 * y4 + p4 * y3 + p3 * y2 + p2 * y + p1
    delta = s * y4 + t_d * y2 + u_d * y

    feat = np.empty((len(t_pts), 5), dtype=np.float64)
    feat[:, 0] = octic * octic - delta * delta + (s * s) * octic
    feat[:, 1] = 1.0
    feat[:, 2] = y
    feat[:, 3] = y2
    feat[:, 4] = y4
    if not want_jac:
        return feat

    g_oct = 2.0 * octic + (s * s)
    g_del = -2.0 * delta
    doct_dh = 8.0 * (y4 * y3) + 6.0 * p7 * y5 + 5.0 * p6 * y4 + 4.0 * p5 * y3 + 3.0 * p4 * y2 + 2.0 * p3 * y + p2
    ddel_dh = 4.0 * s * y3 + 2.0 * t_d * y + u_d

    df0 = np.empty((len(t_pts), 11), dtype=np.float64)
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

    df_h_extra = np.zeros((len(t_pts), 4), dtype=np.float64)
    df_h_extra[:, 1] = 1.0
    df_h_extra[:, 2] = 2.0 * y
    df_h_extra[:, 3] = 4.0 * y3
    return feat, df0, df_h_extra


def fit_compressed_c16(c16_proj: np.ndarray, R16: np.ndarray, M: float, max_fev: int = 45) -> tuple[dict, np.ndarray, float]:
    """17-D Cholesky-compressed VP+LM synthesis for C_16 (~15-22 ms)."""
    t_pts = _LOBATTO_17
    A17 = R16 @ _INV_V17
    rhs17 = R16 @ c16_proj

    class _VP17:
        def __init__(self):
            self.last_x = None
            self.lin = None
            self.res = None
            self.jac_mat = None

        def _eval(self, prm: np.ndarray):
            if self.last_x is not None and np.array_equal(prm, self.last_x):
                return
            feat, df0, df_h_extra = _features_and_jac17(t_pts, prm, want_jac=True)
            des = A17 @ feat
            u, sv, vh = np.linalg.svd(des, full_matrices=False)
            act = sv > 2e-15 * sv[0]
            u = u[:, act]
            pinv = (vh[act].T / sv[act]) @ u.T
            self.lin = pinv @ rhs17
            self.res = des @ self.lin - rhs17

            dd0 = A17 @ df0
            dd_h_ext = A17 @ df_h_extra
            upd = self.lin[0] * dd0
            upd[:, 0] += dd_h_ext @ self.lin[1:]

            adj = np.zeros((5, 11), dtype=np.float64)
            adj[0, :] = self.res @ dd0
            adj[1:, 0] = self.res @ dd_h_ext

            self.jac_mat = upd - u @ (u.T @ upd) - pinv.T @ adj
            self.last_x = prm.copy()

        def fun(self, prm: np.ndarray) -> np.ndarray:
            self._eval(prm)
            return self.res

        def jac(self, prm: np.ndarray) -> np.ndarray:
            self._eval(prm)
            return self.jac_mat

    vp = _VP17()

    def fast_score(prm: np.ndarray):
        feat = _features_and_jac17(t_pts, prm, want_jac=False)
        des = A17 @ feat
        ata = des.T @ des
        ata.flat[::6] += 1e-15 * max(float(np.max(np.diag(ata))), 1.0)
        try:
            lin = np.linalg.solve(ata, des.T @ rhs17)
        except np.linalg.LinAlgError:
            lin, *_ = np.linalg.lstsq(des, rhs17, rcond=None)
        res = des @ lin - rhs17
        return lin, float(res @ res)

    starts = list(pc._initial_parameters(c16_proj))
    starts.append(np.array([0.0, 1.0 / 128.0, 0.0, -0.25, 0.0, 1.25, 0.0, -2.0, 0.25, 0.1, -0.1]))
    scored = []
    for st in starts:
        if np.max(np.abs(st)) > 1e5 or not np.all(np.isfinite(st)):
            continue
        lin0, loss0 = fast_score(st)
        scored.append((loss0, st, lin0))
    scored.sort(key=lambda x: x[0])

    best_loss, best_cir = np.inf, None
    for _, st, lin0 in scored[:2]:
        if abs(lin0[0]) > 0:
            cir0 = pc._build_degree16(M, st, lin0, 0)
            loss_c0 = float(np.sum((R16 @ (cir0.coefficients - c16_proj)) ** 2))
            if loss_c0 < best_loss:
                best_loss, best_cir = loss_c0, cir0
        res_lm = least_squares(vp.fun, st, jac=vp.jac, method="lm", max_nfev=max_fev, ftol=1e-9, xtol=1e-9, gtol=1e-9)
        vp._eval(res_lm.x)
        lin1 = vp.lin.copy()
        if abs(lin1[0]) > 0:
            cir1 = pc._build_degree16(M, res_lm.x, lin1, int(res_lm.nfev))
            loss_c1 = float(np.sum((R16 @ (cir1.coefficients - c16_proj)) ** 2))
            if loss_c1 < best_loss:
                best_loss, best_cir = loss_c1, cir1
    if best_cir is None:
        raise RuntimeError("Compressed C16 fit failed")
    return best_cir.storage, best_cir.coefficients, best_loss


# ---------------------------------------------------------------------------
# 3. Certified Monotone (K_mon) and Firmly Nonexpansive (K_cap(1)) Conic Solver
# ---------------------------------------------------------------------------
def slope_cheb_coeffs(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.float64)
    d = len(c) - 1
    out = c.copy()
    for j in range(1, d + 1):
        out[: j + 1] += 2.0 * c[j] * _D_VECS[j]
    return out


def certify_slope_bounds(c: np.ndarray) -> tuple[float, float]:
    sc = slope_cheb_coeffs(c)
    dsc = ch.chebder(sc)
    pts = [-1.0, 1.0]
    if len(dsc) > 1 or (len(dsc) == 1 and abs(dsc[0]) > 0):
        roots = ch.chebroots(dsc)
        real_r = roots.real[(np.abs(roots.imag) < 1e-8) & (roots.real >= -1.0) & (roots.real <= 1.0)]
        if len(real_r):
            pts = np.r_[pts, real_r]
    vals = ch.chebval(pts, sc)
    return float(np.min(vals)), float(np.max(vals))


def project_conic_cheb(G_M: np.ndarray, r_M: np.ndarray, deg: int, L_max: float | None = None, n_grid: int = 129) -> np.ndarray:
    Gm = G_M[: deg + 1, : deg + 1]
    rm = r_M[: deg + 1]
    t_grid = ch.chebpts2(n_grid)
    V = ch.chebvander(t_grid, deg)
    S = np.empty_like(V)
    for j in range(deg + 1):
        e = np.zeros(deg + 1)
        e[j] = 1.0
        S[:, j] = ch.chebval(t_grid, slope_cheb_coeffs(e))

    c0 = np.linalg.solve(Gm, rm)
    lo0, hi0 = certify_slope_bounds(c0)
    if lo0 >= -1e-10 and (L_max is None or hi0 <= L_max + 1e-10):
        return c0

    x_init = np.zeros(deg + 1, dtype=np.float64)
    x_init[0] = 0.5 * (1.0 if L_max is None else min(L_max, 1.0))
    cons = [{"type": "ineq", "fun": lambda x: S @ x, "jac": lambda x: S}]
    if L_max is not None:
        cons.append({"type": "ineq", "fun": lambda x: L_max - S @ x, "jac": lambda x: -S})
    res = minimize(
        lambda x: 0.5 * float(x @ (Gm @ x)) - float(rm @ x),
        x_init,
        jac=lambda x: Gm @ x - rm,
        method="SLSQP",
        constraints=cons,
        options={"ftol": 1e-13, "maxiter": 250},
    )
    c_sol = res.x.copy()
    lo, hi = certify_slope_bounds(c_sol)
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


# ---------------------------------------------------------------------------
# 4. Shared Chebyshev-Stein Core Solver (CPU + GPU Moment Consumer)
# ---------------------------------------------------------------------------
@dataclass
class ChebSteinResult:
    M: float
    B_hat: float
    v_used: float
    selected_tier: str
    selected_m: int
    c_cheb: np.ndarray
    graph: dict
    tier_sure: dict
    timings_ms: dict
    norm_div_est: float
    G_M: np.ndarray
    r_M: np.ndarray
    tau_mean: np.ndarray
    deployed_bulk_sure: float


def assemble_stein_rhs(
    G_bulk: np.ndarray, tau_probes: np.ndarray, v: float, nr: int, nc: int, use_ustat: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    n_p, d_plus_1 = tau_probes.shape
    tau_mean = np.mean(tau_probes, axis=0)
    if use_ustat and n_p > 1:
        sum_v = np.sum(tau_probes, axis=0)
        M_prod = (np.outer(sum_v, sum_v) - (tau_probes.T @ tau_probes)) / (n_p * (n_p - 1))
    else:
        M_prod = np.outer(tau_mean, tau_mean)

    r_bulk = np.empty(d_plus_1, dtype=np.float64)
    div_basis = np.empty(d_plus_1, dtype=np.float64)
    gamma_n = nr / nc
    for j in range(d_plus_1):
        d_lin = (1.0 - gamma_n) * tau_mean[j] + (1.0 / nc) * float(_D_VECS[j] @ tau_mean[: j + 1])
        d_quad = gamma_n * float(np.sum(_K_MATS[j] * M_prod[: j + 1, : j + 1]))
        div_basis[j] = d_lin + d_quad
        r_bulk[j] = G_bulk[0, j] - v * div_basis[j]
    return r_bulk, div_basis


_CLOSED_SPECS = (
    ("scalar", -1, 0),
    ("m0_p1", 0, 1),
    ("m1_p2", 1, 2),
    ("m2_p4", 2, 4),
    ("m3_p8", 3, 8),
    ("m4_p12", 4, 12),
)

def _solve_closed_vectors(Gm, rm, max_deg, conic):
    vecs = {}
    for nm, m_low, d_low in _CLOSED_SPECS:
        if d_low > max_deg:
            continue
        c_pad = np.zeros(max_deg + 1, dtype=np.float64)
        if d_low == 0:
            c_pad[0] = float(rm[0] / max(Gm[0, 0], 1e-30))
            if conic == "mon":
                c_pad[0] = max(0.0, c_pad[0])
            elif conic == "lip1":
                c_pad[0] = float(np.clip(c_pad[0], 0.0, 1.0))
        else:
            if conic is None:
                c_pad[: d_low + 1] = np.linalg.solve(Gm[: d_low + 1, : d_low + 1], rm[: d_low + 1])
            else:
                L_cap = None if conic == "mon" else 1.0
                c_pad[: d_low + 1] = project_conic_cheb(Gm, rm, d_low, L_max=L_cap)
        vecs[nm] = (m_low, d_low, c_pad)
    return vecs



def _select_cv_tier(tier_sure, reference_score, allow_c16):
    best = min(min(tier_sure.values()), reference_score)
    scale = max(best, 1e-3)
    for key, _, _ in _CLOSED_SPECS:
        if key not in tier_sure:
            continue
        if key == 'm4_p12' and allow_c16 and reference_score < tier_sure[key] - 0.0005 * scale:
            continue
        if tier_sure[key] <= best + 0.004 * scale:
            return key
    if allow_c16:
        return 'm4_p16'
    return next(key for key, _, _ in reversed(_CLOSED_SPECS) if key in tier_sure)


def _solve_from_moments(
    G_bulk: np.ndarray,
    tau_probes: np.ndarray,
    G_A: np.ndarray,
    G_B: np.ndarray,
    B_hat: float,
    v: float,
    nr: int,
    nc: int,
    n_probes: int,
    max_deg: int,
    beta: float,
    guard_ratio: float,
    kappa_reg: float,
    mode: str,
    conic: str | None,
    use_ustat: bool,
    use_exterior: bool,
    use_damping: bool,
    exact_traces: bool,
    t_edge_ms: float,
    t_probes_ms: float,
    t_start: float,
    *,
    split_fits: dict | None = None,
    p16_compare_p12: bool = True,
) -> ChebSteinResult:
    if not exact_traces and n_probes < 2:
        raise ValueError('Cheb-SURE requires at least two probes')
    t2 = perf_counter()
    gamma_n = nr / nc
    M = guard_ratio * B_hat
    r_bulk, div_basis_b = assemble_stein_rhs(G_bulk, tau_probes, v, nr, nc, use_ustat=use_ustat and (not exact_traces))
    if not exact_traces and n_probes >= 4:
        half = n_probes // 2
        r_A, _ = assemble_stein_rhs(G_A, tau_probes[:half], v, nr, nc, use_ustat=use_ustat)
        r_B, _ = assemble_stein_rhs(G_B, tau_probes[half:], v, nr, nc, use_ustat=use_ustat)
    else:
        r_A, r_B = r_bulk, r_bulk

    C_bm = exact_cheb_basis_change(B_hat, M, max_deg)
    tau_mean = np.mean(tau_probes, axis=0)

    if use_exterior and beta > 0.0 and M > B_hat:
        qg, wg = roots_legendre(32)
        s_lo = min(1.02 * B_hat, 0.5 * (B_hat + M))
        s_ext = 0.5 * (M - s_lo) * qg + 0.5 * (M + s_lo)
        w_ext = 0.5 * wg
        t_ext = 2.0 * (s_ext / M) ** 2 - 1.0
        V_ext = ch.chebvander(t_ext, max_deg)
        G_ext = (V_ext * ((s_ext ** 2) * w_ext)[:, None]).T @ V_ext
        def exterior_rhs(tau):
            f_ext = exterior_stieltjes_from_cheb_moments(s_ext, tau, B_hat, v, gamma_n)
            return V_ext.T @ (s_ext * f_ext * w_ext)
    else:
        G_ext = np.zeros((max_deg + 1, max_deg + 1), dtype=np.float64)

        def exterior_rhs(tau):
            return np.zeros(max_deg + 1, dtype=np.float64)

    ridge = np.zeros(max_deg + 1, dtype=np.float64)
    if not exact_traces and use_damping:
        js = np.arange(max_deg + 1, dtype=np.float64)
        ridge = (kappa_reg * v**2 / nr) * js**2

    def _to_M_sys(G_b, r_b, n_eff, tau):
        Gm = C_bm.T @ G_b @ C_bm + beta * G_ext
        Gm[np.diag_indices_from(Gm)] += 1e-12 + ridge / n_eff
        rm = C_bm.T @ r_b + beta * exterior_rhs(tau)
        return Gm, rm

    G_M, r_M = _to_M_sys(G_bulk, r_bulk, max(1, n_probes), tau_mean)
    G_bulk_M = C_bm.T @ G_bulk @ C_bm
    r_bulk_M = C_bm.T @ r_bulk
    y_energy_minus_v = float(G_bulk[0, 0] - v)
    def _is_circuit_stable(cir, c_ref: np.ndarray) -> bool:
        st = cir.storage
        # Guard against near-H_{d-1} catastrophic cancellation (large shift / readout coeffs)
        vals = [st.get("shift", 0.0), st.get("leading", 0.0), st.get("cubic_root", 0.0)]
        for k in ("factors", "readout8", "remainder", "delta", "affine"):
            if k in st:
                vals.extend(st[k])
        if not np.all(np.isfinite(vals)) or max(abs(float(x)) for x in vals) > 1e4:
            return False
        t_chk = np.linspace(-1.0, 1.0, 65)
        y_c = t_chk + float(st["shift"])
        y2 = y_c * y_c
        y4 = y2 * y2
        r_f, l_f, m_f, n_f = st["factors"]
        b0, b1, b2, b4 = st["readout8"]
        q_v = (y4 + r_f * y2 + m_f * y_c) * (y4 + l_f * y2 + n_f * y_c) + b0 + b1 * y_c + b2 * y2 + b4 * y4
        if st["degree"] == 8:
            g_v = float(st["leading"]) * q_v
        elif st["degree"] == 12:
            a0, a1, a2 = st["remainder"]
            g_v = float(st["leading"]) * ((y4 + float(st["cubic_root"]) * y_c) * q_v + a0 + a1 * y_c + a2 * y2)
        else:
            return True
        ref_v = ch.chebval(t_chk, c_ref)
        err = float(np.max(np.abs(g_v - ref_v))) / max(1.0, float(np.max(np.abs(ref_v))))
        return err < 1e-5

    def _compile_single_tier(nm: str, m_low: int, d_low: int, c_pad: np.ndarray):
        if nm == "scalar":
            return c_pad, {"kind": "const", "power": [float(c_pad[0])]}
        if m_low in (0, 1, 2):
            return c_pad, compile_low_tier_graph(c_pad[: d_low + 1], M, m_low)
        if nm in ("m3_p8", "m4_p12"):
            c_use = c_pad[: d_low + 1].copy()
            try:
                cir = pc._compile_projection(c_use, M)
                if _is_circuit_stable(cir, c_use):
                    out_c = np.zeros(max_deg + 1, dtype=np.float64)
                    out_c[: len(cir.coefficients)] = cir.coefficients
                    return out_c, cir.storage
            except Exception:
                pass
            # Near codimension-1 singular hyperplane H_{d-1}: apply minimal SURE-optimal leading-coefficient perturbation
            base_norm = max(float(np.linalg.norm(c_use)), 1e-6)
            best_cir, best_sure = None, np.inf
            for eta_rel in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 8e-2):
                for sgn in (1.0, -1.0):
                    c_try = c_use.copy()
                    c_try[-1] += sgn * eta_rel * base_norm
                    try:
                        cir_t = pc._compile_projection(c_try, M)
                        if _is_circuit_stable(cir_t, c_try):
                            ct_pad = np.zeros(max_deg + 1, dtype=np.float64)
                            ct_pad[: len(cir_t.coefficients)] = cir_t.coefficients
                            sc = float(ct_pad @ (G_M @ ct_pad) - 2.0 * (ct_pad @ r_M))
                            if sc < best_sure:
                                best_sure, best_cir = sc, cir_t
                    except Exception:
                        continue
                if best_cir is not None:
                    break
            if best_cir is not None:
                out_c = np.zeros(max_deg + 1, dtype=np.float64)
                out_c[: len(best_cir.coefficients)] = best_cir.coefficients
                return out_c, best_cir.storage
            # Ultimate safe fallback to centered m=2 quartic if completely degenerate
            c_q = np.zeros(max_deg + 1, dtype=np.float64)
            c_q[:5] = full_vecs["m2_p4"][2][:5]
            return c_q, compile_low_tier_graph(c_q[:5], M, 2)
        raise ValueError(nm)

    full_vecs = _solve_closed_vectors(G_M, r_M, max_deg, conic)
    tier_sure = {}
    compiled_c16 = None
    if conic is not None and mode == "p16":
        mode = "p12"

    if mode != "auto":
        key_map = {"scalar": "scalar", "p1": "m0_p1", "p2": "m1_p2", "p4": "m2_p4", "p8": "m3_p8", "p12": "m4_p12", "p16": "m4_p16"}
        sel_key = key_map[mode]
        for k_nm, (_, _, c_vec) in full_vecs.items():
            tier_sure[k_nm] = y_energy_minus_v + float(c_vec @ (G_bulk_M @ c_vec) - 2.0 * (c_vec @ r_bulk_M))
        if sel_key == "m4_p16":
            c16 = np.linalg.solve(G_M, r_M)
            R16 = linalg.cholesky(G_M, lower=False, check_finite=False)
            g16, c16_fit, _ = fit_compressed_c16(c16, R16, M)
            r16_obj = float(c16_fit @ (G_M @ c16_fit) - 2.0 * (c16_fit @ r_M))
            _, _, c12_vec = full_vecs["m4_p12"]
            r12_obj = float(c12_vec @ (G_M @ c12_vec) - 2.0 * (c12_vec @ r_M))
            if not p16_compare_p12 or r16_obj <= r12_obj:
                compiled_c16 = (4, c16_fit, g16)
                tier_sure["m4_p16"] = y_energy_minus_v + float(c16_fit @ (G_bulk_M @ c16_fit) - 2.0 * (c16_fit @ r_bulk_M))
            else:
                sel_key = "m4_p12"
                tier_sure["m4_p16"] = tier_sure["m4_p12"]
    else:
        if not exact_traces and n_probes >= 4 and conic is None:
            GA_M, rA_M = _to_M_sys(G_A, r_A, half, np.mean(tau_probes[:half], axis=0))
            GB_M, rB_M = _to_M_sys(G_B, r_B, n_probes - half, np.mean(tau_probes[half:], axis=0))
            GA_bM, rA_bM = C_bm.T @ G_A @ C_bm, C_bm.T @ r_A
            GB_bM, rB_bM = C_bm.T @ G_B @ C_bm, C_bm.T @ r_B
            const_A = float(G_A[0, 0] - v)
            const_B = float(G_B[0, 0] - v)
            vecs_A = _solve_closed_vectors(GA_M, rA_M, max_deg, conic)
            vecs_B = _solve_closed_vectors(GB_M, rB_M, max_deg, conic)
            c16_A = np.linalg.solve(GA_M, rA_M)
            c16_B = np.linalg.solve(GB_M, rB_M)
            if split_fits is not None:
                split_fits.update({key: c for key, (_, _, c) in vecs_A.items()}, reference16=c16_A)
            r_lb16 = 0.5 * (
                const_B + float(c16_A @ (GB_bM @ c16_A) - 2.0 * (c16_A @ rB_bM))
                + const_A + float(c16_B @ (GA_bM @ c16_B) - 2.0 * (c16_B @ rA_bM))
            )
            for k_nm in full_vecs:
                _, _, cA = vecs_A[k_nm]
                _, _, cB = vecs_B[k_nm]
                tier_sure[k_nm] = 0.5 * (
                    const_B + float(cA @ (GB_bM @ cA) - 2.0 * (cA @ rB_bM))
                    + const_A + float(cB @ (GA_bM @ cB) - 2.0 * (cB @ rA_bM))
                )
        else:
            c16_full = np.linalg.solve(G_M, r_M) if conic is None else full_vecs["m4_p12"][2]
            r_lb16 = y_energy_minus_v + float(c16_full @ (G_bulk_M @ c16_full) - 2.0 * (c16_full @ r_bulk_M))
            for k_nm, (_, _, c_vec) in full_vecs.items():
                tier_sure[k_nm] = y_energy_minus_v + float(c_vec @ (G_bulk_M @ c_vec) - 2.0 * (c_vec @ r_bulk_M))

        sel_key = _select_cv_tier(tier_sure, r_lb16, max_deg >= 16 and conic is None)
        if sel_key == "m4_p16":
            c16 = np.linalg.solve(G_M, r_M)
            R16 = linalg.cholesky(G_M, lower=False, check_finite=False)
            g16, c16_fit, _ = fit_compressed_c16(c16, R16, M)
            r16_obj = float(c16_fit @ (G_M @ c16_fit) - 2.0 * (c16_fit @ r_M))
            _, _, c12_vec = full_vecs["m4_p12"]
            r12_obj = float(c12_vec @ (G_M @ c12_vec) - 2.0 * (c12_vec @ r_M))
            if r16_obj <= r12_obj:
                compiled_c16 = (4, c16_fit, g16)
                tier_sure["m4_p16"] = y_energy_minus_v + float(c16_fit @ (G_bulk_M @ c16_fit) - 2.0 * (c16_fit @ r_bulk_M))
                sel_key = "m4_p16"
            else:
                tier_sure["m4_p16"] = tier_sure["m4_p12"]
                sel_key = "m4_p12"

    if sel_key == "m4_p16":
        sel_m, sel_c, sel_graph = compiled_c16
    else:
        m_low, d_low, c_pad = full_vecs[sel_key]
        sel_c, sel_graph = _compile_single_tier(sel_key, m_low, d_low, c_pad)
        sel_m = m_low

    c_bulk_equiv = C_bm @ sel_c
    norm_div_est = float(c_bulk_equiv @ div_basis_b)
    t_solve_ms = (perf_counter() - t2) * 1e3
    t_total_cal_ms = (perf_counter() - t_start) * 1e3

    return ChebSteinResult(
        M=M,
        B_hat=B_hat,
        v_used=v,
        selected_tier=sel_key,
        selected_m=sel_m,
        c_cheb=sel_c,
        graph=sel_graph,
        tier_sure=tier_sure,
        timings_ms={"edge_ms": t_edge_ms, "probes_ms": t_probes_ms, "solve_ms": t_solve_ms, "total_cal_ms": t_total_cal_ms},
        norm_div_est=norm_div_est,
        deployed_bulk_sure=y_energy_minus_v + float(sel_c @ (G_bulk_M @ sel_c - 2.0 * r_bulk_M)),
        G_M=G_M,
        r_M=r_M,
        tau_mean=tau_mean,
    )


def estimate_edge_fast(Y_f: np.ndarray, rng: np.random.Generator, steps: int = 8) -> float:
    nc = Y_f.shape[1]
    q = np.asfortranarray(rng.standard_normal((nc, 2)))
    q, _ = linalg.qr(q, mode="economic", check_finite=False)
    for step in range(steps):
        yq = blas.dgemm(1.0, Y_f, q)
        if step == steps - 1:
            return 1.015 * float(linalg.svdvals(yq, check_finite=False)[0])
        ztyq = blas.dgemm(1.0, Y_f, yq, trans_a=True)
        q, _ = linalg.qr(ztyq, mode="economic", check_finite=False)
    raise RuntimeError("Unreachable")


def _probe_moments_cpu(Y_f, B_hat, Q, max_deg):
    nr, nc = Y_f.shape
    n_probes = Q.shape[1]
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
    if max_deg >= 1:
        tau_probes[:, 1] = np.sum(U_list[0] * U_list[1], axis=0) / nr
    for k in range(2, max_deg + 1):
        a = k // 2
        b = k - a
        tau_probes[:, k] = 2.0 * (np.sum(U_list[a] * U_list[b], axis=0) / nr) - tau_probes[:, b - a]

    V_stack = np.asarray(V_list)
    V_flat = V_stack.reshape(max_deg + 1, nc * n_probes)
    G_bulk = (V_flat @ V_flat.T) / (nr * n_probes)
    if n_probes >= 4:
        half = n_probes // 2
        VA = V_stack[:, :, :half].reshape(max_deg + 1, nc * half)
        VB = V_stack[:, :, half:].reshape(max_deg + 1, nc * (n_probes - half))
        G_A = (VA @ VA.T) / (nr * half)
        G_B = (VB @ VB.T) / (nr * (n_probes - half))
    else:
        G_A, G_B = G_bulk, G_bulk
    return G_bulk, tau_probes, G_A, G_B


def calibrate_cheb_stein(
    Y: np.ndarray,
    v: float,
    n_probes: int = 16,
    max_deg: int = 16,
    beta: float = 1.0 / 99.0,
    guard_ratio: float = 1.12,
    kappa_reg: float = 0.35,
    seed: int = 20261208,
    mode: str = "auto",
    conic: str | None = None,
    use_ustat: bool = True,
    use_exterior: bool = True,
    use_damping: bool = True,
    exact_traces: bool = False,
    *,
    match_probe_edge: bool = False,
    p16_compare_p12: bool = True,
) -> ChebSteinResult:
    if not exact_traces and n_probes < 2:
        raise ValueError("Cheb-SURE requires at least two probes")
    t_start = perf_counter()
    transposed = Y.shape[0] > Y.shape[1]
    Y_f = np.asfortranarray(Y.T if transposed else Y, dtype=np.float64)
    nr, nc = Y_f.shape
    rng = np.random.default_rng(seed)

    t0 = perf_counter()
    if exact_traces:
        s_all = linalg.svdvals(Y_f, check_finite=False)
        B_hat = (estimate_edge_fast(Y_f, rng, steps=8) if match_probe_edge
                 else 1.002 * float(s_all[0]))
    else:
        B_hat = estimate_edge_fast(Y_f, rng, steps=8)
    t_edge_ms = (perf_counter() - t0) * 1e3

    t1 = perf_counter()
    if exact_traces:
        t_eigs = 2.0 * (s_all / B_hat) ** 2 - 1.0
        V_eigs = ch.chebvander(t_eigs, max_deg)
        tau_probes = np.mean(V_eigs, axis=0)[None, :]
        G_bulk = ((V_eigs * (s_all[:, None] ** 2)).T @ V_eigs) / nr
        G_A, G_B = G_bulk, G_bulk
    else:
        Q = np.asfortranarray(rng.choice([-1.0, 1.0], size=(nr, n_probes)))
        G_bulk, tau_probes, G_A, G_B = _probe_moments_cpu(Y_f, B_hat, Q, max_deg)
    t_probes_ms = (perf_counter() - t1) * 1e3

    return _solve_from_moments(
        G_bulk, tau_probes, G_A, G_B, B_hat, v, nr, nc, n_probes, max_deg,
        beta, guard_ratio, kappa_reg, mode, conic, use_ustat, use_exterior, use_damping,
        exact_traces, t_edge_ms, t_probes_ms, t_start, p16_compare_p12=p16_compare_p12,
    )


def apply_cheb_stein(Y: np.ndarray, res: ChebSteinResult) -> np.ndarray:
    return krn.cpu_poly_apply(Y, res.M, res.graph)


# ---------------------------------------------------------------------------
# 5. CUDA GPU Chebyshev-Stein Calibration & Evaluation (FP64 Single-Triangle + FP32)
# ---------------------------------------------------------------------------
def gpu_calibrate_cheb_stein(
    Y_gpu,
    v: float,
    n_probes: int = 16,
    max_deg: int = 16,
    beta: float = 1.0 / 99.0,
    guard_ratio: float = 1.12,
    kappa_reg: float = 0.35,
    seed: int = 20261208,
    mode: str = "auto",
    conic: str | None = None,
    use_ustat: bool = True,
    use_exterior: bool = True,
    use_damping: bool = True,
) -> ChebSteinResult:
    """CUDA-native Chebyshev-Stein calibration: GPU block power + GPU Chebyshev probes -> tiny 17x17 CPU solve."""
    if n_probes < 2:
        raise ValueError('Cheb-SURE requires at least two probes')
    assert torch is not None
    dev = Y_gpu.device
    dtype = Y_gpu.dtype
    torch.cuda.synchronize(dev)
    t_start = perf_counter()

    Y_use = Y_gpu.T.contiguous() if Y_gpu.shape[0] > Y_gpu.shape[1] else Y_gpu
    nr, nc = Y_use.shape
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    # 1. GPU 2-column block power iteration -> B_hat
    t0 = perf_counter()
    q = torch.randn((nc, 2), generator=gen, dtype=dtype, device=dev)
    q, _ = torch.linalg.qr(q, mode="reduced")
    for step in range(8):
        yq = Y_use @ q
        if step == 7:
            B_hat = 1.015 * float(torch.linalg.svdvals(yq)[0].item())
            break
        q, _ = torch.linalg.qr(Y_use.T @ yq, mode="reduced")
    torch.cuda.synchronize(dev)
    t_edge_ms = (perf_counter() - t0) * 1e3

    # 2. GPU Chebyshev block recurrence -> guaranteed-PSD G_bulk + doubled trace moments
    t1 = perf_counter()
    Q_mat = (torch.randint(0, 2, (nr, n_probes), generator=gen, device=dev, dtype=torch.int8) * 2 - 1).to(dtype)
    scale_t = 2.0 / (B_hat * B_hat)
    U_list = [None] * (max_deg + 1)
    V_list = [None] * (max_deg + 1)
    U_list[0] = Q_mat
    V_list[0] = Y_use.T @ Q_mat
    for k in range(1, max_deg + 1):
        w_tmp = Y_use @ V_list[k - 1]
        tu_prev = scale_t * w_tmp - U_list[k - 1]
        U_k = tu_prev if k == 1 else (2.0 * tu_prev - U_list[k - 2])
        U_list[k] = U_k
        V_list[k] = Y_use.T @ U_k

    tau_g = torch.empty((n_probes, max_deg + 1), dtype=torch.float64, device=dev)
    tau_g[:, 0] = 1.0
    if max_deg >= 1:
        tau_g[:, 1] = torch.sum(U_list[0].to(torch.float64) * U_list[1].to(torch.float64), dim=0) / nr
    for k in range(2, max_deg + 1):
        a = k // 2
        b = k - a
        ip = torch.sum(U_list[a].to(torch.float64) * U_list[b].to(torch.float64), dim=0) / nr
        tau_g[:, k] = 2.0 * ip - tau_g[:, b - a]

    V_stack = torch.stack(V_list, dim=0)  # (d+1, nc, n_probes)
    V_flat = V_stack.reshape(max_deg + 1, nc * n_probes)
    G_bulk_g = (V_flat @ V_flat.T).to(torch.float64) / (nr * n_probes)
    if n_probes >= 4:
        half = n_probes // 2
        VA = V_stack[:, :, :half].reshape(max_deg + 1, nc * half)
        VB = V_stack[:, :, half:].reshape(max_deg + 1, nc * (n_probes - half))
        GA_g = (VA @ VA.T).to(torch.float64) / (nr * half)
        GB_g = (VB @ VB.T).to(torch.float64) / (nr * (n_probes - half))
    else:
        GA_g, GB_g = G_bulk_g, G_bulk_g

    # Single tiny <4 KB host transfer
    G_bulk = G_bulk_g.cpu().numpy()
    G_A = GA_g.cpu().numpy()
    G_B = GB_g.cpu().numpy()
    tau_probes = tau_g.cpu().numpy()
    torch.cuda.synchronize(dev)
    t_probes_ms = (perf_counter() - t1) * 1e3

    return _solve_from_moments(
        G_bulk, tau_probes, G_A, G_B, B_hat, v, nr, nc, n_probes, max_deg,
        beta, guard_ratio, kappa_reg, mode, conic, use_ustat, use_exterior, use_damping,
        False, t_edge_ms, t_probes_ms, t_start,
    )


def _gpu_add_diag_any(mat, c: float):
    if c == 0.0:
        return mat
    out = mat.clone()
    out.diagonal().add_(c)
    return out


def gpu_poly_apply_generic(Y_gpu, M: float, program: dict):
    """Generic PyTorch GPU polynomial evaluator supporting BOTH float32 and float64 for all circuit formats."""
    if Y_gpu.shape[0] > Y_gpu.shape[1]:
        return gpu_poly_apply_generic(Y_gpu.T, M, program).T
    kind = program.get("kind", "circuit_storage")
    scale2 = 2.0 / (M * M)
    if kind == "const":
        return float(program["power"][0]) * Y_gpu
    if kind == "affine":
        a0, a1 = program["power"]
        t = _gpu_add_diag_any(scale2 * (Y_gpu @ Y_gpu.T), -1.0)
        return _gpu_add_diag_any(float(a1) * t, float(a0)) @ Y_gpu
    if kind == "square":
        c0, c1, c2 = program["power"]
        h = float(program.get("shift", 0.0))
        t = _gpu_add_diag_any(scale2 * (Y_gpu @ Y_gpu.T), h - 1.0)
        t2 = t @ t
        return _gpu_add_diag_any(float(c1) * t + float(c2) * t2, float(c0)) @ Y_gpu
    if kind == "quartic":
        c = program["power"]
        h = float(program.get("shift", 0.0))
        t = _gpu_add_diag_any(scale2 * (Y_gpu @ Y_gpu.T), h - 1.0)
        t2 = t @ t
        z2 = float(c[4]) * (t2 @ t2) if abs(c[3]) <= 1e-12 else t2 @ (float(c[3]) * t + float(c[4]) * t2)
        return _gpu_add_diag_any(float(c[1]) * t + float(c[2]) * t2 + z2, float(c[0])) @ Y_gpu
    if program.get("mode", "standard") == "standard" and program.get("degree") in (8, 12, 16):
        t = _gpu_add_diag_any(scale2 * (Y_gpu @ Y_gpu.T), float(program["shift"]) - 1.0)
        y2 = t @ t
        y4 = y2 @ y2
        r, l_f, m_f, n_f = program["factors"]
        b0, b1, b2, b4 = program["readout8"]
        q = _gpu_add_diag_any(
            (y4 + float(r) * y2 + float(m_f) * t) @ (y4 + float(l_f) * y2 + float(n_f) * t)
            + float(b1) * t + float(b2) * y2 + float(b4) * y4,
            float(b0),
        )
        deg = program["degree"]
        if deg == 8:
            gain = float(program["leading"]) * q
        elif deg == 12:
            a0, a1, a2 = program["remainder"]
            z4 = (y4 + float(program["cubic_root"]) * t) @ q
            gain = float(program["leading"]) * _gpu_add_diag_any(z4 + float(a1) * t + float(a2) * y2, float(a0))
        else:
            s_d, t_d, u_d = program["delta"]
            a0, a1, a2, a4 = program["affine"]
            lead = float(program["leading"])
            d_mat = float(s_d) * y4 + float(t_d) * y2 + float(u_d) * t
            z4 = (q - d_mat) @ (q + d_mat)
            gain = _gpu_add_diag_any(
                lead * z4 + lead * float(s_d * s_d) * q + float(a1) * t + float(a2) * y2 + float(a4) * y4,
                float(a0),
            )
        return gain @ Y_gpu
    raise ValueError(f"Unsupported GPU program: {program}")


def gpu_apply_cheb_stein(Y_gpu, res: ChebSteinResult, single_triangle: bool = True):
    if Y_gpu.dtype == torch.float64 and single_triangle:
        return krn.gpu_poly_apply(Y_gpu, res.M, res.graph, single_triangle=True)
    return gpu_poly_apply_generic(Y_gpu, res.M, res.graph)


def gpu_bbp_evd_denoise(Y_gpu, v: float, alpha_exp: float = 0.5, single_triangle: bool = True):
    """100% GPU-native BBP-EVD blind RIE (single-triangle cublasDsyrk_v2 in FP64 + cuSOLVER DSYEVD/SSYEVD)."""
    if Y_gpu.shape[0] > Y_gpu.shape[1]:
        return gpu_bbp_evd_denoise(Y_gpu.T, v, alpha_exp=alpha_exp, single_triangle=single_triangle).T
    nr, nc = Y_gpu.shape
    gamma_n = nr / nc
    use_tri = (Y_gpu.dtype == torch.float64) and single_triangle
    if use_tri:
        g_upper = krn.gpu_sym_syrk(Y_gpu, alpha=1.0, mirror=False)
        w, u_mat = torch.linalg.eigh(g_upper, UPLO="U")
    else:
        g_mat = Y_gpu @ Y_gpu.T
        w, u_mat = torch.linalg.eigh(g_mat)
    lam = torch.clamp_min(w, 0.0)
    s = torch.sqrt(lam)
    eta = torch.clamp_min(lam, 0.25 * v) * (nr ** (-alpha_exp))
    diff = lam.unsqueeze(0) - lam.unsqueeze(1)
    denom = diff * diff + (eta * eta).unsqueeze(1)
    diff.fill_diagonal_(0.0)
    gl_real = torch.sum(diff / denom, dim=1) / nr
    f_hat = torch.clamp_min(s * (1.0 + 2.0 * gamma_n * v * gl_real) - (1.0 - gamma_n) * v / torch.clamp_min(s, 1e-12), 0.0)
    gain = f_hat / torch.clamp_min(s, 1e-30)
    if use_tri:
        w_fac = u_mat * torch.sqrt(torch.clamp_min(gain, 0.0)).unsqueeze(0)
        h_mat = krn.gpu_sym_syrk(w_fac, alpha=1.0, mirror=True)
        return krn._gpu_sym_right_matmul(h_mat, Y_gpu)
    w_fac = u_mat * torch.sqrt(torch.clamp_min(gain, 0.0)).unsqueeze(0)
    return (w_fac @ w_fac.T) @ Y_gpu


def gpu_gesvd_bbp_denoise(Y_gpu, v: float, alpha_exp: float = 0.5):
    """100% GPU-native blind BBP via fastest exact cuSOLVER SVD driver='gesvd'."""
    if Y_gpu.shape[0] > Y_gpu.shape[1]:
        return gpu_gesvd_bbp_denoise(Y_gpu.T, v, alpha_exp=alpha_exp).T
    nr, nc = Y_gpu.shape
    gamma_n = nr / nc
    u_mat, s, vh_mat = torch.linalg.svd(Y_gpu, full_matrices=False, driver="gesvd")
    lam = s * s
    eta = torch.clamp_min(lam, 0.25 * v) * (nr ** (-alpha_exp))
    diff = lam.unsqueeze(0) - lam.unsqueeze(1)
    denom = diff * diff + (eta * eta).unsqueeze(1)
    diff.fill_diagonal_(0.0)
    gl_real = torch.sum(diff / denom, dim=1) / nr
    f_hat = torch.clamp_min(s * (1.0 + 2.0 * gamma_n * v * gl_real) - (1.0 - gamma_n) * v / torch.clamp_min(s, 1e-12), 0.0)
    return (u_mat * f_hat.unsqueeze(0)) @ vh_mat


def gpu_rsvd64_gd_denoise(Y_gpu, v: float, rank: int = 64, seed: int = 2026):
    """100% GPU-native RSVD64 (Golub-Van Loan R-SVD) + Gavish-Donoho shrinker."""
    if Y_gpu.shape[0] > Y_gpu.shape[1]:
        return gpu_rsvd64_gd_denoise(Y_gpu.T, v, rank=rank, seed=seed).T
    nr, nc = Y_gpu.shape
    gamma_n = nr / nc
    k = min(rank + 8, nr)
    gen = torch.Generator(device=Y_gpu.device)
    gen.manual_seed(seed)
    omega = torch.randn((nc, k), generator=gen, dtype=Y_gpu.dtype, device=Y_gpu.device)
    q_mat, _ = torch.linalg.qr(Y_gpu @ omega, mode="reduced")
    for _ in range(2):
        w_mat, _ = torch.linalg.qr(Y_gpu.T @ q_mat, mode="reduced")
        q_mat, _ = torch.linalg.qr(Y_gpu @ w_mat, mode="reduced")
    b_mat = q_mat.T @ Y_gpu  # (k, nc)
    # Golub-Van Loan R-SVD: thin QR of B^T (nc x k) -> tiny k x k SVD
    q_b, r_b = torch.linalg.qr(b_mat.T, mode="reduced")
    u_r, s_sub, vh_r = torch.linalg.svd(r_b.T, full_matrices=False, driver="gesvd")
    r_use = min(rank, len(s_sub))
    sig = float(np.sqrt(v))
    y = s_sub[:r_use] / sig
    edge = 1.0 + float(np.sqrt(gamma_n))
    f_vals = torch.where(
        y > edge,
        (sig / torch.clamp_min(y, 1e-12)) * torch.sqrt(torch.clamp_min((y * y - 1.0 - gamma_n) ** 2 - 4.0 * gamma_n, 0.0)),
        torch.zeros_like(y),
    )
    u_full = q_mat @ u_r[:, :r_use]
    v_full = q_b @ vh_r[:r_use, :].T
    return (u_full * f_vals.unsqueeze(0)) @ v_full.T


# ---------------------------------------------------------------------------
# 6. Experimental Track (Suite E4): MP-Gated Rank-r Spike Deflation + Bulk Cheb-SURE
# ---------------------------------------------------------------------------
def hybrid_spike_bulk_denoise(
    Y: np.ndarray,
    v: float,
    r_spike: int = 16,
    p_over: int = 8,
    q_power: int = 2,
    n_probes: int = 16,
    bulk_mode: str = "p4",
    seed: int = 20261208,
) -> tuple[np.ndarray, dict]:
    t0 = perf_counter()
    transposed = Y.shape[0] > Y.shape[1]
    Y_f = np.asfortranarray(Y.T if transposed else Y, dtype=np.float64)
    nr, nc = Y_f.shape
    gamma_n = nr / nc
    rng = np.random.default_rng(seed)

    t_sp0 = perf_counter()
    k_sk = min(r_spike + p_over, nr)
    Omega = np.asfortranarray(rng.standard_normal((nc, k_sk)))
    Q_sk = linalg.qr(blas.dgemm(1.0, Y_f, Omega), mode="economic", check_finite=False)[0]
    for _ in range(q_power):
        W_sk = linalg.qr(blas.dgemm(1.0, Y_f, Q_sk, trans_a=True), mode="economic", check_finite=False)[0]
        Q_sk = linalg.qr(blas.dgemm(1.0, Y_f, W_sk), mode="economic", check_finite=False)[0]
    B_sk = blas.dgemm(1.0, Q_sk, Y_f, trans_a=True)
    u_b, s_sk, vt_sk = linalg.svd(B_sk, full_matrices=False, check_finite=False)

    s_mp = np.sqrt(v) * (1.0 + np.sqrt(gamma_n))
    edge_thr = s_mp * (1.0 + 0.5 / np.sqrt(nr))
    r_def = int(np.sum(s_sk[:r_spike] > edge_thr))

    if r_def == 0:
        t_spike_ms = (perf_counter() - t_sp0) * 1e3
        bulk_fit = calibrate_cheb_stein(Y_f, v=v, n_probes=n_probes, max_deg=8, mode=bulk_mode, seed=seed + 17)
        t_bulk_ev0 = perf_counter()
        X_hat = apply_cheb_stein(Y_f, bulk_fit)
        t_bulk_eval_ms = (perf_counter() - t_bulk_ev0) * 1e3
        t_total_ms = (perf_counter() - t0) * 1e3
        return (X_hat.T if transposed else X_hat), {
            "r_spike": 0, "bulk_m": bulk_fit.selected_m, "spike_ms": t_spike_ms,
            "bulk_cal_ms": bulk_fit.timings_ms["total_cal_ms"], "bulk_eval_ms": t_bulk_eval_ms, "total_ms": t_total_ms,
        }

    U_r = np.asfortranarray(Q_sk @ u_b[:, :r_def])
    s_r = s_sk[:r_def]
    Vt_r = np.asfortranarray(vt_sk[:r_def, :])
    Y_perp = Y_f - blas.dgemm(1.0, np.asfortranarray(U_r * s_r[None, :]), Vt_r)
    t_spike_ms = (perf_counter() - t_sp0) * 1e3

    bulk_fit = calibrate_cheb_stein(Y_perp, v=v, n_probes=n_probes, max_deg=8, mode=bulk_mode, seed=seed + 17)
    t_bulk_ev0 = perf_counter()
    X_bulk = apply_cheb_stein(Y_perp, bulk_fit)
    t_bulk_eval_ms = (perf_counter() - t_bulk_ev0) * 1e3

    ks = np.arange(len(bulk_fit.tau_mean))
    tau_perp = (nr * bulk_fit.tau_mean - r_def * ((-1.0) ** ks)) / max(nr - r_def, 1)
    tau_perp[0] = 1.0

    lam_r = s_r * s_r
    eta_r = np.maximum(lam_r, 0.25 * v) * (nr ** (-0.5))
    eta_bulk = np.where(s_r > 1.05 * bulk_fit.B_hat, 1e-4 * lam_r, eta_r)
    gl_bulk = complex_cheb_stieltjes(lam_r + 1j * eta_bulk, tau_perp, bulk_fit.B_hat).real

    diff = lam_r[None, :] - lam_r[:, None]
    denom = diff * diff + (eta_r[:, None] ** 2)
    np.fill_diagonal(diff, 0.0)
    gl_sp = np.sum(diff / denom, axis=1) / nr

    gl_full = ((nr - r_def) / nr) * gl_bulk + gl_sp
    f_r = s_r * (1.0 + 2.0 * gamma_n * v * gl_full) - (1.0 - gamma_n) * v / np.maximum(s_r, 1e-12)
    f_r = np.clip(f_r, 0.0, s_r)

    X_hat = X_bulk + blas.dgemm(1.0, np.asfortranarray(U_r * f_r[None, :]), Vt_r)
    t_total_ms = (perf_counter() - t0) * 1e3
    return (X_hat.T if transposed else X_hat), {
        "r_spike": r_def, "bulk_m": bulk_fit.selected_m, "spike_ms": t_spike_ms,
        "bulk_cal_ms": bulk_fit.timings_ms["total_cal_ms"], "bulk_eval_ms": t_bulk_eval_ms, "total_ms": t_total_ms,
    }


# ---------------------------------------------------------------------------
# 7. Fair Prior-Free CPU Baselines (Identical (Y, v) Input)
# ---------------------------------------------------------------------------
def bbp_evd_denoise(Y: np.ndarray, v: float, alpha_exp: float = 0.5) -> tuple[np.ndarray, float]:
    t0 = perf_counter()
    transposed = Y.shape[0] > Y.shape[1]
    obs = np.asfortranarray(Y.T if transposed else Y, dtype=np.float64)
    nr, nc = obs.shape
    gamma_n = nr / nc
    g_upper = blas.dsyrk(1.0, obs, lower=0)
    w, u_mat = linalg.eigh(g_upper, lower=False, driver="evd", check_finite=False, overwrite_a=True)
    lam = np.maximum(0.0, w)
    s = np.sqrt(lam)
    eta = np.maximum(lam, 0.25 * v) * (nr ** (-alpha_exp))
    diff = lam[None, :] - lam[:, None]
    denom = diff * diff + (eta[:, None] ** 2)
    np.fill_diagonal(diff, 0.0)
    gl_real = np.sum(diff / denom, axis=1) / nr
    f_hat = np.maximum(0.0, s * (1.0 + 2.0 * gamma_n * v * gl_real) - (1.0 - gamma_n) * v / np.maximum(s, 1e-12))
    gain = f_hat / np.maximum(s, 1e-300)
    w_fac = np.asfortranarray(u_mat * np.sqrt(np.maximum(0.0, gain)))
    h_mat = krn.fast_mirror(blas.dsyrk(1.0, w_fac, lower=0))
    X_hat = blas.dgemm(1.0, h_mat, obs)
    dt_ms = (perf_counter() - t0) * 1e3
    return (X_hat.T if transposed else X_hat), dt_ms


def gesdd_bbp_denoise(Y: np.ndarray, v: float, alpha_exp: float = 0.5) -> tuple[np.ndarray, float]:
    t0 = perf_counter()
    transposed = Y.shape[0] > Y.shape[1]
    obs = np.asfortranarray(Y.T if transposed else Y, dtype=np.float64)
    nr, nc = obs.shape
    gamma_n = nr / nc
    u_mat, s, vt_mat = linalg.svd(obs, full_matrices=False, lapack_driver="gesdd", check_finite=False)
    lam = s * s
    eta = np.maximum(lam, 0.25 * v) * (nr ** (-alpha_exp))
    diff = lam[None, :] - lam[:, None]
    denom = diff * diff + (eta[:, None] ** 2)
    np.fill_diagonal(diff, 0.0)
    gl_real = np.sum(diff / denom, axis=1) / nr
    f_hat = np.maximum(0.0, s * (1.0 + 2.0 * gamma_n * v * gl_real) - (1.0 - gamma_n) * v / np.maximum(s, 1e-12))
    X_hat = blas.dgemm(1.0, np.asfortranarray(u_mat * f_hat[None, :]), np.asfortranarray(vt_mat))
    dt_ms = (perf_counter() - t0) * 1e3
    return (X_hat.T if transposed else X_hat), dt_ms


def gd_rect_shrinker(s_obs: np.ndarray, v: float, gamma_n: float = 1.0) -> np.ndarray:
    s = np.asarray(s_obs, dtype=np.float64)
    sig = np.sqrt(v)
    y = s / sig
    edge = 1.0 + np.sqrt(gamma_n)
    out = np.zeros_like(y)
    keep = y > edge
    if np.any(keep):
        yk = y[keep]
        out[keep] = (sig / yk) * np.sqrt(np.maximum((yk * yk - 1.0 - gamma_n) ** 2 - 4.0 * gamma_n, 0.0))
    return out


def gd_evd_denoise(Y: np.ndarray, v: float) -> tuple[np.ndarray, float]:
    t0 = perf_counter()
    nr, nc = (Y.shape[0], Y.shape[1]) if Y.shape[0] <= Y.shape[1] else (Y.shape[1], Y.shape[0])
    X_hat = krn.cpu_evd_apply(Y, lambda s: gd_rect_shrinker(s, v, nr / nc))
    return X_hat, (perf_counter() - t0) * 1e3


def rsvd64_denoise(Y: np.ndarray, v: float, rank: int = 64, seed: int = 2026) -> tuple[np.ndarray, float]:
    t0 = perf_counter()
    transposed = Y.shape[0] > Y.shape[1]
    obs = np.asfortranarray(Y.T if transposed else Y, dtype=np.float64)
    nr, nc = obs.shape
    gamma_n = nr / nc
    rng = np.random.default_rng(seed)
    k = min(rank + 8, nr)
    Omega = np.asfortranarray(rng.standard_normal((nc, k)))
    Q = linalg.qr(blas.dgemm(1.0, obs, Omega), mode="economic", check_finite=False)[0]
    for _ in range(2):
        W = linalg.qr(blas.dgemm(1.0, obs, Q, trans_a=True), mode="economic", check_finite=False)[0]
        Q = linalg.qr(blas.dgemm(1.0, obs, W), mode="economic", check_finite=False)[0]
    B = blas.dgemm(1.0, Q, obs, trans_a=True)
    u, s, vt = linalg.svd(B, full_matrices=False, check_finite=False)
    r_use = min(rank, len(s))
    f = gd_rect_shrinker(s[:r_use], v, gamma_n)
    X_hat = blas.dgemm(1.0, np.asfortranarray((Q @ u[:, :r_use]) * f[None, :]), np.asfortranarray(vt[:r_use, :]))
    dt_ms = (perf_counter() - t0) * 1e3
    return (X_hat.T if transposed else X_hat), dt_ms


def genie_overlap_mse(X: np.ndarray, Y: np.ndarray) -> float:
    nr = min(X.shape)
    if X.shape[0] > X.shape[1]:
        X, Y = X.T, Y.T
    U, _, Vt = linalg.svd(Y, full_matrices=False, check_finite=False)
    alpha = np.sum(U * (X @ Vt.T), axis=0)
    return float((np.sum(X * X) - np.sum(alpha * alpha)) / nr)


def exact_poly_divergence_norm(Y: np.ndarray, M: float, c_cheb: np.ndarray) -> float:
    """Exact singular-frame normalized Stein divergence (1/(N_r * N)) * div(F_p(Y)) for Theorem 1/E6 verification."""
    if Y.shape[0] > Y.shape[1]:
        Y = Y.T
    nr, nc = Y.shape
    s = linalg.svdvals(Y, check_finite=False)
    t_s = 2.0 * (s / M) ** 2 - 1.0
    p_t = ch.chebval(t_s, c_cheb)
    gp = s * p_t
    gp_der = p_t + (4.0 * (s ** 2) / (M ** 2)) * ch.chebval(t_s, ch.chebder(c_cheb))
    div_ref = float(np.sum(gp_der + (nc - nr) * p_t))
    # Pair both signed singular-value quotients through x = s^2. For
    # coincident or clustered x use the polynomial divided-difference recurrence.
    i_idx, j_idx = np.triu_indices(nr, k=1)
    x = s * s
    gap = x[i_idx] - x[j_idx]
    near = np.abs(gap) <= 1e-5 * M**2
    F = s * gp
    far_i, far_j = i_idx[~near], j_idx[~near]
    pair = np.sum((F[far_i] - F[far_j]) / gap[~near])
    i_idx, j_idx = i_idx[near], j_idx[near]
    t_i, t_j = t_s[i_idx], t_s[j_idx]
    prev, cur = np.zeros_like(t_i), np.ones_like(t_i)
    dp = c_cheb[1] * cur if len(c_cheb) > 1 else prev.copy()
    values_j = ch.chebvander(t_j, len(c_cheb) - 1)
    for k in range(2, len(c_cheb)):
        prev, cur = cur, 2.0 * t_i * cur + 2.0 * values_j[:, k - 1] - prev
        dp += c_cheb[k] * cur
    pair += np.sum(p_t[i_idx] + (2.0 / M**2) * x[j_idx] * dp)
    return (div_ref + 2.0 * pair) / (nr * nc)
