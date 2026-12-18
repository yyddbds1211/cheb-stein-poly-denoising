"""Self-contained RIE reference laws, SLQ-LW blind baseline, and 4-image testbed."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
import numpy as np
from numpy.polynomial import chebyshev as ch
from scipy import fft, linalg
from scipy.linalg import blas
from scipy.optimize import brentq
from scipy.special import roots_legendre

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = lambda limits=None: nullcontext()

import paper_circuits as pc
from paper_circuits import Circuit, _check_expansion, _compile_projection, _fit_degree16, _solve
from rie_laws import _law_newton, _law_rect_map, dense_signal, make_law
import poly_rie_kernels as krn


def _zero_circuit(degree: int, scale: float) -> Circuit:
    if degree == 8:
        gate = dict(degree=8, shift=0.0, leading=0.0, factors=[1.0, -1.0, 0.0, 0.0], readout8=[0.0, 0.0, 0.0, 0.0])
        return Circuit(scale, np.zeros(9), 3, gate)
    if degree == 12:
        gate = dict(
            degree=12, shift=0.0, leading=0.0, cubic_root=0.0, remainder=[0.0, 0.0, 0.0],
            factors=[1.0, -1.0, 0.0, 0.0], readout8=[0.0, 0.0, 0.0, 0.0],
        )
        return Circuit(scale, np.zeros(13), 4, gate)
    gate = dict(
        degree=16, shift=0.0, leading=0.0, factors=[1.0, -1.0, 0.0, 0.0],
        readout8=[0.0, 0.0, 0.0, 0.0], delta=[0.0, 0.0, 0.0], affine=[0.0, 0.0, 0.0, 0.0], evaluations=0,
    )
    return Circuit(scale, np.zeros(17), 4, gate)


def safe_compile_projection(coeff: np.ndarray, scale: float, s_check: np.ndarray) -> Circuit:
    c = np.asarray(coeff, dtype=float).copy()
    deg = len(c) - 1
    if float(np.linalg.norm(c)) <= 1e-13:
        return _zero_circuit(deg, scale)
    try:
        circ = _compile_projection(c, scale)
        if _check_expansion(circ, s_check):
            return circ
    except Exception:
        pass
    base_norm = max(float(np.linalg.norm(c)), 1e-12)
    for eta_rel in (1e-6, 1e-5, 1e-4, 1e-3, 5e-3, 2e-2):
        for sgn in (1.0, -1.0):
            c_try = c.copy()
            c_try[-1] += sgn * eta_rel * base_norm
            try:
                circ = _compile_projection(c_try, scale)
                if _check_expansion(circ, s_check):
                    return circ
            except Exception:
                continue
    return _zero_circuit(deg, scale)


def fit_circuits(s, w, f, scale):
    s, w, f = (np.asarray(values, dtype=float) for values in (s, w, f))
    if float(np.max(np.abs(f))) <= 1e-12:
        return {"p8": _zero_circuit(8, scale), "p12": _zero_circuit(12, scale), "p16": _zero_circuit(16, scale)}, np.zeros(17, dtype=float)
    with threadpool_limits(limits=1):
        coordinate = 2.0 * (s / scale) ** 2 - 1.0
        rw = np.sqrt(w)
        aw = rw * s
        tgt = rw * f
        design = aw[:, None] * ch.chebvander(coordinate, 16)
        p8 = safe_compile_projection(_solve(design[:, :9], tgt), scale, s)
        p12 = safe_compile_projection(_solve(design[:, :13], tgt), scale, s)
        d16 = _solve(design, tgt)
        try:
            p16 = _fit_degree16(d16, coordinate, aw, tgt, s, scale)
        except Exception:
            tgt_pert = tgt + 1e-10 * aw * (coordinate ** 4)
            d16_p = _solve(design, tgt_pert)
            try:
                p16 = _fit_degree16(d16_p, coordinate, aw, tgt_pert, s, scale)
            except Exception:
                p16 = _zero_circuit(16, scale)
    return {"p8": p8, "p12": p12, "p16": p16}, d16


class PowerLawRIELaw:
    """Exact asymptotic RIE shrinker f*(s) for unit-power clean spectrum sigma_i ~ (i + 1.5)^{-alpha}."""

    def __init__(self, alpha: float, n_ref: int = 512, gamma: float = 1.0, v: float = 0.10, guard_ratio: float = 1.12, beta: float = 1.0 / 99.0):
        self.alpha = float(alpha)
        self.n_ref = int(n_ref)
        self.gamma = float(gamma)
        self.v = float(v)
        self.beta = float(beta)
        self.guard_ratio = float(guard_ratio)

        idx = np.arange(1, n_ref + 1, dtype=np.float64)
        raw = (idx + 1.5) ** (-self.alpha)
        scale = np.sqrt(np.mean(raw * raw))
        self.clean_s = raw / scale
        cs2 = self.clean_s * self.clean_s
        csum = np.cumsum(cs2) / np.sum(cs2)
        self.r99 = int(np.searchsorted(csum, 0.99) + 1)
        self.r99_frac = float(self.r99 / n_ref)

        self._x_law = self.clean_s * self.clean_s
        self._x_max = float(np.max(self._x_law))

        lo_u = self._x_max + 1e-8
        hi_u = self._x_max + 8.0 * (1.0 + self._x_max + self.v)
        while self._map(np.array([lo_u]))[1].real[0] >= 0.0:
            lo_u = self._x_max + 0.2 * (lo_u - self._x_max)
        u_top = brentq(lambda t: float(self._map(np.array([t]))[1].real[0]), lo_u, hi_u, xtol=1e-13)
        z_top = float(self._map(np.array([u_top]))[0].real[0])
        self.B = float(np.sqrt(max(z_top, 1e-12)))
        self.S0 = float(self.guard_ratio * self.B)

        self._s_grid = np.linspace(1e-4, 1.35 * self.S0, 2048)
        self._f_grid, self._rho_grid = self._solve_grid_uhp(self._s_grid)

    def _prior_sq(self, u: np.ndarray):
        u_c = np.asarray(u, dtype=complex)
        diff = u_c[:, None] - self._x_law[None, :]
        inv = 1.0 / diff
        return np.mean(inv, axis=1), -np.mean(inv * inv, axis=1)

    def _map(self, u: np.ndarray):
        g, gp = self._prior_sq(u)
        return _law_rect_map(np.asarray(u, dtype=complex), g, gp, self.gamma, self.v)

    def _solve_grid_uhp(self, s_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z_t = s_vals * s_vals
        scale_im = 4.0 * (1.0 + self._x_max + self.v)
        u_cur = z_t + 1j * scale_im
        eta_floor = max(4e-4 * (1.0 + self.v), 1e-4)
        for eta in np.geomspace(scale_im, eta_floor, 26):
            u_cur = _law_newton(self._map, z_t + 1j * eta, u_cur, 20, keep_upper=True)
        g = self._prior_sq(u_cur)[0]
        gl = -g / (1.0 + self.gamma * self.v * g)
        s_safe = np.maximum(s_vals, 1e-12)
        f_out = s_safe * (1.0 + 2.0 * self.gamma * self.v * gl.real) - (1.0 - self.gamma) * self.v / s_safe
        f_out = np.clip(f_out, 0.0, s_safe)
        rho_out = 2.0 * s_safe * np.maximum(gl.imag, 0.0) / np.pi
        return f_out, rho_out

    def oracle(self, singular: np.ndarray) -> np.ndarray:
        pts = np.asarray(singular, dtype=float)
        s = pts.reshape(-1)
        out = np.interp(s, self._s_grid, self._f_grid, left=0.0, right=float(self._f_grid[-1]))
        above = s > self._s_grid[-1]
        if np.any(above):
            out[above] = self._solve_grid_uhp(s[above])[0]
        return out.reshape(pts.shape)



def epanechnikov_stieltjes_real(points, eigenvalues, bandwidths):
    """PV integral of the unit-variance Epanechnikov mixture against 1/(u-x).

    bandwidths[j] is the scale of component j; its support radius is sqrt(5)
    times this scale. Zero bandwidths are interpreted as point masses.
    """
    x = np.atleast_1d(np.asarray(points, dtype=np.float64))
    lam = np.asarray(eigenvalues, dtype=np.float64)
    radius = np.sqrt(5.0) * np.asarray(bandwidths, dtype=np.float64)
    if lam.ndim != 1 or radius.shape != lam.shape or not lam.size or np.any(radius < 0):
        raise ValueError("Expected one nonnegative bandwidth per eigenvalue")
    out = np.empty_like(x)
    for first in range(0, x.size, 256):
        d = lam[None, :] - x[first:first + 256, None]
        a = np.broadcast_to(radius, d.shape)
        near = (a > 0) & (np.abs(d) < 8.0 * a)
        z = -d[near] / a[near]
        factor = (1.0 - z) * (1.0 + z)
        log_term = np.zeros_like(z)
        regular = factor != 0.0
        log_term[regular] = factor[regular] * (
            np.log(np.abs(1.0 - z[regular])) - np.log(np.abs(1.0 + z[regular]))
        )
        values = np.zeros_like(d)
        values[near] = (0.75 / a[near]) * (-2.0 * z + log_term)
        # Outside the kernel support expand 1/(u-x) in even moments. At
        # |z| >= 8 the retained tail is below double precision and avoids
        # cancellation between the two terms of the analytical transform.
        far = ~near & (d != 0.0)
        ratio2 = (a[far] / d[far])**2
        series = np.polynomial.polynomial.polyval(
            ratio2, [3.0 / ((2*k + 1) * (2*k + 3)) for k in range(9)]
        )
        values[far] = series / d[far]
        out[first:first + 256] = np.mean(values, axis=1)
    return out


def lw_epanechnikov_shrinkage(s, v, gamma, *, c_lw=1.0, floor=True):
    """Rectangular RIE using the Hilbert transform from Ledoit?Wolf (2020), Sec. 4."""
    s = np.asarray(s, dtype=np.float64)
    lam = s**2
    bandwidth = c_lw * (np.maximum(lam, 0.25 * v) if floor else lam) * len(s)**(-1.0/3.0)
    real_g = epanechnikov_stieltjes_real(lam, lam, bandwidth)
    rect_term = np.divide((1.0 - gamma) * v, s, out=np.zeros_like(s), where=s > 0)
    return np.clip(s * (1.0 + 2.0 * gamma * v * real_g) - rect_term, 0.0, s)


def lw_epanechnikov_evd_denoise(Y, v):
    """Return the Epanechnikov rectangular estimate and elapsed milliseconds."""
    t0 = perf_counter()
    transpose = Y.shape[0] > Y.shape[1]
    obs = np.asfortranarray(Y.T if transpose else Y, dtype=np.float64)
    nr, nc = obs.shape
    gram = blas.dsyrk(1.0, obs, lower=0)
    lam, u = linalg.eigh(gram, lower=False, driver="evd", overwrite_a=True, check_finite=False)
    s = np.sqrt(np.maximum(lam, 0.0))
    shrunken = lw_epanechnikov_shrinkage(s, v, nr / nc)
    gain = np.divide(shrunken, s, out=np.zeros_like(s), where=s > 0)
    weighted = np.asfortranarray(u * np.sqrt(gain))
    operator = krn.fast_mirror(blas.dsyrk(1.0, weighted, lower=0))
    estimate = blas.dgemm(1.0, operator, obs)
    return (estimate.T if transpose else estimate), 1e3 * (perf_counter() - t0)


def bbp_cauchy_1_3(Y, v):
    """Legacy Cauchy baseline with the N_r^(-1/3) bandwidth exponent."""
    from cheb_stein_rie import bbp_evd_denoise

    return bbp_evd_denoise(Y, v, alpha_exp=1.0/3.0)


def slq_quadrature_gram(Y: np.ndarray, n_probe: int = 16, k_lan: int = 48, seed: int = 2026) -> tuple[np.ndarray, np.ndarray]:
    if Y.shape[0] > Y.shape[1]:
        Y = Y.T
    nr, _ = Y.shape
    k = min(k_lan, nr)
    rng = np.random.default_rng(seed)
    V0 = rng.choice([-1.0, 1.0], size=(nr, n_probe)).astype(np.float64)
    V0 /= np.linalg.norm(V0, axis=0, keepdims=True)
    Q_hist = np.zeros((k, nr, n_probe), dtype=np.float64)
    alphas = np.zeros((k, n_probe), dtype=np.float64)
    betas = np.zeros((k - 1, n_probe), dtype=np.float64)
    q_prev = np.zeros_like(V0)
    q_cur = V0.copy()
    beta_prev = np.zeros(n_probe, dtype=np.float64)
    Y_f = np.asfortranarray(Y)
    for step in range(k):
        Q_hist[step] = q_cur
        tmp = blas.dgemm(1.0, Y_f, q_cur, trans_a=True)
        w_vec = blas.dgemm(1.0, Y_f, tmp, trans_a=False)
        if step > 0:
            w_vec -= q_prev * beta_prev[None, :]
        alpha = np.sum(q_cur * w_vec, axis=0)
        w_vec -= q_cur * alpha[None, :]
        if step > 0:
            for _ in range(2):
                ov = np.einsum("knp,np->kp", Q_hist[: step + 1], w_vec, optimize=True)
                w_vec -= np.einsum("knp,kp->np", Q_hist[: step + 1], ov, optimize=True)
        alphas[step] = alpha
        if step < k - 1:
            beta_nxt = np.linalg.norm(w_vec, axis=0)
            safe = np.maximum(beta_nxt, 1e-30)
            q_prev = q_cur
            q_cur = w_vec / safe[None, :]
            beta_prev = beta_nxt
            betas[step] = beta_nxt

    nodes_list, weights_list = [], []
    for p in range(n_probe):
        vals, vecs = linalg.eigh_tridiagonal(alphas[:, p], betas[:, p], check_finite=False)
        pos = vals > 1e-12
        nodes_list.append(vals[pos])
        weights_list.append((vecs[0, pos] ** 2) / n_probe)
    lam = np.concatenate(nodes_list)
    wts = np.concatenate(weights_list)
    wts /= np.sum(wts)
    return lam, wts


def slq_blind_poly_calibrate(
    Y_cal: np.ndarray,
    v_noise: float,
    gamma: float | None = None,
    n_probe: int = 16,
    k_lan: int = 48,
    c_lw: float = 1.0,
    beta: float = 1.0 / 99.0,
    guard_ratio: float = 1.12,
    seed: int = 2026,
) -> dict:
    nr, n_col = (Y_cal.shape[0], Y_cal.shape[1]) if Y_cal.shape[0] <= Y_cal.shape[1] else (Y_cal.shape[1], Y_cal.shape[0])
    gam = float(nr / n_col) if gamma is None else float(gamma)
    t0 = perf_counter()
    lam, wts = slq_quadrature_gram(Y_cal, n_probe=n_probe, k_lan=k_lan, seed=seed)
    t_slq = perf_counter() - t0
    t1 = perf_counter()
    s_nodes = np.sqrt(lam)
    b_hat = float(np.max(s_nodes))
    m_hat = float(guard_ratio * b_hat)
    lam_med = float(np.median(lam))
    ord_i = np.argsort(lam)
    n_sup = min(256, len(lam))
    chunks = np.array_split(ord_i, n_sup)
    lam_sup = np.array([float(np.sum(lam[c] * wts[c]) / max(float(np.sum(wts[c])), 1e-18)) for c in chunks])
    wt_sup = np.array([float(np.sum(wts[c])) for c in chunks])
    s_sup = np.sqrt(np.maximum(lam_sup, 1e-12))
    eta_sup = c_lw * (nr ** (-1.0 / 3.0)) * np.maximum(lam_sup, 0.25 * lam_med)
    gl_real = np.sum(wts[None, :] * ((lam[None, :] - lam_sup[:, None]) / ((lam[None, :] - lam_sup[:, None]) ** 2 + eta_sup[:, None] ** 2)), axis=1)
    f_hat = np.clip(s_sup * (1.0 + 2.0 * gam * v_noise * gl_real) - (1.0 - gam) * v_noise / np.maximum(s_sup, 1e-12), 0.0, s_sup)

    q_leg, w_leg = roots_legendre(64)
    t_g = 0.5 * (q_leg + 1.0)
    s_gap = np.maximum(b_hat * t_g, 1e-6)
    lam_gap = s_gap * s_gap
    eta_gap = c_lw * (nr ** (-1.0 / 3.0)) * np.maximum(lam_gap, 0.25 * lam_med)
    gl_gap = np.sum(wts[None, :] * ((lam[None, :] - lam_gap[:, None]) / ((lam[None, :] - lam_gap[:, None]) ** 2 + eta_gap[:, None] ** 2)), axis=1)
    f_gap = np.clip(s_gap * (1.0 + 2.0 * gam * v_noise * gl_gap) - (1.0 - gam) * v_noise / s_gap, 0.0, s_gap)
    w_gap = 0.25 * beta * w_leg

    s_ext = b_hat + (m_hat - b_hat) * (t_g * t_g)
    lam_ext = s_ext * s_ext
    eta_ext = c_lw * (nr ** (-1.0 / 3.0)) * lam_ext
    gl_ext = np.sum(wts[None, :] * ((lam[None, :] - lam_ext[:, None]) / ((lam[None, :] - lam_ext[:, None]) ** 2 + eta_ext[:, None] ** 2)), axis=1)
    f_ext = np.clip(s_ext * (1.0 + 2.0 * gam * v_noise * gl_ext) - (1.0 - gam) * v_noise / s_ext, 0.0, s_ext)
    w_ext = 0.5 * beta * w_leg * t_g

    s_all = np.r_[s_sup, s_gap, s_ext]
    f_all = np.r_[f_hat, f_gap, f_ext]
    w_all = np.r_[wt_sup, w_gap, w_ext]
    circuits, d16 = fit_circuits(s_all, w_all, f_all, m_hat)
    t_fit = perf_counter() - t1
    return {
        "M": m_hat,
        "B_hat": b_hat,
        "p8": circuits["p8"],
        "p12": circuits["p12"],
        "p16": circuits["p16"],
        "t_slq_ms": 1e3 * t_slq,
        "t_fit_ms": 1e3 * t_fit,
        "t_cal_ms": 1e3 * (t_slq + t_fit),
    }


def make_draw(prior: str, law, nr: int, nc: int, v: float, rng: np.random.Generator, noise_type: str = "gaussian"):
    if prior == "gaussian_product":
        F1 = rng.standard_normal((nr, nc))
        F2 = rng.standard_normal((nc, nc))
        X = (F1 @ F2.T) / nc
        X *= np.sqrt(nr / np.sum(X * X))
    elif hasattr(law, "clean_s"):
        X = dense_signal(law.clean_s, nc, rng)
    else:
        X = dense_signal(law.quantiles(nr), nc, rng)

    std = np.sqrt(v / nc)
    if noise_type == "gaussian":
        Z = rng.standard_normal((nr, nc)) * std
    elif noise_type == "rademacher":
        Z = rng.choice([-1.0, 1.0], size=(nr, nc)) * std
    elif noise_type == "uniform":
        Z = rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), size=(nr, nc)) * std
    elif noise_type == "student_t5":
        Z = rng.standard_t(df=5, size=(nr, nc)) * (std * np.sqrt(3.0 / 5.0))
    elif noise_type == "laplace":
        Z = rng.laplace(0.0, 1.0 / np.sqrt(2.0), size=(nr, nc)) * std
    else:
        raise ValueError(noise_type)
    return X, X + Z


def build_four_images(n: int = 512, data_dir: Path | None = None) -> dict[str, np.ndarray]:
    """Build exact 4-image testbed (ascent + geometric + multiscale + gabor_texture)."""
    ascent_img = None
    if data_dir is not None and (data_dir / "ascent_512.npz").exists():
        dat = np.load(data_dir / "ascent_512.npz")
        key = "image" if "image" in dat else list(dat.keys())[0]
        ascent_img = np.asarray(dat[key], dtype=np.float64)
        if np.max(ascent_img) > 1.5:
            ascent_img = ascent_img / 255.0
    if ascent_img is None:
        try:
            from scipy import datasets
            ascent_img = datasets.ascent().astype(np.float64) / 255.0
        except Exception:
            try:
                from scipy import misc
                ascent_img = misc.ascent().astype(np.float64) / 255.0
            except Exception:
                yy, xx = np.mgrid[0:n, 0:n] / float(n)
                ascent_img = 0.5 + 0.3 * np.sin(10 * xx + 4 * yy ** 2) + 0.2 * np.cos(14 * yy - 6 * xx)

    yy, xx = np.mgrid[0:n, 0:n] / float(n)
    geom = np.full((n, n), 0.15, dtype=np.float64)
    geom[(xx - 0.32) ** 2 + (yy - 0.35) ** 2 <= 0.18 ** 2] = 0.85
    geom[(xx >= 0.55) & (xx <= 0.88) & (yy >= 0.18) & (yy <= 0.52)] = 0.65
    geom[(xx + yy >= 0.95) & (xx <= 0.72) & (yy >= 0.58)] = 0.92
    geom += 0.08 * np.sin(2.0 * np.pi * (3.0 * xx - 2.0 * yy))
    geom = np.clip(geom, 0.0, 1.0)

    multi = (
        0.50
        + 0.22 * np.cos(2.0 * np.pi * (2.0 * xx + 1.0 * yy))
        + 0.14 * np.sin(2.0 * np.pi * (7.0 * xx - 5.0 * yy))
        + 0.09 * np.cos(2.0 * np.pi * (17.0 * xx + 11.0 * yy))
        + 0.05 * np.sin(2.0 * np.pi * (31.0 * xx - 23.0 * yy))
    )
    multi = (multi - multi.min()) / (multi.max() - multi.min() + 1e-12)

    rng_g = np.random.default_rng(20261209)
    wn = rng_g.standard_normal((n, n))
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.fftfreq(n)[None, :]
    r2 = fx * fx + fy * fy
    filt = np.exp(-0.5 * ((np.sqrt(r2) - 0.18) / 0.09) ** 2) + 0.35 * np.exp(-0.5 * (r2 / 0.04))
    tex = np.real(fft.ifft2(fft.fft2(wn) * filt))
    tex = (tex - tex.min()) / (tex.max() - tex.min() + 1e-12)
    return {"ascent": ascent_img[:n, :n], "geometric": geom, "multiscale": multi, "gabor_texture": tex}
