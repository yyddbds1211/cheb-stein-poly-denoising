"""Self-contained RIE spectral laws, Gavish-Donoho shrinker, and test-matrix generators."""
from __future__ import annotations

import numpy as np
from scipy import fft
from scipy.optimize import brentq
from scipy.special import roots_legendre


def _law_rect_map(x, g, gp, gamma, v):
    h = 1.0 + gamma * v * g
    shift = (1.0 - gamma) * v
    return x * h * h + shift * h, h * h + (2.0 * x * h + shift) * gamma * v * gp


def _law_newton(mapping, targets, starts, loops, keep_upper=True):
    u = np.asarray(starts, dtype=complex).copy()
    for _ in range(loops):
        values, slopes = mapping(u)
        step = (values - targets) / slopes
        if keep_upper:
            damping = np.minimum(1.0, 0.8 * u.imag / np.maximum(step.imag, 1e-300))
            step *= damping
        u -= step
        if np.max(np.abs(step)) < 4e-15:
            break
    return u


def _law_upper_sheet(mapping, real_targets, scale):
    u = real_targets + 1j * scale
    for eta in np.r_[np.geomspace(scale, 1e-9, 26), 0.0]:
        u = _law_newton(mapping, real_targets + 1j * eta, u, 28)
    err = np.max(np.abs(mapping(u)[0] - real_targets))
    if not np.all(u.imag > 0) or err > 3e-10:
        raise ArithmeticError(f"Physical boundary continuation failed (residual {err:g}).")
    return u


class RectRIELaw:
    """Exact Gaussian information-plus-noise RIE law for square/rectangular quantile mixtures."""

    PROFILES = {
        "uniform": [(0.10, 1.80, 1.0)],
        "near_low_rank": [(0.01, 0.09, 0.95), (0.50, 1.50, 0.05)],
        "asymmetric": [(0.12, 0.30, 0.55), (0.85, 1.08, 0.32), (2.15, 2.55, 0.13)],
        "equal_two_band": [(0.18, 0.38, 0.50), (1.35, 1.65, 0.50)],
        "narrow": [(0.90, 1.10, 1.0)],
    }

    def __init__(self, prior: str, gamma: float = 1.0, v: float = 0.1, guard_ratio: float = 1.12, beta: float = 1.0 / 99.0):
        self.prior, self.gamma, self.v = prior, float(gamma), float(v)
        self.beta = float(beta)
        profiles = self.PROFILES[prior]
        power = sum(m * (a * a + a * b + b * b) / 3.0 for a, b, m in profiles)
        self.components = [(a / np.sqrt(power), b / np.sqrt(power), m) for a, b, m in profiles]
        self._square = gamma == 1.0
        self._g0_zero = -sum(m / (a * b) for a, b, m in self.components)
        self._g0_prime_zero = -sum(m * (1.0 / a**3 - 1.0 / b**3) / (3.0 * (b - a)) for a, b, m in self.components)
        exponent = 1 if self._square else 2
        raw = [(a**exponent, b**exponent) for a, b, _ in self.components]
        big = 4.0 * (1.0 + raw[-1][1] + v)
        gaps = list(zip([0.0 if self._square else -big] + [b for _, b in raw], [a for a, _ in raw] + [big]))
        crit = []
        for left, right in gaps:
            fractions = (1.0 - np.cos(np.linspace(0.0, np.pi, 801)[1:-1])) / 2.0
            if self._square:
                # At low v a light band's turning point may precede the first
                # cosine node. Sample inside the gap close to each pole.
                fractions = np.r_[1e-10, fractions, 1.0 - 1e-10]
            grid = left + (right - left) * fractions
            slopes = self._map(grid)[1].real
            for lo, hi in zip(np.flatnonzero(slopes[:-1] * slopes[1:] <= 0.0), np.flatnonzero(slopes[:-1] * slopes[1:] <= 0.0) + 1):
                u = brentq(lambda t: self._map(t)[1].real, grid[lo], grid[hi], xtol=1e-15)
                if self._square or (1.0 + gamma * v * self._prior_sq(u)[0]).real > 0.0:
                    crit.append(u)
        square_at_zero = self._square and self._map(0.0)[1].real < 0.0
        if square_at_zero:
            crit.insert(0, 0.0)
        if not crit or len(crit) % 2:
            raise ArithmeticError(f"Incomplete support for {prior}, gamma={gamma}: {crit}")
        self._pre = list(zip(crit[::2], crit[1::2]))
        self.bands = []
        self._tables = []
        for left, right in self._pre:
            zl, zr = self._map(np.array([left, right]))[0].real
            sl, sr = (zl, zr) if self._square else np.sqrt([zl, zr])
            if left == 0.0 and square_at_zero:
                sl = 0.0
            self.bands.append((float(sl), float(sr)))
            theta = np.linspace(0.0, np.pi, 193)
            s = sl + (sr - sl) * (1.0 - np.cos(theta)) / 2.0
            targets = self._z(s[1:-1])
            u = _law_upper_sheet(self._map, targets, big)
            left_root = 1j * brentq(lambda y: self._map(1j * y)[0].imag, 1e-9, np.sqrt(v) * 2.0) if (sl == 0.0 and square_at_zero) else left
            self._tables.append((theta, np.r_[left_root, u, right]))
        self.B = float(self.bands[-1][1])
        self.S0 = float(guard_ratio * self.B)
        self._real_tables = {}
        for i in range(len(self.bands) + 1):
            if i == 0 and self.bands[0][0] == 0.0:
                continue
            lo = self._pre[i - 1][1] if i else (0.0 if self._square else -4.0 * (1.0 + self.B**2))
            hi = self._pre[i][0] if i < len(self.bands) else self._z(2.0 * self.B) + 1.0 + self.v
            if i == 0 and not self._square:
                lo = brentq(lambda u: self._map(u)[0].real, lo, hi, xtol=1e-15)
            u = np.linspace(lo, hi, 1025)
            z = self._map(u)[0].real
            self._real_tables[i] = (u, z)

    def quantiles(self, n: int) -> np.ndarray:
        levels = (np.arange(n) + 0.5) / n
        components = np.array(self.components)
        edges = np.r_[0.0, np.cumsum(components[:, 2])]
        ids = np.searchsorted(edges[1:], levels)
        a, b, m = components[ids].T
        return a + (b - a) * (levels - edges[ids]) / m

    def _signed(self, t):
        t = np.asarray(t, dtype=complex)
        g, gp = np.zeros_like(t), np.zeros_like(t)
        for a, b, m in self.components:
            for l_e, r_e in ((a, b), (-b, -a)):
                g += m / (2.0 * (r_e - l_e)) * np.log1p((r_e - l_e) / (t - r_e))
                gp -= m / (2.0 * (t - l_e) * (t - r_e))
        return g, gp

    def _prior_sq(self, x):
        x = np.asarray(x, dtype=complex)
        tiny = np.abs(x) < 1e-8 * self.components[0][0] ** 2
        safe = np.where(tiny, -1.0, x)
        t = np.sqrt(safe)
        signed, dsigned = self._signed(t)
        g = signed / t
        dg = (dsigned - g) / (2.0 * safe)
        return (
            np.where(tiny, self._g0_zero + self._g0_prime_zero * x, g),
            np.where(tiny, self._g0_prime_zero, dg),
        )

    def _map(self, u):
        if self._square:
            g, gp = self._signed(u)
            return u + self.v * g, 1.0 + self.v * gp
        g, gp = self._prior_sq(u)
        return _law_rect_map(u, g, gp, self.gamma, self.v)

    def _z(self, s):
        return s if self._square else s * s

    def _parts(self, s, u):
        if self._square:
            return 2.0 * u.real - s, 2.0 * u.imag / (np.pi * self.v)
        g = self._prior_sq(u)[0]
        m_l = -g / (1.0 + self.gamma * self.v * g)
        f = s * (1.0 + 2.0 * self.gamma * self.v * m_l.real) - (1.0 - self.gamma) * self.v / s
        return f, 2.0 * s * m_l.imag / np.pi

    def _inside(self, idx, s):
        a, b = self.bands[idx]
        theta, table = self._tables[idx]
        angle = 2.0 * np.arcsin(np.sqrt(np.clip((s - a) / (b - a), 0.0, 1.0)))
        u0 = np.interp(angle, theta, table.real) + 1j * np.interp(angle, theta, table.imag)
        z = self._z(s)
        u = _law_newton(self._map, z, u0, 8)
        err = float(np.max(np.abs(self._map(u)[0] - z)))
        return *self._parts(s, u), err

    def _outside(self, s, i):
        target = self._z(s)
        us, zs = self._real_tables[i]
        j = np.clip(np.searchsorted(zs, target) - 1, 0, len(us) - 2)
        lo, hi = us[j], us[j + 1]
        alpha = np.clip((target - zs[j]) / (zs[j + 1] - zs[j]), 0.0, 1.0)
        if i:
            alpha = np.where(j == 0, np.sqrt(alpha), alpha)
        if i < len(self.bands):
            alpha = np.where(j == len(us) - 2, 1.0 - np.sqrt(1.0 - alpha), alpha)
        u = lo + (hi - lo) * alpha
        far = target > zs[-1]
        if np.any(far):
            lo[far], hi[far] = us[-1], target[far] + 1.0 + self.v
            u[far] = 0.5 * (lo[far] + hi[far])
        for _ in range(7):
            z, dz = self._map(u)
            residual = z.real - target
            tol = 3e-15 * (1.0 + np.abs(target))
            if np.all(np.abs(residual) <= tol):
                break
            lower = residual < 0.0
            lo, hi = np.where(lower, u, lo), np.where(lower, hi, u)
            nxt = u - residual / np.maximum(dz.real, 1e-300)
            u = np.where(np.abs(residual) <= tol, u, np.where((lo < nxt) & (nxt < hi), nxt, 0.5 * (lo + hi)))
        return self._parts(s, u)[0]

    def oracle(self, singular):
        points = np.asarray(singular, dtype=float)
        s = points.reshape(-1)
        f = np.full_like(s, np.nan)
        f[s == 0.0] = 0.0
        for i, (a, b) in enumerate(self.bands):
            left, right = self._pre[i]
            prev = self.bands[i - 1][1] if i else 0.0
            exterior = (s > prev) & (s < a)
            if exterior.any():
                f[exterior] = self._outside(s[exterior], i)
            inside = (s > a) & (s < b)
            if inside.any():
                f[inside] = self._inside(i, s[inside])[0]
            for edge, pre in ((a, left), (b, right)):
                hit = (s == edge) & (s > 0.0)
                if hit.any():
                    f[hit] = self._parts(s[hit], np.asarray(pre))[0]
        above = s > self.B
        if above.any():
            f[above] = self._outside(s[above], len(self.bands))
        return f.reshape(points.shape)

    def rule(self, order: int = 1024, gap_fraction: float = 0.0):
        q, w_leg = roots_legendre(order)
        theta = (1.0 + q) * np.pi / 2.0
        samples, values, weights = [], [], []
        for i, (a, b) in enumerate(self.bands):
            s = a + (b - a) * np.sin(theta / 2.0) ** 2
            f, rho, _ = self._inside(i, s)
            samples.append(s)
            values.append(f)
            weights.append(w_leg * (b - a) * np.pi / 4.0 * np.sin(theta) * rho)
        s_b, f_b, m_b = map(np.concatenate, (samples, values, weights))
        t_g = 0.5 * (q + 1.0)
        gaps = [(self.bands[i - 1][1], self.bands[i][0]) for i in range(1, len(self.bands)) if self.bands[i][0] > self.bands[i - 1][1] + 1e-12]
        s_guards, w_guards = [], []
        top_weight = self.beta if (gap_fraction <= 0.0 or not gaps) else self.beta * (1.0 - gap_fraction)
        s_top = self.B + (self.S0 - self.B) * t_g * t_g
        s_guards.append(s_top)
        w_guards.append(top_weight * w_leg * t_g)
        if gap_fraction > 0.0 and gaps:
            per_gap = self.beta * gap_fraction / len(gaps)
            for g_lo, g_hi in gaps:
                s_guards.append(g_lo + (g_hi - g_lo) * t_g)
                w_guards.append(per_gap * 0.5 * w_leg)
        s_g = np.concatenate(s_guards)
        w_g = np.concatenate(w_guards)
        return s_b, f_b, m_b, s_g, self.oracle(s_g), w_g


class GeneralGaussianProductLaw:
    """Exact RIE law for X = F1 F2^T / N with Z_ij ~ N(0, v/N)."""

    def __init__(self, v: float = 0.1, guard_ratio: float = 1.12, beta: float = 1.0 / 99.0):
        self.prior = "gaussian_product"
        self.v = float(v)
        self.beta = float(beta)
        self.te = brentq(lambda t: self.v * t * (1.0 - t) ** 2 + 3.0 * t - 1.0, 0.0, 1.0 / 3.0, xtol=1e-15)
        self.t0 = (np.sqrt(1.0 + 4.0 / self.v) - 1.0) / 2.0
        self.tb = self.te
        self.B = float(np.sqrt(self._y(self.te)))
        self.S0 = float(guard_ratio * self.B)
        self.bands = [(0.0, self.B)]

    def _y(self, t):
        v = self.v
        return (1.0 - v * t * (1.0 + t)) * (1.0 + v * t * t) ** 2 / ((1.0 - v * t) * t * t * (1.0 + t))

    def _gp_t(self, s):
        s = np.asarray(s, dtype=float)
        lo, hi = np.zeros_like(s), np.full_like(s, self.t0)
        for _ in range(56):
            mid = 0.5 * (lo + hi)
            down = self._y(mid) > s * s
            lo = np.where(down, mid, lo)
            hi = np.where(down, hi, mid)
        return 0.5 * (lo + hi)

    def _gp_ext(self, s):
        s = np.asarray(s, dtype=float)
        lo, hi = np.zeros_like(s), np.full_like(s, np.sqrt(self.tb))
        for _ in range(56):
            mid = 0.5 * (lo + hi)
            pos = (s - self.v * mid) * mid * (1.0 - mid * mid) < 1.0
            lo = np.where(pos, mid, lo)
            hi = np.where(pos, hi, mid)
        return s - 2.0 * self.v * (0.5 * (lo + hi))

    def oracle(self, points):
        pts = np.asarray(points, dtype=float)
        s = pts.reshape(-1)
        out = np.empty_like(s)
        inside = s <= self.B
        if inside.any():
            t = self._gp_t(s[inside])
            out[inside] = s[inside] * (1.0 - self.v * t) / (1.0 + self.v * t * t)
        if (~inside).any():
            out[~inside] = self._gp_ext(s[~inside])
        return out.reshape(pts.shape)

    def rule(self, order: int = 1024, gap_fraction: float = 0.0):
        u, w_leg = roots_legendre(order)
        theta = (u + 1.0) * np.pi / 4.0
        t = self.te + (self.t0 - self.te) * np.sin(theta) ** 2
        jac = (self.t0 - self.te) * np.sin(2.0 * theta) * np.pi / 4.0
        h = (1.0 - self.v * t) / (1.0 + self.v * t * t)
        y_val = self._y(t)
        yprime = self._y(t + 1e-30j).imag * 1e30
        b = np.sqrt(np.maximum(3.0 * t - 1.0 + self.v * t * (1.0 - t) ** 2, 0.0) / (4.0 * (1.0 - self.v * t)))
        s_b = np.sqrt(y_val)
        f_b = s_b * h
        m_b = w_leg * jac * (-yprime) * b / (np.pi * s_b)
        t_g = 0.5 * (u + 1.0)
        s_g = self.B + (self.S0 - self.B) * t_g * t_g
        w_g = self.beta * w_leg * t_g
        return s_b, f_b, m_b, s_g, self.oracle(s_g), w_g


def make_law(prior: str, v: float = 0.1, gamma: float = 1.0, guard_ratio: float = 1.12, beta: float = 1.0 / 99.0):
    if prior == "gaussian_product":
        if gamma != 1.0:
            raise ValueError("gaussian_product law is square (gamma=1.0)")
        return GeneralGaussianProductLaw(v=v, guard_ratio=guard_ratio, beta=beta)
    return RectRIELaw(prior, gamma=gamma, v=v, guard_ratio=guard_ratio, beta=beta)


def gavish_donoho_shrinker(s_obs, v_noise: float):
    """Exact Frobenius-optimal singular-value shrinker (Gavish-Donoho 2017) for square aspect 1."""
    s = np.asarray(s_obs, dtype=float)
    sigma = np.sqrt(v_noise)
    y = s / sigma
    out = np.zeros_like(y)
    keep = y > 2.0
    if np.any(keep):
        yk = y[keep]
        out[keep] = sigma * np.sqrt(np.maximum(yk * yk - 4.0, 0.0))
    return out


def dense_signal(s: np.ndarray, cols: int, gen: np.random.Generator) -> np.ndarray:
    """Random signed and permuted orthogonal cosine frames on both sides."""
    n = len(s)
    d_mat = np.zeros((n, cols), dtype=np.float64)
    d_mat[np.arange(n), gen.permutation(cols)[:n]] = gen.choice([-1.0, 1.0], n) * gen.permutation(s)
    return fft.dctn(d_mat, norm="ortho") * gen.choice([-1.0, 1.0], (n, 1)) * gen.choice([-1.0, 1.0], cols)
