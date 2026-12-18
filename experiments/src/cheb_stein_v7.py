"""Real/complex Cheb–Stein calibration and circuit evaluation for v7."""

from dataclasses import dataclass

import numpy as np
import torch
from numpy.polynomial import chebyshev as ch
from scipy import linalg
from scipy.special import roots_legendre

import bench_large_scale_phase2_gpu as phase2
import bench_m5_exploration_gpu as m5
import cheb_stein_rie as real
import paper_circuits as circuits
import poly_rie_kernels as kernels


FAMILIES = ("p0", "p1", "p2", "p4", "p8", "p12", "C16", "P16", "C20", "C24", "C32")
DEGREE = dict(zip(FAMILIES, (0, 1, 2, 4, 8, 12, 16, 16, 20, 24, 32)))
TIER = dict(zip(FAMILIES, (-1, 0, 1, 2, 3, 4, 4, 5, 5, 5, 5)))
_D, _K = real.build_exact_stein_operators(32)
_QUAD_X, _QUAD_W = roots_legendre(32)


def probes(n, q, dtype, device, seed, law=None):
    """Unit-modulus probes with a portable seed and E[qqᴴ] = I."""
    rng = np.random.default_rng(seed)
    if law is None:
        law = "qpsk" if dtype.is_complex else "rademacher"
    if law == "qpsk":
        values = np.array([1, 1j, -1, -1j])[rng.integers(4, size=(q, n)).T]
    elif law == "steinhaus":
        values = np.exp(2j * np.pi * rng.random((q, n)).T)
    elif law == "rademacher":
        values = 2 * rng.integers(2, size=(q, n)).T - 1
    else:
        raise ValueError(law)
    return torch.as_tensor(values.copy(order="C"), dtype=dtype, device=device)


def estimate_edge(y, seed, max_degree):
    steps, width, margin = (12, 4, 1.035) if max_degree > 16 else (8, 2, 1.015)
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((y.shape[1], width))
    if y.is_complex():
        q = q + 1j * rng.standard_normal(q.shape)
    q = torch.as_tensor(q, dtype=y.dtype, device=y.device)
    for _ in range(steps - 1):
        q = torch.linalg.qr(y.mH @ (y @ q), mode="reduced").Q
    yq = y @ q
    return max(margin * float(torch.linalg.eigvalsh(yq.mH @ yq)[-1].clamp_min(0).sqrt()), 1e-15)


def probe_recurrence(y, q, edge, degree):
    """Return per-probe moments and YᴴT_j(A)q factors for Gram prefixes."""
    u = [q]
    v = [y.mH @ q]
    scale = 2.0 / edge**2
    tau = [torch.ones(q.shape[1], device=y.device, dtype=y.real.dtype)]
    for j in range(1, degree + 1):
        step = scale * (y @ v[-1]) - u[-1]
        u.append(step if j == 1 else 2 * step - u[-2])
        v.append(y.mH @ u[-1])
        if j == 1:
            tau.append((u[0].conj() * u[1]).real.mean(dim=0))
        else:
            a, b = j // 2, (j + 1) // 2
            tau.append(2 * (u[a].conj() * u[b]).real.mean(dim=0) - tau[b - a])
    return torch.stack(tau, dim=1).double().cpu().numpy(), torch.stack(v, dim=0)


@dataclass
class Moments:
    gram: np.ndarray
    tau: np.ndarray
    halves: tuple = ()


def moments_from_recurrence(tau, factors, nr, q):
    if not 2 <= q <= tau.shape[0]:
        raise ValueError("Expected at least two available probes")

    def gram(start, stop):
        block = factors[:, :, start:stop].flatten(1)
        return (block @ block.mH).real.double() / (nr * (stop - start))

    if q < 4:
        return Moments(gram(0, q).cpu().numpy(), tau[:q])
    split = q // 2
    a, b = gram(0, split), gram(split, q)
    full = (split * a + (q - split) * b) / q
    halves = (Moments(a.cpu().numpy(), tau[:split]), Moments(b.cpu().numpy(), tau[split:q]))
    return Moments(full.cpu().numpy(), tau[:q], halves)


def exact_moments(s, edge, degree):
    s = np.asarray(s)
    basis = ch.chebvander(2 * (s / edge)**2 - 1, degree)
    weighted = s[:, None] * basis
    return Moments(weighted.T @ weighted / len(s), basis.mean(axis=0)[None, :])


def divergence(tau, nr, nc, beta, use_ustat=True):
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
        (1 - gamma) * mean[j] + (2 - beta) / nc * (_D[j] @ mean[:j + 1])
        + gamma * np.sum(_K[j] * products[:j + 1, :j + 1])
        for j in range(width)
    ])


@dataclass
class System:
    gram: np.ndarray
    rhs: np.ndarray
    bulk_gram: np.ndarray
    bulk_rhs: np.ndarray
    delta: np.ndarray
    change: np.ndarray
    constant: float
    edge: float
    scale: float

    def score(self, c, regularized=False):
        size = len(c)
        g, r = (self.gram, self.rhs) if regularized else (self.bulk_gram, self.bulk_rhs)
        return float(self.constant + c @ (g[:size, :size] @ c - 2 * r[:size]))

    def solve(self, degree):
        size = degree + 1
        r = linalg.cholesky(self.gram[:size, :size], lower=False)
        c = linalg.cho_solve((r, False), self.rhs[:size])
        return c, r


def build_system(moments, edge, v, shape, beta, *, c_g=1.0, exterior_weight=0.0,
                 use_ustat=True, use_ridge=True, gram_ridge=False):
    nr, nc = shape
    degree = moments.tau.shape[1] - 1
    m = edge * c_g
    delta = divergence(moments.tau, nr, nc, beta, use_ustat)
    bulk = moments.gram
    rhs = bulk[0] - v * delta
    change = np.eye(degree + 1) if c_g == 1 else real.exact_cheb_basis_change(edge, m, degree)
    bulk_m, rhs_m = change.T @ bulk @ change, change.T @ rhs
    g, r = bulk_m.copy(), rhs_m.copy()
    if c_g > 1 and exterior_weight:
        lo = min(1.02 * edge, (edge + m) / 2)
        s = (m - lo) / 2 * _QUAD_X + (m + lo) / 2
        f = real.exterior_stieltjes_from_cheb_moments(s, moments.tau.mean(axis=0), edge, v, nr / nc)
        design = s[:, None] * ch.chebvander(2 * (s / m)**2 - 1, degree)
        g += exterior_weight * (design.T @ (_QUAD_W[:, None] / 2 * design))
        r += exterior_weight * (design.T @ (_QUAD_W / 2 * f))
    q = len(moments.tau)
    ridge = 1e-12
    if use_ridge and q >= 2:
        kappa_g, finite_n = (0.025, 1 / nr) if gram_ridge else (0.0, 0.0)
        ridge += (0.35 * v**2 + kappa_g * bulk[0, 0]**2) * (1 / q + finite_n) / nr * np.arange(degree + 1)**2
    g = (g + g.T) / 2
    g.flat[::degree + 2] += ridge
    return System(g, r, bulk_m, rhs_m, delta, change, float(bulk[0, 0] - v), edge, m)


@dataclass
class Fit:
    family: str
    graph: dict
    coef: np.ndarray
    scale: float
    fallback: bool = False

    @property
    def deployed_family(self):
        return "C20" if self.family == "P16" and self.fallback else self.family


def _closed_fit(c, r, scale):
    checks = np.linspace(-1, 1, 65)
    norm = max(float(np.linalg.norm(c)), 1e-6)
    for eps in (0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 8e-2):
        options = []
        for sign in ((1,) if eps == 0 else (-1, 1)):
            trial = c.copy()
            trial[-1] += sign * eps * norm
            try:
                circuit = circuits._compile_projection(trial, scale)
                st = circuit.storage
                values = [st["shift"], st["leading"], st.get("cubic_root", 0.0),
                          *st["factors"], *st["readout8"], *st.get("remainder", ())]
                ref = ch.chebval(checks, trial)
                error = float(np.max(np.abs(circuit._gain(checks, 1, np.multiply) - ref)))
                if np.max(np.abs(values)) <= 1e4 and error <= 1e-5 * max(1, np.max(np.abs(ref))):
                    options.append((float(np.linalg.norm(r @ (trial - c))), circuit))
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                continue
        if options:
            best = min(options, key=lambda entry: entry[0])[1]
            return best.storage, best.coefficients, bool(eps)
    raise ArithmeticError(f"Could not realize a stable degree-{len(c) - 1} circuit")


def realize(system, family, c16_start=None):
    degree = DEGREE[family]
    c, r = system.solve(degree)
    fallback = False
    if family == "p0":
        graph = {"kind": "const", "power": c.tolist()}
    elif family in ("p1", "p2", "p4"):
        graph = real.compile_low_tier_graph(c, system.scale, TIER[family])
    elif family in ("p8", "p12"):
        graph, c, fallback = _closed_fit(c, r, system.scale)
    elif family == "C16":
        graph, c, _ = real.fit_compressed_c16(c, r, system.scale)
    elif family == "P16":
        graph, c = m5.compile_m5_p16(c, system.scale, r)
        fallback = graph["fallback_used"]
    else:
        graph, c, _ = m5.fit_compressed_m5("m5_" + family, c, r, system.scale, c16_seed_graph=c16_start)
    return Fit(family, graph, c, system.scale, fallback)


def screen(full, halves, m_max):
    """Score unconstrained reference fits using opposite probe halves."""
    if m_max not in (4, 5):
        raise ValueError("m_max must be 4 or 5")
    a, b = halves or (full, full)
    degrees = (0, 1, 2, 4, 8, 12, 16) if m_max == 4 else (0, 1, 2, 4, 8, 12, 16, 20, 24, 32)
    scores = {d: (b.score(a.solve(d)[0]) + a.score(b.solve(d)[0])) / 2 for d in degrees}
    best = min(scores.values())
    scale = max(best, 1e-3)
    for family in FAMILIES[:6]:
        score = scores[DEGREE[family]]
        if score <= best + 0.004 * scale and (family != "p12" or min(scores[d] for d in degrees if d > 12) >= score - 0.0005 * scale):
            return family, scores
    if m_max == 4:
        return "C16", scores
    high = ("P16", "C20", "C24", "C32")
    return min(high, key=lambda f: scores[DEGREE[f]]), scores


def select(full, halves, m_max, realized=None):
    family, scores = screen(full, halves, m_max)
    cache = {} if realized is None else realized
    if family not in cache:
        cache[family] = realize(full, family)
    fit = cache[family]
    if family == "C16":
        if "p12" not in cache:
            cache["p12"] = realize(full, "p12")
        cheaper = cache["p12"]
        if full.score(cheaper.coef, regularized=True) < full.score(fit.coef, regularized=True):
            fit = cheaper
    return fit, scores


def calibrate(y, v, seed, *, m_max=4, q=16, family=None, c_g=1.0,
              exterior_weight=0.0, probe_law=None):
    if y.shape[0] > y.shape[1]:
        y = y.mH
    degree = DEGREE[family] if family else (16 if m_max == 4 else 32)
    edge = estimate_edge(y, seed, 32)
    p = probes(y.shape[0], q, y.dtype, y.device, seed + 1, probe_law)
    tau, factors = probe_recurrence(y, p, edge, degree)
    moments = moments_from_recurrence(tau, factors, y.shape[0], q)
    options = dict(c_g=c_g, exterior_weight=exterior_weight)
    beta = 2 if y.is_complex() else 1
    full = build_system(moments, edge, v, y.shape, beta, **options)
    if family:
        return realize(full, family)
    halves = tuple(build_system(h, edge, v, y.shape, beta, **options) for h in moments.halves)
    return select(full, halves, m_max)[0]


def _complex_apply(y, fit):
    """Hermitian circuit contractions with real gain coefficients."""
    g = fit.graph
    kind = g.get("kind")
    if kind == "const":
        return g["power"][0] * y
    t = y @ y.mH
    t.mul_(2 / fit.scale**2)
    t.diagonal().add_(g.get("shift", 0.0) - 1)

    def diag(value, a):
        a.diagonal().add_(value)
        return a

    if kind == "affine":
        a0, a1 = g["power"]
        return diag(a0, a1 * t) @ y
    t2 = t @ t
    if kind == "square":
        a0, a1, a2 = g["power"]
        return diag(a0, a1 * t + a2 * t2) @ y
    if kind == "quartic":
        a0, a1, a2, a3, a4 = g["power"]
        return diag(a0, t2 @ (a4 * t2 + a3 * t) + a2 * t2 + a1 * t) @ y
    t4 = t2 @ t2
    a, b, c, d = g["factors"]
    b0, b1, b2, b4 = g["readout8"]
    q = diag(b0, (t4 + a * t2 + c * t) @ (t4 + b * t2 + d * t) + b4 * t4 + b2 * t2 + b1 * t)
    if kind == "M5_P16_CF":
        for suffix in ("2", "1"):
            a0, a1, a2 = g["rem" + suffix]
            q = diag(a0, (t4 + g["z" + suffix] * t) @ q + a2 * t2 + a1 * t)
        return (g["leading"] * q) @ y
    if kind == "M5_C20":
        a2, a1 = g["m4_fac"]
        e2, e1 = g["m4_lin"]
        w = (t4 + a2 * t2 + a1 * t) @ q + e2 * t2 + e1 * t
    elif kind in ("M5_C24", "M5_C32"):
        d4, d2, d1 = g["d1"]
        e4, e2, e1 = g["e1"]
        diff = d4 * t4 + d2 * t2 + d1 * t
        w = (q - diff) @ (q + diff) + e4 * t4 + e2 * t2 + e1 * t
    elif g["degree"] == 8:
        return (g["leading"] * q) @ y
    elif g["degree"] == 12:
        a0, a1, a2 = g["remainder"]
        return (g["leading"] * diag(a0, (t4 + g["cubic_root"] * t) @ q + a2 * t2 + a1 * t)) @ y
    else:
        d4, d2, d1 = g["delta"]
        a0, a1, a2, a4 = g["affine"]
        lead = g["leading"]
        diff = d4 * t4 + d2 * t2 + d1 * t
        return diag(a0, lead * ((q - diff) @ (q + diff) + d4**2 * q) + a4 * t4 + a2 * t2 + a1 * t) @ y
    if kind == "M5_C32":
        dq, d4, d2, d1 = g["d2"]
        diff = dq * q + d4 * t4 + d2 * t2 + d1 * t
        z = (w - diff) @ (w + diff)
    else:
        a4, a2, a1 = g["m5_fac"]
        z = w @ (q + a4 * t4 + a2 * t2 + a1 * t)
    az, aw, aq, a4, a2, a1, a0 = g["lin"]
    return diag(a0, az * z + aw * w + aq * q + a4 * t4 + a2 * t2 + a1 * t) @ y


def apply(y, fit, *, tf32=False):
    if y.shape[0] > y.shape[1]:
        return apply(y.mH, fit, tf32=tf32).mH
    kind = fit.graph.get("kind", "")
    if y.is_complex():
        return _complex_apply(y, fit)
    if not y.is_cuda and y.dtype == torch.float64:
        fn = m5.cpu_m5_apply if kind.startswith("M5_") else kernels.cpu_poly_apply
        return torch.from_numpy(fn(y.numpy(), fit.scale, fit.graph))
    if y.is_cuda and y.dtype == torch.float64:
        if kind.startswith("M5_"):
            # The legacy C20 single-triangle workspace aliases a product input.
            return m5.gpu_m5_apply_fp64(y, fit.scale, fit.graph, single_triangle=kind != "M5_C20")
        return kernels.gpu_poly_apply(y, fit.scale, fit.graph)
    if y.is_cuda and y.dtype == torch.float32 and kind in ("M5_C24",):
        return m5.gpu_m5_apply_f32_tri(y, fit.scale, fit.graph, allow_tf32=tf32)
    if y.is_cuda and y.dtype == torch.float32 and not kind.startswith("M5_"):
        return phase2.gpu_poly_apply_f32_tri(y, fit.scale, fit.graph, allow_tf32=tf32)
    return _complex_apply(y, fit)
