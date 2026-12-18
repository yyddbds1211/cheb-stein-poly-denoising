"""Fit and evaluate real three- and four-product polynomial programs.

Coefficients are in the gain basis T_k(2 * (s / scale)**2 - 1).
The SSM and SSMM formulas follow the attached manuscript's Appendices A and B.
The fit uses the prior-derived design points and weights only.
"""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial import Chebyshev, Polynomial
from numpy.polynomial.chebyshev import chebval, chebvander
import scipy
from scipy.optimize import least_squares

_SCIPY_LM_EXCLUDES_FD = tuple(int(x) for x in scipy.__version__.split(".")[:2]) >= (1, 15)


def _lm_max_nfev(total_fev: int, dim: int) -> int:
    return max(1, total_fev // (dim + 1)) if _SCIPY_LM_EXCLUDES_FD else total_fev


@dataclass
class Circuit:
    scale: float
    coefficients: np.ndarray
    nodes: int
    storage: dict

    def _gain(self, gram_coordinate, identity, product):
        gate = self.storage
        y = gram_coordinate + gate["shift"] * identity
        y2 = product(y, y)
        y4 = product(y2, y2)
        r, l, m, n = gate["factors"]
        z3 = product(y4 + r * y2 + m * y, y4 + l * y2 + n * y)
        b0, b1, b2, b4 = gate["readout8"]
        octic = z3 + b0 * identity + b1 * y + b2 * y2 + b4 * y4
        if gate["degree"] == 8:
            return gate["leading"] * octic
        if gate["degree"] == 12:
            a0, a1, a2 = gate["remainder"]
            z4 = product(y4 + gate["cubic_root"] * y, octic)
            return gate["leading"] * (z4 + a0 * identity + a1 * y + a2 * y2)

        s, t, u = gate["delta"]
        delta = s * y4 + t * y2 + u * y
        z4 = product(octic - delta, octic + delta)
        a0, a1, a2, a4 = gate["affine"]
        return (gate["leading"] * (z4 + s * s * octic)
                + a0 * identity + a1 * y + a2 * y2 + a4 * y4)

    def response(self, singular_values):
        """Return the signed amplitude evaluated by the stored scalar gates."""
        singular_values = np.asarray(singular_values, dtype=float)
        coordinate = 2 * (singular_values / self.scale)**2 - 1
        return singular_values * self._gain(coordinate, 1, np.multiply)

    def expanded_response(self, singular_values):
        """Return the amplitude evaluated independently in the Chebyshev basis."""
        singular_values = np.asarray(singular_values, dtype=float)
        coordinate = 2 * (singular_values / self.scale)**2 - 1
        return singular_values * chebval(coordinate, self.coefficients)

    def apply(self, observation):
        """Form and return the dense estimate using exactly the stored internal gates."""
        dimension = observation.shape[1]
        identity = np.eye(dimension, dtype=observation.dtype)
        coordinate = (2 / self.scale**2) * (observation.T @ observation) - identity
        return observation @ self._gain(coordinate, identity, np.matmul)


def _solve(design, target):
    return np.linalg.lstsq(design, target, rcond=None)[0]


def _center(coefficients):
    poly = Chebyshev(coefficients).convert(kind=Polynomial)
    degree = len(coefficients) - 1
    leading = poly.coef[degree]
    shift = poly.coef[degree - 1] / (degree * leading)
    return leading, shift, (poly(Polynomial([-shift, 1])) / leading).coef


def _octic_gates(b):
    """Decompose a centered monic octic into a product and an affine readout."""
    r, l = b[6] / 2 + 1, b[6] / 2 - 1
    m = (b[3] - r * b[5]) / (l - r)
    n = b[5] - m
    return ([float(r), float(l), float(m), float(n)],
            [float(b[0]), float(b[1]), float(b[2] - m * n), float(b[4] - r * l)])


def _compile_projection(coefficients, scale):
    degree = len(coefficients) - 1
    leading, shift, monic = _center(coefficients)
    gate = {"degree": degree, "leading": float(leading), "shift": float(shift)}
    if degree == 8:
        octic = monic
    else:
        # Make the degree-11, -7, and -3 terms of the long division compatible
        # with the four-product construction by solving for the linear term.
        roots = np.roots([1, -monic[9], monic[6], -monic[3]])
        root = min((r.real for r in roots if abs(r.imag) < 1e-10), key=abs)
        quotient, remainder = divmod(Polynomial(monic), Polynomial([0, root, 0, 0, 1]))
        octic = quotient.coef
        remainder = np.pad(remainder.coef, (0, max(0, 3 - len(remainder.coef))))[:3]
        gate.update(cubic_root=float(root), remainder=remainder.tolist())

    gate["factors"], gate["readout8"] = _octic_gates(octic)
    return Circuit(scale, coefficients, 3 if degree == 8 else 4, gate)


def _square_head(monic):
    """Monic octic whose square matches the candidate in degrees 16 through 8."""
    octic = np.zeros(9)
    octic[8] = 1
    for index in range(7, -1, -1):
        degree = 8 + index
        known = sum(octic[left] * octic[degree - left] for left in range(index + 1, 8))
        octic[index] = (monic[degree] - known) / 2
    return octic


def _initial_parameters(coefficients):
    _, shift, monic = _center(coefficients)
    octic = _square_head(monic)
    residual = monic - np.convolve(octic, octic)
    # For fixed B and s²=z, choose t and u to match degrees six and five.
    # The remaining degree-three equation is quadratic in z.
    qa = octic[6] * octic[5] - 2 * octic[3]
    qb = 2 * residual[3] - octic[6] * residual[5] - octic[5] * residual[6]
    qc = residual[6] * residual[5]
    roots = np.roots([qa, qb, qc])
    positive = [r.real for r in roots if r.real > 1e-10 and abs(r.imag) < 1e-10]
    size = max(abs(octic[4]), np.sqrt(abs(residual[6])), np.sqrt(abs(residual[5])), 1e-2)
    for z in positive + [size / 4, size, 4 * size]:
        s = np.sqrt(z)
        t = (z * octic[6] - residual[6]) / (2 * s)
        u = (z * octic[5] - residual[5]) / (2 * s)
        yield np.r_[shift, octic[:7], s, t, u]


def _features(coordinate, parameters):
    y = coordinate + parameters[0]
    y2 = y * y
    y4 = y2 * y2
    octic = Polynomial(np.r_[parameters[1:8], 0, 1])(y)
    s, t, u = parameters[8:]
    delta = s * y4 + t * y2 + u * y
    return np.column_stack((octic * octic - delta * delta + s * s * octic,
                            np.ones_like(y), y, y2, y4))


def _build_degree16(scale, parameters, linear, evaluations):
    shift = parameters[0]
    monic = np.r_[parameters[1:8], 0, 1]
    factors, readout8 = _octic_gates(monic)
    s, t, u = parameters[8:]
    octic = Polynomial(monic)
    delta = Polynomial([0, u, t, 0, s])
    shifted = (linear[0] * (octic * octic - delta * delta + s * s * octic)
               + Polynomial([linear[1], linear[2], linear[3], 0, linear[4]]))
    converted = shifted(Polynomial([shift, 1])).convert(kind=Chebyshev).coef
    gate = dict(degree=16, shift=float(shift), leading=float(linear[0]), factors=factors,
                readout8=readout8, delta=[float(s), float(t), float(u)],
                affine=linear[1:].tolist(), evaluations=evaluations)
    return Circuit(scale, converted, 4, gate)


def _check_expansion(circuit, singular_values):
    gate_response = circuit.response(singular_values)
    expanded_response = circuit.expanded_response(singular_values)
    difference = np.max(np.abs(gate_response - expanded_response))
    return difference <= 1e-8 * max(1, np.max(np.abs(expanded_response)))


def _fit_degree16(projection, coordinate, amplitude_weights, target, singular_values, scale):
    def fit_linear(parameters):
        design = amplitude_weights[:, None] * _features(coordinate, parameters)
        linear = _solve(design, target)
        return linear, design @ linear - target

    starts = list(_initial_parameters(projection))
    # A bounded independent seed is useful when a tiny leading coefficient in
    # the unrestricted projection produces a poorly scaled centered monic form.
    starts.append(np.array([0, 1/128, 0, -1/4, 0, 5/4, 0, -2, .25, .1, -.1]))
    best = None
    for start in starts:
        if np.max(np.abs(start)) > 1e5:
            continue
        result = least_squares(lambda parameters: fit_linear(parameters)[1], start,
                               method="lm", max_nfev=_lm_max_nfev(750, len(start)), ftol=1e-12, xtol=1e-12, gtol=1e-11)
        # An iteration-limited fit still gives a feasible circuit. Risk is scored
        # on its actual stored product gates.
        for parameters, evaluations in ((start, 0), (result.x, int(result.nfev))):
            linear, _ = fit_linear(parameters)
            if linear[0] == 0:
                continue
            circuit = _build_degree16(scale, parameters, linear, evaluations)
            if not _check_expansion(circuit, singular_values):
                continue
            gain = circuit._gain(coordinate, 1, np.multiply)
            residual = amplitude_weights * gain - target
            loss = residual @ residual
            if best is None or loss < best[0]:
                best = loss, circuit
    if best is None:
        raise ArithmeticError("No stable degree-16 four-product fit was obtained.")
    return best[1]


def fit_circuits(s, w, f, scale):
    """Return ``({p8, p12, p16}, D16_coefficients)`` for common design data.

    ``s`` and ``f`` are physical singular values and signed target amplitudes.
    ``w`` contains the nonnegative design-measure quadrature weights before
    multiplying by s². ``scale`` is the largest design singular value.
    """
    s, w, f = (np.asarray(values, dtype=float) for values in (s, w, f))
    coordinate = 2 * (s / scale)**2 - 1
    root_weights = np.sqrt(w)
    amplitude_weights = root_weights * s
    target = root_weights * f
    design = amplitude_weights[:, None] * chebvander(coordinate, 16)
    p8 = _compile_projection(_solve(design[:, :9], target), scale)
    p12 = _compile_projection(_solve(design[:, :13], target), scale)
    d16 = _solve(design, target)
    for circuit in (p8, p12):
        if not _check_expansion(circuit, s):
            raise ArithmeticError(f"Degree-{circuit.storage['degree']} graph disagrees with its projection.")
    p16 = _fit_degree16(d16, coordinate, amplitude_weights, target, s, scale)
    return {"p8": p8, "p12": p12, "p16": p16}, d16
