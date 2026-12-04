"""Universal-variable Kepler propagation and Stumpff functions adapted from poliastro (MIT)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from physchem_engine.physics.kepler import MU_SUN

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class LagrangeCoefficients:
    f: float
    g: float
    fdot: float
    gdot: float
    universal_anomaly: float
    iterations: int


def stumpff_c2(psi: float) -> float:
    if not math.isfinite(psi):
        raise ValueError(f"psi must be finite, got {psi!r}")
    if psi > 1.0:
        return (1.0 - math.cos(math.sqrt(psi))) / psi
    if psi < -1.0:
        return (math.cosh(math.sqrt(-psi)) - 1.0) / (-psi)
    result = 0.5
    term = (-psi) / 24.0
    k = 1
    while result + term != result:
        result += term
        k += 1
        term = ((-psi) ** k) / math.gamma(2 * k + 3)
    return result


def stumpff_c3(psi: float) -> float:
    if not math.isfinite(psi):
        raise ValueError(f"psi must be finite, got {psi!r}")
    if psi > 1.0:
        root = math.sqrt(psi)
        return (root - math.sin(root)) / (psi * root)
    if psi < -1.0:
        root = math.sqrt(-psi)
        return (math.sinh(root) - root) / (-psi * root)
    result = 1.0 / 6.0
    term = (-psi) / 120.0
    k = 1
    while result + term != result:
        result += term
        k += 1
        term = ((-psi) ** k) / math.gamma(2 * k + 4)
    return result


def _initial_universal_anomaly(
    mu: float,
    norm_r0: float,
    dot_r0v0: float,
    alpha: float,
    tof: float,
) -> float:
    sqrt_mu = math.sqrt(mu)
    if alpha > 1e-12:
        return sqrt_mu * tof * alpha
    if alpha < -1e-12:
        sign_tof = 1.0 if tof >= 0.0 else -1.0
        denom = dot_r0v0 + sign_tof * math.sqrt(-mu / alpha) * (1.0 - norm_r0 * alpha)
        argument = (-2.0 * mu * alpha * tof) / denom
        if argument > 0.0:
            return sign_tof * math.sqrt(-1.0 / alpha) * math.log(argument)
        return sqrt_mu * tof / norm_r0
    return sqrt_mu * tof / norm_r0


def _validate_propagation_inputs(
    r0: FloatArray,
    v0: FloatArray,
    mu: float,
    tof: float,
    max_iter: int,
    tol: float,
) -> tuple[float, float]:
    if r0.shape != (3,) or v0.shape != (3,):
        raise ValueError("r0 and v0 must have shape (3,)")
    if not (np.all(np.isfinite(r0)) and np.all(np.isfinite(v0))):
        raise ValueError("r0 and v0 must contain only finite values")
    if not math.isfinite(mu) or mu <= 0.0:
        raise ValueError(f"mu must be finite and positive, got {mu!r}")
    if not math.isfinite(tof):
        raise ValueError(f"tof must be finite, got {tof!r}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")
    if not math.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"tol must be finite and positive, got {tol!r}")
    norm_r0 = float(np.linalg.norm(r0))
    if norm_r0 == 0.0:
        raise ValueError("singular initial state: radius is zero")
    return norm_r0, float(np.dot(r0, v0))


def lagrange_coefficients(
    mu: float,
    r0: FloatArray,
    v0: FloatArray,
    tof: float,
    *,
    max_iter: int = 50,
    tol: float = 1e-11,
) -> LagrangeCoefficients:
    norm_r0, dot_r0v0 = _validate_propagation_inputs(r0, v0, mu, tof, max_iter, tol)
    if tof == 0.0:
        return LagrangeCoefficients(1.0, 0.0, 0.0, 1.0, 0.0, 0)

    sqrt_mu = math.sqrt(mu)
    speed_sq = float(np.dot(v0, v0))
    alpha = 2.0 / norm_r0 - speed_sq / mu
    xi = _initial_universal_anomaly(mu, norm_r0, dot_r0v0, alpha, tof)

    c2_psi = 0.5
    c3_psi = 1.0 / 6.0
    norm_r = norm_r0
    psi = 0.0
    for iteration in range(1, max_iter + 1):
        psi = xi * xi * alpha
        c2_psi = stumpff_c2(psi)
        c3_psi = stumpff_c3(psi)
        norm_r = (
            xi * xi * c2_psi
            + (dot_r0v0 / sqrt_mu) * xi * (1.0 - psi * c3_psi)
            + norm_r0 * (1.0 - psi * c2_psi)
        )
        if not math.isfinite(norm_r) or norm_r <= 0.0:
            raise FloatingPointError("non-positive radial distance during Kepler iteration")
        residual = (
            sqrt_mu * tof
            - xi * xi * xi * c3_psi
            - (dot_r0v0 / sqrt_mu) * xi * xi * c2_psi
            - norm_r0 * xi * (1.0 - psi * c3_psi)
        )
        step = residual / norm_r
        xi += step
        if abs(step) < tol * max(1.0, abs(xi)):
            psi = xi * xi * alpha
            c2_psi = stumpff_c2(psi)
            c3_psi = stumpff_c3(psi)
            norm_r = (
                xi * xi * c2_psi
                + (dot_r0v0 / sqrt_mu) * xi * (1.0 - psi * c3_psi)
                + norm_r0 * (1.0 - psi * c2_psi)
            )
            f = 1.0 - (xi * xi / norm_r0) * c2_psi
            g = tof - (xi * xi * xi / sqrt_mu) * c3_psi
            gdot = 1.0 - (xi * xi / norm_r) * c2_psi
            fdot = (sqrt_mu / (norm_r * norm_r0)) * xi * (psi * c3_psi - 1.0)
            return LagrangeCoefficients(f, g, fdot, gdot, xi, iteration)

    raise RuntimeError(f"universal Kepler iteration failed to converge in {max_iter} steps")


def propagate_universal(
    r0: FloatArray,
    v0: FloatArray,
    tof: float,
    *,
    mu: float = MU_SUN,
    max_iter: int = 50,
    tol: float = 1e-11,
) -> tuple[FloatArray, FloatArray]:
    coeffs = lagrange_coefficients(mu, r0, v0, tof, max_iter=max_iter, tol=tol)
    position = coeffs.f * r0 + coeffs.g * v0
    velocity = coeffs.fdot * r0 + coeffs.gdot * v0
    if not (np.all(np.isfinite(position)) and np.all(np.isfinite(velocity))):
        raise FloatingPointError("universal propagation produced non-finite state")
    return position.astype(np.float64), velocity.astype(np.float64)
