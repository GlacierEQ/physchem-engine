"""4th-order symplectic Yoshida N-body gravitational integrator (Yoshida 1990)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from physchem_engine.physics.kepler import G

FloatArray = NDArray[np.float64]

_CBRT2 = 2.0 ** (1.0 / 3.0)
YOSHIDA_W0 = -_CBRT2 / (2.0 - _CBRT2)
YOSHIDA_W1 = 1.0 / (2.0 - _CBRT2)
YOSHIDA_C = (
    0.5 * YOSHIDA_W1,
    0.5 * (YOSHIDA_W0 + YOSHIDA_W1),
    0.5 * (YOSHIDA_W0 + YOSHIDA_W1),
    0.5 * YOSHIDA_W1,
)
YOSHIDA_D = (YOSHIDA_W1, YOSHIDA_W0, YOSHIDA_W1)


@dataclass(frozen=True, slots=True)
class NBodyResult:
    times: FloatArray
    positions: FloatArray
    velocities: FloatArray
    energies: FloatArray
    linear_momentum_drift: float
    angular_momentum_drift: float
    relative_energy_drift: float


def nbody_accelerations(
    positions: FloatArray,
    masses: FloatArray,
    *,
    g_const: float = G,
    softening: float = 0.0,
) -> FloatArray:
    diff = positions[np.newaxis, :, :] - positions[:, np.newaxis, :]
    dist_sq = np.sum(diff * diff, axis=2) + softening * softening
    np.fill_diagonal(dist_sq, np.inf)
    if np.any(dist_sq <= 0.0):
        raise ValueError("singular N-body configuration: coincident bodies")
    inv_r3 = dist_sq**-1.5
    return np.asarray(g_const * np.einsum("ij,ijk,j->ik", inv_r3, diff, masses), dtype=np.float64)


def nbody_invariants(
    positions: FloatArray,
    velocities: FloatArray,
    masses: FloatArray,
    *,
    g_const: float = G,
    softening: float = 0.0,
) -> tuple[float, FloatArray, FloatArray]:
    kinetic = 0.5 * float(np.sum(masses * np.sum(velocities * velocities, axis=1)))
    diff = positions[np.newaxis, :, :] - positions[:, np.newaxis, :]
    dist = np.sqrt(np.sum(diff * diff, axis=2) + softening * softening)
    upper = np.triu_indices(masses.size, k=1)
    pair_dist = dist[upper]
    if np.any(pair_dist <= 0.0):
        raise ValueError("singular N-body configuration: coincident bodies")
    potential = -g_const * float(np.sum(masses[upper[0]] * masses[upper[1]] / pair_dist))
    linear_p = np.sum(masses[:, np.newaxis] * velocities, axis=0)
    angular_l = np.sum(masses[:, np.newaxis] * np.cross(positions, velocities), axis=0)
    return kinetic + potential, linear_p.astype(np.float64), angular_l.astype(np.float64)


def yoshida4_nbody_step(
    positions: FloatArray,
    velocities: FloatArray,
    masses: FloatArray,
    dt: float,
    *,
    g_const: float = G,
    softening: float = 0.0,
) -> tuple[FloatArray, FloatArray]:
    pos = positions.astype(np.float64, copy=True)
    vel = velocities.astype(np.float64, copy=True)
    for idx in range(3):
        pos = pos + YOSHIDA_C[idx] * dt * vel
        acc = nbody_accelerations(pos, masses, g_const=g_const, softening=softening)
        vel = vel + YOSHIDA_D[idx] * dt * acc
    pos = pos + YOSHIDA_C[3] * dt * vel
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(vel))):
        raise FloatingPointError("Yoshida-4 N-body step produced non-finite state")
    return pos, vel


def _validate_nbody_inputs(
    positions0: FloatArray,
    velocities0: FloatArray,
    masses: FloatArray,
    duration: float,
    steps: int,
    g_const: float,
    softening: float,
) -> None:
    if positions0.ndim != 2 or positions0.shape[1] != 3:
        raise ValueError(f"positions0 must have shape (N, 3), got {positions0.shape}")
    if velocities0.shape != positions0.shape:
        raise ValueError("velocities0 must match positions0 shape")
    if masses.ndim != 1 or masses.shape[0] != positions0.shape[0] or masses.shape[0] < 2:
        raise ValueError("masses must be 1-D with length N >= 2")
    if not np.all(np.isfinite(masses)) or np.any(masses <= 0.0):
        raise ValueError("all body masses must be finite and positive")
    if not math.isfinite(duration) or duration <= 0.0 or steps < 1:
        raise ValueError("duration must be positive and steps >= 1")
    if not math.isfinite(g_const) or g_const <= 0.0 or softening < 0.0:
        raise ValueError("g_const must be positive and softening non-negative")


def integrate_nbody_yoshida4(
    positions0: FloatArray,
    velocities0: FloatArray,
    masses: FloatArray,
    *,
    duration: float,
    steps: int,
    g_const: float = G,
    softening: float = 0.0,
) -> NBodyResult:
    _validate_nbody_inputs(positions0, velocities0, masses, duration, steps, g_const, softening)
    n_bodies = masses.size
    dt = duration / steps
    times = np.linspace(0.0, duration, steps + 1, dtype=np.float64)
    pos_hist = np.empty((steps + 1, n_bodies, 3), dtype=np.float64)
    vel_hist = np.empty((steps + 1, n_bodies, 3), dtype=np.float64)
    energies = np.empty(steps + 1, dtype=np.float64)

    pos = positions0.astype(np.float64, copy=True)
    vel = velocities0.astype(np.float64, copy=True)
    pos_hist[0] = pos
    vel_hist[0] = vel
    e0, p0, l0 = nbody_invariants(pos, vel, masses, g_const=g_const, softening=softening)
    energies[0] = e0

    max_p_drift = 0.0
    max_l_drift = 0.0
    for idx in range(steps):
        pos, vel = yoshida4_nbody_step(pos, vel, masses, dt, g_const=g_const, softening=softening)
        pos_hist[idx + 1] = pos
        vel_hist[idx + 1] = vel
        e_i, p_i, l_i = nbody_invariants(pos, vel, masses, g_const=g_const, softening=softening)
        energies[idx + 1] = e_i
        max_p_drift = max(max_p_drift, float(np.linalg.norm(p_i - p0)))
        max_l_drift = max(max_l_drift, float(np.linalg.norm(l_i - l0)))

    denom = abs(e0) if abs(e0) > 1e-15 else 1.0
    rel_e_drift = float(np.max(np.abs(energies - e0)) / denom)
    return NBodyResult(
        times=times,
        positions=pos_hist,
        velocities=vel_hist,
        energies=energies,
        linear_momentum_drift=max_p_drift,
        angular_momentum_drift=max_l_drift,
        relative_energy_drift=rel_e_drift,
    )
