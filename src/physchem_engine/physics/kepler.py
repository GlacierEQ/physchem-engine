"""Two-body Keplerian propagation with conserved-quantity verification."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from physchem_engine.physics.integrators import (
    Accelerator,
    IntegratorResult,
    integrate_velocity_verlet,
)

FloatArray = NDArray[np.float64]

G = 6.67430e-11
MU_SUN = 1.32712440018e20
MU_EARTH = 3.986004418e14
MU_MOON = 4.9027e12
MOON_SEMI_MAJOR_AXIS_M = 3.84748e8


@dataclass(frozen=True, slots=True)
class ConservedQuantities:
    energy: FloatArray
    angular_momentum_magnitude: FloatArray


def gravitational_acceleration(mu: float) -> tuple[Accelerator, FloatArray]:
    if not np.isfinite(mu) or mu <= 0.0:
        raise ValueError(f"mu must be finite and positive, got {mu!r}")

    def accelerator(_t: float, state: FloatArray) -> FloatArray:
        position = state[:3]
        radius = float(np.linalg.norm(position))
        if radius == 0.0:
            raise ValueError("singular two-body state: radius is zero")
        return -(mu / radius**3) * position

    return accelerator, np.zeros(3, dtype=np.float64)


def orbital_energy(mu: float, position: FloatArray, velocity: FloatArray) -> float:
    if position.shape != (3,) or velocity.shape != (3,):
        raise ValueError("orbital state vectors must have shape (3,)")
    radius = float(np.linalg.norm(position))
    if radius == 0.0:
        raise ValueError("singular two-body state: radius is zero")
    speed_squared = float(np.dot(velocity, velocity))
    return 0.5 * speed_squared - mu / radius


def angular_momentum(position: FloatArray, velocity: FloatArray) -> FloatArray:
    if position.shape != (3,) or velocity.shape != (3,):
        raise ValueError("orbital state vectors must have shape (3,)")
    return np.cross(position, velocity)


def two_body_trajectory(
    position0: FloatArray,
    velocity0: FloatArray,
    *,
    mu: float = MU_SUN,
    duration: float,
    steps: int,
) -> tuple[IntegratorResult, ConservedQuantities]:
    if position0.shape != (3,) or velocity0.shape != (3,):
        raise ValueError("initial state vectors must have shape (3,)")
    if duration <= 0.0:
        raise ValueError(f"duration must be positive, got {duration!r}")

    accelerator, _unused_initial_velocity = gravitational_acceleration(mu)
    state0 = np.concatenate((position0, velocity0)).astype(np.float64)

    result = integrate_velocity_verlet(accelerator, 0.0, duration, position0, velocity0, steps)

    positions = result.y[:3, :]
    velocities = result.y[3:, :]
    energies = np.array(
        [orbital_energy(mu, positions[:, i], velocities[:, i]) for i in range(positions.shape[1])],
        dtype=np.float64,
    )
    momenta = np.array(
        [
            np.linalg.norm(angular_momentum(positions[:, i], velocities[:, i]))
            for i in range(positions.shape[1])
        ],
        dtype=np.float64,
    )

    del state0
    return result, ConservedQuantities(energy=energies, angular_momentum_magnitude=momenta)


def kepler_period(semi_major_axis: float, mu: float = MU_SUN) -> float:
    if not np.isfinite(semi_major_axis) or semi_major_axis <= 0.0:
        raise ValueError(f"semi_major_axis must be finite and positive, got {semi_major_axis!r}")
    if not np.isfinite(mu) or mu <= 0.0:
        raise ValueError(f"mu must be finite and positive, got {mu!r}")
    return float(2.0 * np.pi * np.sqrt(semi_major_axis**3 / mu))


def circular_orbit_state(radius: float, mu: float = MU_SUN) -> tuple[FloatArray, FloatArray]:
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError(f"radius must be finite and positive, got {radius!r}")
    speed = float(np.sqrt(mu / radius))
    position = np.array([radius, 0.0, 0.0], dtype=np.float64)
    velocity = np.array([0.0, speed, 0.0], dtype=np.float64)
    return position, velocity


def eccentricity(position: FloatArray, velocity: FloatArray, mu: float = MU_SUN) -> float:
    if position.shape != (3,) or velocity.shape != (3,):
        raise ValueError("orbital state vectors must have shape (3,)")
    radius_vector = position
    radius = float(np.linalg.norm(position))
    if radius == 0.0:
        raise ValueError("singular two-body state: radius is zero")
    eccentricity_vector = (
        (float(np.dot(velocity, velocity)) - mu / radius) * radius_vector
        - float(np.dot(radius_vector, velocity)) * velocity
    ) / mu
    return float(np.linalg.norm(eccentricity_vector))
