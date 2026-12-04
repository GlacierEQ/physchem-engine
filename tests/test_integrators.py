from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import NDArray

from physchem_engine.physics.integrators import (
    harmonic_exact,
    harmonic_omega,
    integrate_rk4,
    integrate_velocity_verlet,
    rk4_step,
    solve_ivp_rk45,
    velocity_verlet_step,
)

FloatArray = NDArray[np.float64]


def harmonic_rhs(mass: float, spring_constant: float) -> Callable[[float, FloatArray], FloatArray]:
    def rhs(_t: float, state: FloatArray) -> FloatArray:
        position, velocity = state
        return np.array([velocity, -spring_constant * position / mass], dtype=np.float64)

    return rhs


def harmonic_accelerator(
    spring_constant: float, mass: float
) -> Callable[[float, FloatArray], FloatArray]:
    def accelerator(_t: float, position: FloatArray) -> FloatArray:
        return -spring_constant * position / mass

    return accelerator


def test_omega_matches_closed_form() -> None:
    assert harmonic_omega(2.0, 8.0) == pytest.approx(2.0, rel=1e-12)
    assert harmonic_omega(1.0, 1.0) == pytest.approx(1.0, rel=1e-12)


def test_rk4_reproduces_harmonic_closed_form() -> None:
    mass, spring_constant = 1.0, 4.0
    omega = harmonic_omega(mass, spring_constant)
    amplitude, phase = 1.0, 0.0
    state0 = np.array([amplitude, -amplitude * omega * np.sin(phase)], dtype=np.float64)

    result = integrate_rk4(harmonic_rhs(mass, spring_constant), 0.0, 10.0, state0, steps=20000)

    expected = harmonic_exact(result.t, amplitude, omega, phase)
    assert np.max(np.abs(result.y[0] - expected)) < 1e-8


def test_rk4_energy_error_stays_bounded() -> None:
    mass, spring_constant = 1.0, 1.0
    state0 = np.array([1.0, 0.0], dtype=np.float64)
    result = integrate_rk4(harmonic_rhs(mass, spring_constant), 0.0, 100.0, state0, steps=100000)
    energy = 0.5 * mass * result.y[1] ** 2 + 0.5 * spring_constant * result.y[0] ** 2
    initial_energy = 0.5 * spring_constant * 1.0
    assert np.max(np.abs(energy - initial_energy)) / initial_energy < 1e-9


def test_velocity_verlet_conserves_energy_over_many_periods() -> None:
    mass, spring_constant = 1.0, 1.0
    position0 = np.array([1.0], dtype=np.float64)
    velocity0 = np.zeros(1, dtype=np.float64)

    result = integrate_velocity_verlet(
        harmonic_accelerator(spring_constant, mass),
        0.0,
        200.0,
        position0,
        velocity0,
        steps=200000,
    )

    positions = result.y[0]
    velocities = result.y[1]
    energy = 0.5 * mass * velocities**2 + 0.5 * spring_constant * positions**2
    drift = float(np.max(np.abs(energy - energy[0])) / energy[0])
    assert drift < 1e-4


def test_velocity_verlet_matches_closed_form_position() -> None:
    omega = 1.0
    position0 = np.array([1.0], dtype=np.float64)
    velocity0 = np.zeros(1, dtype=np.float64)
    result = integrate_velocity_verlet(
        lambda _t, p: -(omega**2) * p,
        0.0,
        10.0,
        position0,
        velocity0,
        steps=200000,
    )
    expected = np.cos(omega * result.t)
    assert np.max(np.abs(result.y[0] - expected)) < 1e-4


def test_solve_ivp_matches_rk4() -> None:
    mass, spring_constant = 1.0, 4.0
    omega = harmonic_omega(mass, spring_constant)
    state0 = np.array([1.0, 0.0], dtype=np.float64)

    reference = integrate_rk4(harmonic_rhs(mass, spring_constant), 0.0, 5.0, state0, steps=5000)
    adaptive = solve_ivp_rk45(harmonic_rhs(mass, spring_constant), (0.0, 5.0), state0)

    expected = harmonic_exact(adaptive.t, 1.0, omega, 0.0)
    assert adaptive.converged
    assert np.max(np.abs(adaptive.y[0] - expected)) < 1e-9
    assert reference.converged


def test_rk4_step_rejects_bad_input() -> None:
    rhs = harmonic_rhs(1.0, 1.0)
    with pytest.raises(ValueError, match="1-D"):
        rk4_step(rhs, 0.0, np.zeros((2, 2)), 0.1)
    with pytest.raises(ValueError, match="non-zero"):
        rk4_step(rhs, 0.0, np.zeros(2), 0.0)
    with pytest.raises(ValueError, match="finite"):
        rk4_step(rhs, 0.0, np.zeros(2), float("nan"))


def test_velocity_verlet_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="shapes must match"):
        velocity_verlet_step(lambda _t, p: p, 0.0, np.zeros(2), np.zeros(3), 0.1)


def test_integrator_rejects_nonpositive_steps() -> None:
    with pytest.raises(ValueError, match="steps must be >= 1"):
        integrate_rk4(harmonic_rhs(1.0, 1.0), 0.0, 1.0, np.zeros(2), steps=0)
    with pytest.raises(ValueError, match="t1 must exceed t0"):
        integrate_rk4(harmonic_rhs(1.0, 1.0), 1.0, 1.0, np.zeros(2), steps=10)


def test_nonfinite_state_raises() -> None:
    def exploding(_t: float, state: FloatArray) -> FloatArray:
        with np.errstate(over="ignore"):
            return np.array([state[0] * 1e300, state[1] * 1e300], dtype=np.float64)

    with pytest.raises(FloatingPointError):
        rk4_step(exploding, 0.0, np.array([1.0, 1.0]), 1.0)
