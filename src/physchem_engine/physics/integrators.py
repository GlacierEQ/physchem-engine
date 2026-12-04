"""ODE integration routines verified against closed-form solutions."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

FloatArray = NDArray[np.float64]
Rhs = Callable[[float, FloatArray], FloatArray]
Accelerator = Callable[[float, FloatArray], FloatArray]


@dataclass(frozen=True, slots=True)
class IntegratorResult:
    t: FloatArray
    y: FloatArray
    nfev: int
    converged: bool

    @property
    def final_state(self) -> FloatArray:
        return self.y[:, -1]


def rk4_step(rhs: Rhs, t: float, y: FloatArray, h: float) -> FloatArray:
    if y.ndim != 1:
        raise ValueError(f"state must be 1-D, got shape {y.shape}")
    if not np.isfinite(h) or h == 0.0:
        raise ValueError(f"step must be finite and non-zero, got {h}")

    k1 = rhs(t, y)
    k2 = rhs(t + h / 2.0, y + h * k1 / 2.0)
    k3 = rhs(t + h / 2.0, y + h * k2 / 2.0)
    k4 = rhs(t + h, y + h * k3)
    if not (k1.shape == k2.shape == k3.shape == k4.shape == y.shape):
        raise ValueError("rhs returned inconsistent state shapes")

    result = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    if not np.all(np.isfinite(result)):
        raise FloatingPointError(f"rk4 produced non-finite state at t={t!r}")
    return result


def integrate_rk4(
    rhs: Rhs,
    t0: float,
    t1: float,
    y0: FloatArray,
    steps: int,
) -> IntegratorResult:
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if t1 <= t0:
        raise ValueError(f"t1 must exceed t0, got t0={t0!r} t1={t1!r}")

    h = (t1 - t0) / steps
    t_values = np.linspace(t0, t1, steps + 1, dtype=np.float64)
    trajectory = np.empty((y0.size, steps + 1), dtype=np.float64)
    trajectory[:, 0] = y0

    state = y0.astype(np.float64, copy=True)
    for index in range(steps):
        state = rk4_step(rhs, t_values[index], state, h)
        trajectory[:, index + 1] = state

    return IntegratorResult(t=t_values, y=trajectory, nfev=4 * steps, converged=True)


def velocity_verlet_step(
    accelerator: Accelerator,
    t: float,
    position: FloatArray,
    velocity: FloatArray,
    h: float,
) -> tuple[FloatArray, FloatArray]:
    if position.ndim != 1 or velocity.ndim != 1:
        raise ValueError("position and velocity must be 1-D")
    if position.shape != velocity.shape:
        raise ValueError(
            f"position and velocity shapes must match, got {position.shape} and {velocity.shape}"
        )
    if not np.isfinite(h) or h == 0.0:
        raise ValueError(f"step must be finite and non-zero, got {h}")

    acceleration_now = accelerator(t, position)
    if acceleration_now.shape != position.shape:
        raise ValueError("accelerator returned a shape that does not match position")

    new_position = position + velocity * h + 0.5 * acceleration_now * h**2
    if not np.all(np.isfinite(new_position)):
        raise FloatingPointError("velocity verlet produced a non-finite position")

    new_acceleration = accelerator(t + h, new_position)
    new_velocity = velocity + 0.5 * (acceleration_now + new_acceleration) * h
    if not np.all(np.isfinite(new_velocity)):
        raise FloatingPointError("velocity verlet produced a non-finite velocity")

    return new_position, new_velocity


def integrate_velocity_verlet(
    accelerator: Accelerator,
    t0: float,
    t1: float,
    position0: FloatArray,
    velocity0: FloatArray,
    steps: int,
) -> IntegratorResult:
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if t1 <= t0:
        raise ValueError(f"t1 must exceed t0, got t0={t0!r} t1={t1!r}")

    h = (t1 - t0) / steps
    t_values = np.linspace(t0, t1, steps + 1, dtype=np.float64)
    positions = np.empty((position0.size, steps + 1), dtype=np.float64)
    velocities = np.empty((velocity0.size, steps + 1), dtype=np.float64)
    positions[:, 0] = position0
    velocities[:, 0] = velocity0

    position = position0.astype(np.float64, copy=True)
    velocity = velocity0.astype(np.float64, copy=True)
    for index in range(steps):
        position, velocity = velocity_verlet_step(
            accelerator, t_values[index], position, velocity, h
        )
        positions[:, index + 1] = position
        velocities[:, index + 1] = velocity

    state = np.vstack((positions, velocities))
    return IntegratorResult(t=t_values, y=state, nfev=2 * steps, converged=True)


def solve_ivp_rk45(
    rhs: Rhs,
    t_span: tuple[float, float],
    y0: FloatArray,
    *,
    rtol: float = 1e-10,
    atol: float = 1e-13,
    max_step: float | None = None,
) -> IntegratorResult:
    if rtol <= 0.0 or atol <= 0.0:
        raise ValueError(f"tolerances must be positive, got rtol={rtol!r} atol={atol!r}")

    solution = solve_ivp(
        rhs,
        t_span,
        y0,
        method="RK45",
        rtol=rtol,
        atol=atol,
        max_step=np.inf if max_step is None else max_step,
        dense_output=False,
    )
    if not solution.success:
        raise RuntimeError(f"scipy RK45 failed: {solution.message}")

    return IntegratorResult(
        t=np.asarray(solution.t, dtype=np.float64),
        y=np.asarray(solution.y, dtype=np.float64),
        nfev=int(solution.nfev),
        converged=bool(solution.success),
    )


def harmonic_omega(mass: float, spring_constant: float) -> float:
    if mass <= 0.0:
        raise ValueError(f"mass must be positive, got {mass!r}")
    if spring_constant <= 0.0:
        raise ValueError(f"spring_constant must be positive, got {spring_constant!r}")
    return float(np.sqrt(spring_constant / mass))


def harmonic_exact(
    t: FloatArray,
    amplitude: float,
    omega: float,
    phase: float = 0.0,
) -> FloatArray:
    return amplitude * np.cos(omega * t + phase)
