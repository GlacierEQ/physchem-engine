import numpy as np
import pytest

from physchem_engine.physics.yoshida import (
    integrate_nbody_yoshida4,
    nbody_accelerations,
)


def test_yoshida4_figure_eight_three_body_choreography_invariants() -> None:
    positions0 = np.array(
        [
            [0.97000436, -0.24308753, 0.0],
            [-0.97000436, 0.24308753, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    v3 = np.array([-0.93240737, -0.86473146, 0.0], dtype=np.float64)
    velocities0 = np.array([-0.5 * v3, -0.5 * v3, v3], dtype=np.float64)
    masses = np.array([1.0, 1.0, 1.0], dtype=np.float64)

    period = 6.32591398
    result = integrate_nbody_yoshida4(
        positions0,
        velocities0,
        masses,
        duration=period,
        steps=1000,
        g_const=1.0,
    )
    assert result.relative_energy_drift < 1e-8
    assert result.linear_momentum_drift < 1e-13
    assert result.angular_momentum_drift < 1e-13
    return_error = float(np.max(np.linalg.norm(result.positions[-1] - positions0, axis=1)))
    assert return_error < 1e-4


def test_yoshida4_sun_earth_jupiter_three_body_energy_conservation() -> None:
    m_sun = 1.98847e30
    m_earth = 5.9722e24
    m_jupiter = 1.89813e27
    au = 1.495978707e11
    r_jup = 5.2044 * au

    positions0 = np.array(
        [[0.0, 0.0, 0.0], [au, 0.0, 0.0], [r_jup, 0.0, 0.0]],
        dtype=np.float64,
    )
    v_earth = 29_784.8
    v_jup = 13_069.7
    v_sun_y = -(m_earth * v_earth + m_jupiter * v_jup) / m_sun
    velocities0 = np.array(
        [[0.0, v_sun_y, 0.0], [0.0, v_earth, 0.0], [0.0, v_jup, 0.0]],
        dtype=np.float64,
    )
    masses = np.array([m_sun, m_earth, m_jupiter], dtype=np.float64)

    result = integrate_nbody_yoshida4(
        positions0,
        velocities0,
        masses,
        duration=365.256 * 86400.0,
        steps=730,
    )
    assert result.relative_energy_drift < 1e-9
    assert result.linear_momentum_drift / (m_jupiter * v_jup) < 1e-13
    assert result.angular_momentum_drift / (m_jupiter * r_jup * v_jup) < 1e-13


def test_yoshida4_fourth_order_convergence() -> None:
    positions0 = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
    velocities0 = np.array([[0.0, 0.35, 0.0], [0.0, -0.35, 0.0]], dtype=np.float64)
    masses = np.array([1.0, 1.0], dtype=np.float64)

    coarse = integrate_nbody_yoshida4(
        positions0, velocities0, masses, duration=2.0, steps=20, g_const=1.0
    )
    fine = integrate_nbody_yoshida4(
        positions0, velocities0, masses, duration=2.0, steps=40, g_const=1.0
    )
    assert fine.relative_energy_drift < coarse.relative_energy_drift / 12.0


def test_yoshida4_validation() -> None:
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    vel = np.zeros_like(pos)
    masses = np.array([1.0, 1.0], dtype=np.float64)

    with pytest.raises(ValueError, match="coincident"):
        nbody_accelerations(np.zeros((2, 3)), masses, g_const=1.0)
    with pytest.raises(ValueError, match="shape"):
        integrate_nbody_yoshida4(np.zeros((2, 2)), vel, masses, duration=1.0, steps=10)
    with pytest.raises(ValueError, match="match"):
        integrate_nbody_yoshida4(pos, np.zeros((3, 3)), masses, duration=1.0, steps=10)
    with pytest.raises(ValueError, match="N >= 2"):
        integrate_nbody_yoshida4(pos[:1], vel[:1], masses[:1], duration=1.0, steps=10)
    with pytest.raises(ValueError, match="masses"):
        integrate_nbody_yoshida4(pos, vel, np.array([1.0, -1.0]), duration=1.0, steps=10)
    with pytest.raises(ValueError, match="duration"):
        integrate_nbody_yoshida4(pos, vel, masses, duration=0.0, steps=10)
    with pytest.raises(ValueError, match="g_const"):
        integrate_nbody_yoshida4(pos, vel, masses, duration=1.0, steps=10, g_const=-1.0)
