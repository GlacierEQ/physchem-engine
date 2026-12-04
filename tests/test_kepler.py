import numpy as np
import pytest

from physchem_engine.physics.kepler import (
    MOON_SEMI_MAJOR_AXIS_M,
    MU_EARTH,
    MU_MOON,
    MU_SUN,
    angular_momentum,
    circular_orbit_state,
    eccentricity,
    kepler_period,
    orbital_energy,
    two_body_trajectory,
)

EARTH_ORBIT_PERIOD_DAYS = 365.256
EARTH_ORBIT_RADIUS_M = 1.495978707e11
EARTH_ORBIT_ECCENTRICITY = 0.0167


def test_circular_orbit_energy_is_negative_and_matches_analytic() -> None:
    position, velocity = circular_orbit_state(EARTH_ORBIT_RADIUS_M, MU_SUN)
    energy = orbital_energy(MU_SUN, position, velocity)
    expected = -MU_SUN / (2.0 * EARTH_ORBIT_RADIUS_M)
    assert energy < 0.0
    assert energy == pytest.approx(expected, rel=1e-12)


def test_angular_momentum_is_perpendicular_for_planar_orbit() -> None:
    position, velocity = circular_orbit_state(EARTH_ORBIT_RADIUS_M, MU_SUN)
    momentum = angular_momentum(position, velocity)
    assert float(np.dot(momentum, position)) == pytest.approx(0.0, abs=1e-6)
    assert float(np.dot(momentum, velocity)) == pytest.approx(0.0, abs=1e-6)


def test_eccentricity_of_circular_orbit_is_zero() -> None:
    position, velocity = circular_orbit_state(EARTH_ORBIT_RADIUS_M, MU_SUN)
    assert eccentricity(position, velocity, MU_SUN) == pytest.approx(0.0, abs=1e-12)


def test_kepler_period_matches_earth_year() -> None:
    period_seconds = kepler_period(EARTH_ORBIT_RADIUS_M, MU_SUN)
    period_days = period_seconds / 86400.0
    assert period_days == pytest.approx(EARTH_ORBIT_PERIOD_DAYS, rel=1e-3)


def test_kepler_period_matches_lunar_month() -> None:
    mu_total = MU_EARTH + MU_MOON
    period_seconds = kepler_period(MOON_SEMI_MAJOR_AXIS_M, mu_total)
    period_days = period_seconds / 86400.0
    assert period_days == pytest.approx(27.3217, rel=1e-3)


def test_trajectory_conserves_energy_across_full_period() -> None:
    position, velocity = circular_orbit_state(EARTH_ORBIT_RADIUS_M, MU_SUN)
    period = kepler_period(EARTH_ORBIT_RADIUS_M, MU_SUN)

    result, conserved = two_body_trajectory(
        position,
        velocity,
        mu=MU_SUN,
        duration=period,
        steps=40000,
    )

    energy = conserved.energy
    relative_drift = float(np.max(np.abs(energy - energy[0])) / abs(energy[0]))
    assert relative_drift < 1e-6
    assert result.converged


def test_trajectory_conserves_angular_momentum_magnitude() -> None:
    position, velocity = circular_orbit_state(EARTH_ORBIT_RADIUS_M, MU_SUN)
    period = kepler_period(EARTH_ORBIT_RADIUS_M, MU_SUN)

    _, conserved = two_body_trajectory(position, velocity, mu=MU_SUN, duration=period, steps=40000)

    momenta = conserved.angular_momentum_magnitude
    relative_drift = float(np.max(np.abs(momenta - momenta[0])) / momenta[0])
    assert relative_drift < 1e-9


def test_orbit_returns_to_start_after_one_period() -> None:
    position, velocity = circular_orbit_state(EARTH_ORBIT_RADIUS_M, MU_SUN)
    period = kepler_period(EARTH_ORBIT_RADIUS_M, MU_SUN)

    result, _ = two_body_trajectory(position, velocity, mu=MU_SUN, duration=period, steps=40000)

    final_position = result.y[:3, -1]
    separation = float(np.linalg.norm(final_position - position))
    assert separation / EARTH_ORBIT_RADIUS_M < 1e-4


def test_two_body_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError, match="shape \\(3,\\)"):
        two_body_trajectory(np.zeros(2), np.zeros(3), duration=1.0, steps=10)


def test_two_body_rejects_nonpositive_duration() -> None:
    position, velocity = circular_orbit_state(1.0e11, MU_SUN)
    with pytest.raises(ValueError, match="duration must be positive"):
        two_body_trajectory(position, velocity, duration=0.0, steps=10)


def test_kepler_period_rejects_nonpositive_axis() -> None:
    with pytest.raises(ValueError, match="semi_major_axis"):
        kepler_period(0.0, MU_SUN)


def test_orbital_energy_rejects_zero_radius() -> None:
    with pytest.raises(ValueError, match="radius is zero"):
        orbital_energy(MU_SUN, np.zeros(3), np.ones(3))


@pytest.mark.slow
def test_eccentric_orbit_eccentricity_is_preserved() -> None:
    semi_major = 2.0e11
    target_ecc = 0.2
    perihelion = semi_major * (1.0 - target_ecc)

    speed = np.sqrt(MU_SUN * (2.0 / perihelion - 1.0 / semi_major))
    position = np.array([perihelion, 0.0, 0.0], dtype=np.float64)
    velocity = np.array([0.0, speed, 0.0], dtype=np.float64)

    result, _ = two_body_trajectory(
        position, velocity, mu=MU_SUN, duration=kepler_period(semi_major, MU_SUN), steps=200000
    )

    final_ecc = eccentricity(result.y[:3, -1], result.y[3:, -1], MU_SUN)
    assert final_ecc == pytest.approx(target_ecc, abs=1e-4)
