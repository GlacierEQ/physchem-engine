import math

import numpy as np
import pytest

from physchem_engine.physics.kepler import (
    MU_EARTH,
    MU_SUN,
    angular_momentum,
    circular_orbit_state,
    kepler_period,
    orbital_energy,
)
from physchem_engine.physics.universal import (
    lagrange_coefficients,
    propagate_universal,
    stumpff_c2,
    stumpff_c3,
)


def test_stumpff_values_and_continuity() -> None:
    assert stumpff_c2(0.0) == pytest.approx(0.5, rel=1e-15)
    assert stumpff_c3(0.0) == pytest.approx(1.0 / 6.0, rel=1e-15)
    assert stumpff_c2(math.pi**2) == pytest.approx(2.0 / (math.pi**2), rel=1e-12)
    assert stumpff_c3(math.pi**2) == pytest.approx(1.0 / (math.pi**2), rel=1e-12)
    assert stumpff_c2(1.0 + 1e-9) == pytest.approx(stumpff_c2(1.0 - 1e-9), rel=1e-7)
    assert stumpff_c3(1.0 + 1e-9) == pytest.approx(stumpff_c3(1.0 - 1e-9), rel=1e-7)
    assert stumpff_c2(-1.0 - 1e-9) == pytest.approx(stumpff_c2(-1.0 + 1e-9), rel=1e-7)
    assert stumpff_c3(-1.0 - 1e-9) == pytest.approx(stumpff_c3(-1.0 + 1e-9), rel=1e-7)


def test_universal_propagator_curtis_example_3_7() -> None:
    r0 = np.array([7_000_000.0, -12_124_000.0, 0.0], dtype=np.float64)
    v0 = np.array([2_667.9, 4_621.0, 0.0], dtype=np.float64)
    pos, vel = propagate_universal(r0, v0, 3600.0, mu=MU_EARTH)

    assert pos[0] / 1000.0 == pytest.approx(-3297.77, rel=1e-3)
    assert pos[1] / 1000.0 == pytest.approx(7413.40, rel=1e-3)
    assert vel[0] / 1000.0 == pytest.approx(-8.2976, rel=1e-3)
    assert vel[1] / 1000.0 == pytest.approx(-0.9640, rel=1e-3)

    e0 = orbital_energy(MU_EARTH, r0, v0)
    e1 = orbital_energy(MU_EARTH, pos, vel)
    assert e1 == pytest.approx(e0, rel=1e-12)
    h0 = float(np.linalg.norm(angular_momentum(r0, v0)))
    h1 = float(np.linalg.norm(angular_momentum(pos, vel)))
    assert h1 == pytest.approx(h0, rel=1e-12)


def test_universal_propagator_elliptic_full_period_exact_return() -> None:
    radius = 1.495978707e11
    r0, v0 = circular_orbit_state(radius, MU_SUN)
    period = kepler_period(radius, MU_SUN)

    pos, vel = propagate_universal(r0, v0, period, mu=MU_SUN)
    assert float(np.linalg.norm(pos - r0)) / radius < 1e-10
    assert float(np.linalg.norm(vel - v0)) / float(np.linalg.norm(v0)) < 1e-10


def test_universal_propagator_parabolic_and_hyperbolic_conservation() -> None:
    r0 = np.array([7_000_000.0, 0.0, 0.0], dtype=np.float64)
    v_esc = math.sqrt(2.0 * MU_EARTH / 7_000_000.0)

    v_par = np.array([0.0, v_esc, 0.0], dtype=np.float64)
    pos_p, vel_p = propagate_universal(r0, v_par, 1800.0, mu=MU_EARTH)
    assert abs(orbital_energy(MU_EARTH, pos_p, vel_p)) < 1e-6
    assert float(np.linalg.norm(angular_momentum(pos_p, vel_p))) == pytest.approx(
        float(np.linalg.norm(angular_momentum(r0, v_par))), rel=1e-12
    )

    v_hyp = np.array([0.0, 1.3 * v_esc, 0.0], dtype=np.float64)
    pos_h, vel_h = propagate_universal(r0, v_hyp, 1800.0, mu=MU_EARTH)
    assert orbital_energy(MU_EARTH, pos_h, vel_h) == pytest.approx(
        orbital_energy(MU_EARTH, r0, v_hyp), rel=1e-12
    )
    assert float(np.linalg.norm(angular_momentum(pos_h, vel_h))) == pytest.approx(
        float(np.linalg.norm(angular_momentum(r0, v_hyp))), rel=1e-12
    )


def test_universal_zero_tof_and_validation() -> None:
    r0 = np.array([7_000_000.0, 0.0, 0.0], dtype=np.float64)
    v0 = np.array([0.0, 7_500.0, 0.0], dtype=np.float64)
    coeffs = lagrange_coefficients(MU_EARTH, r0, v0, 0.0)
    assert (coeffs.f, coeffs.g, coeffs.fdot, coeffs.gdot, coeffs.iterations) == (
        1.0,
        0.0,
        0.0,
        1.0,
        0,
    )

    with pytest.raises(ValueError, match="finite"):
        stumpff_c2(float("nan"))
    with pytest.raises(ValueError, match="finite"):
        stumpff_c3(float("inf"))
    with pytest.raises(ValueError, match="shape"):
        propagate_universal(np.zeros(2), v0, 10.0, mu=MU_EARTH)
    with pytest.raises(ValueError, match="radius is zero"):
        propagate_universal(np.zeros(3), v0, 10.0, mu=MU_EARTH)
    with pytest.raises(ValueError, match="mu"):
        propagate_universal(r0, v0, 10.0, mu=-1.0)
