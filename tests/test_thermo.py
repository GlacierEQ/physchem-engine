import math

import pytest

from physchem_engine.chemistry.thermo import (
    R_GAS,
    activation_energy_from_rates,
    equilibrium_constant,
    gibbs_free_energy,
    van_t_hoff,
)


def test_gibbs_matches_definition() -> None:
    result = gibbs_free_energy(enthalpy=100.0, entropy=0.2, temperature=300.0)
    assert result == pytest.approx(100.0 - 300.0 * 0.2, rel=1e-12)


def test_gibbs_sign_change_at_transition_temperature() -> None:
    enthalpy, entropy = 50_000.0, 100.0
    transition = enthalpy / entropy
    assert gibbs_free_energy(enthalpy, entropy, transition - 10.0) > 0.0
    assert gibbs_free_energy(enthalpy, entropy, transition + 10.0) < 0.0
    assert gibbs_free_energy(enthalpy, entropy, transition) == pytest.approx(0.0, abs=1e-9)


def test_equilibrium_constant_matches_definition() -> None:
    delta_g = -20_000.0
    temperature = 298.15
    expected = math.exp(-delta_g / (R_GAS * temperature))
    assert equilibrium_constant(delta_g, temperature) == pytest.approx(expected, rel=1e-12)
    assert equilibrium_constant(delta_g, temperature) > 1.0


def test_equilibrium_constant_favors_products_when_delta_g_negative() -> None:
    assert equilibrium_constant(-10_000.0, 298.15) > 1.0
    assert equilibrium_constant(10_000.0, 298.15) < 1.0


def test_equilibrium_constant_is_monotonic_in_delta_g() -> None:
    values = [equilibrium_constant(g, 300.0) for g in (-30_000.0, -10_000.0, 10_000.0)]
    assert values[0] > values[1] > values[2]


def test_van_t_hoff_recovers_ratio_for_given_enthalpy() -> None:
    t1, t2 = 300.0, 400.0
    delta_h = 40_000.0
    k2 = van_t_hoff(2.0, t1, t2, delta_h)
    expected = 2.0 * math.exp((delta_h / R_GAS) * (1.0 / t1 - 1.0 / t2))
    assert k2 == pytest.approx(expected, rel=1e-12)


def test_van_t_hoff_returns_k1_when_temperatures_equal() -> None:
    assert van_t_hoff(3.0, 350.0, 350.0, 25_000.0) == pytest.approx(3.0)


def test_activation_energy_round_trip() -> None:
    t1, t2 = 300.0, 350.0
    true_ea = 55_000.0
    rate1 = 1.0e10
    rate2 = rate1 * math.exp((-true_ea / R_GAS) * (1.0 / t2 - 1.0 / t1))
    recovered = activation_energy_from_rates(rate1, t1, rate2, t2)
    assert recovered == pytest.approx(true_ea, rel=1e-9)


def test_thermo_rejects_bad_temperature() -> None:
    with pytest.raises(ValueError, match="temperature must be positive"):
        gibbs_free_energy(1.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="temperature must be positive"):
        equilibrium_constant(1.0, -5.0)
    with pytest.raises(ValueError, match="temperatures must be positive"):
        van_t_hoff(1.0, 0.0, 300.0, 1.0)


def test_activation_energy_requires_distinct_temperatures() -> None:
    with pytest.raises(ValueError, match="must differ"):
        activation_energy_from_rates(1.0, 300.0, 2.0, 300.0)


def test_activation_energy_requires_positive_rates() -> None:
    with pytest.raises(ValueError, match="rates must be positive"):
        activation_energy_from_rates(0.0, 300.0, 2.0, 350.0)
