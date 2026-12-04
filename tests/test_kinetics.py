import math

import pytest

from physchem_engine.chemistry.kinetics import (
    BOLTZMANN_OVER_PLANCK,
    R_GAS,
    arrhenius,
    eyring_rate,
    first_order_decay,
    half_life_first_order,
    half_life_second_order,
    michaelis_menten,
    second_order_decay,
    temperature_for_rate,
)


def test_arrhenius_matches_reference_value() -> None:
    rate = arrhenius(
        pre_exponential=1.0e13,
        activation_energy=75_000.0,
        temperature=298.15,
    )
    expected = 1.0e13 * math.exp(-75_000.0 / (R_GAS * 298.15))
    assert rate == pytest.approx(expected, rel=1e-12)
    assert rate > 0.0


def test_arrhenius_halves_on_expected_temperature_shift() -> None:
    activation = 50_000.0
    t1 = 300.0
    t2 = temperature_for_rate(arrhenius(1.0e12, activation, t1) / 2.0, 1.0e12, activation)
    assert t2 < t1
    rate2 = arrhenius(1.0e12, activation, t2)
    assert rate2 == pytest.approx(arrhenius(1.0e12, activation, t1) / 2.0, rel=1e-9)


def test_rate_increases_with_temperature() -> None:
    activation = 60_000.0
    low = arrhenius(1.0e13, activation, 300.0)
    high = arrhenius(1.0e13, activation, 400.0)
    assert high > low > 0.0


def test_arrhenius_underflow_returns_zero_not_error() -> None:
    assert arrhenius(1.0e13, 2_000_000.0, 200.0) == 0.0


def test_arrhenius_stays_positive_below_underflow_guard() -> None:
    rate = arrhenius(1.0e13, 500_000.0, 200.0)
    assert 0.0 < rate < 1e-100


def test_first_order_decay_matches_analytic_half_life() -> None:
    rate = 0.05
    initial = 2.0
    half = half_life_first_order(rate)
    at_half = first_order_decay(initial, rate, half)
    assert at_half == pytest.approx(initial / 2.0, rel=1e-12)


def test_first_order_log_plot_is_linear() -> None:
    initial, rate = 1.0, 0.2
    t_values = [0.0, 1.0, 2.0, 3.0]
    logs = [math.log(first_order_decay(initial, rate, t)) for t in t_values]
    slopes = [
        (logs[i + 1] - logs[i]) / (t_values[i + 1] - t_values[i]) for i in range(len(t_values) - 1)
    ]
    for slope in slopes:
        assert slope == pytest.approx(-rate, rel=1e-12)


def test_second_order_decay_matches_analytic_half_life() -> None:
    rate, initial = 0.3, 1.5
    half = half_life_second_order(initial, rate)
    at_half = second_order_decay(initial, rate, half)
    assert at_half == pytest.approx(initial / 2.0, rel=1e-12)


def test_second_order_decays_slower_than_first_order() -> None:
    initial, rate, t = 1.0, 0.5, 5.0
    first = first_order_decay(initial, rate, t)
    second = second_order_decay(initial, rate, t)
    assert second > first


def test_decay_limits() -> None:
    assert first_order_decay(1.0, 1.0, 0.0) == pytest.approx(1.0)
    assert second_order_decay(1.0, 1.0, 0.0) == pytest.approx(1.0)
    assert first_order_decay(1.0, 1.0, 1.0e6) == pytest.approx(0.0, abs=1e-300)
    assert second_order_decay(0.0, 1.0, 5.0) == 0.0


def test_michaelis_menten_limits() -> None:
    vmax, km = 4.0, 2.0
    assert michaelis_menten(vmax, 0.0, km) == 0.0
    assert michaelis_menten(vmax, km, km) == pytest.approx(vmax / 2.0)
    assert michaelis_menten(vmax, 1.0e12, km) == pytest.approx(vmax, rel=1e-6)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {"pre_exponential": 0.0, "activation_energy": 1.0, "temperature": 300.0},
            "pre_exponential",
        ),
        ({"pre_exponential": 1.0e13, "activation_energy": 1.0, "temperature": 0.0}, "temperature"),
    ],
)
def test_arrhenius_rejects_bad_input(kwargs: dict[str, float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        arrhenius(**kwargs)


def test_decay_rejects_negative_inputs() -> None:
    with pytest.raises(ValueError, match="initial_concentration"):
        first_order_decay(-1.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="rate"):
        second_order_decay(1.0, -1.0, 1.0)
    with pytest.raises(ValueError, match="time"):
        first_order_decay(1.0, 1.0, -1.0)


def test_temperature_for_rate_rejects_target_above_prefactor() -> None:
    with pytest.raises(ValueError, match="target_rate must be below"):
        temperature_for_rate(2.0e13, 1.0e13, 50_000.0)


def test_eyring_rate_matches_closed_form_and_validates() -> None:
    dh, ds, temp = 75_000.0, -30.0, 298.15
    expected = BOLTZMANN_OVER_PLANCK * temp * math.exp(ds / R_GAS - dh / (R_GAS * temp))
    assert eyring_rate(dh, ds, temp) == pytest.approx(expected, rel=1e-12)
    assert eyring_rate(dh, ds, 350.0) > eyring_rate(dh, ds, 298.15)
    assert eyring_rate(2_000_000.0, 0.0, 100.0) == 0.0
    assert math.isinf(eyring_rate(-2_000_000.0, 0.0, 100.0))
    with pytest.raises(ValueError, match="temperature"):
        eyring_rate(dh, ds, 0.0)
    with pytest.raises(ValueError, match="transmission_coefficient"):
        eyring_rate(dh, ds, temp, transmission_coefficient=0.0)
    with pytest.raises(ValueError, match="gas_constant"):
        eyring_rate(dh, ds, temp, gas_constant=0.0)
    with pytest.raises(ValueError, match="finite"):
        eyring_rate(float("nan"), ds, temp)
