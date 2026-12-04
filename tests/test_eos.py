import pytest

from physchem_engine.chemistry.eos import (
    peng_robinson_parameters,
    peng_robinson_pressure,
    solve_peng_robinson,
)


def test_peng_robinson_n_hexane_two_phase_matches_thermo_benchmark() -> None:
    res = solve_peng_robinson(
        tc=507.6, pc=3_025_000.0, omega=0.2975, temperature=400.0, pressure=1.0e6
    )
    assert res.phase == "l/g"
    assert res.liquid is not None
    assert res.vapor is not None

    assert res.liquid.molar_volume == pytest.approx(0.000156073184785, rel=1e-6)
    assert res.vapor.molar_volume == pytest.approx(0.0021418768167, rel=1e-6)
    assert res.liquid.h_departure == pytest.approx(-26111.8775716, rel=1e-5)
    assert res.vapor.h_departure == pytest.approx(-3549.30057795, rel=1e-5)
    assert res.liquid.s_departure == pytest.approx(-58.098447843, rel=1e-5)
    assert res.vapor.s_departure == pytest.approx(-6.4394518931, rel=1e-5)
    assert res.liquid.g_departure == pytest.approx(-2872.49843435, rel=1e-4)
    assert res.vapor.g_departure == pytest.approx(-973.51982071, rel=1e-4)

    p_liq = peng_robinson_pressure(507.6, 3_025_000.0, 0.2975, 400.0, res.liquid.molar_volume)
    p_vap = peng_robinson_pressure(507.6, 3_025_000.0, 0.2975, 400.0, res.vapor.molar_volume)
    assert p_liq == pytest.approx(1.0e6, rel=1e-9)
    assert p_vap == pytest.approx(1.0e6, rel=1e-9)


def test_peng_robinson_n_hexane_subcooled_liquid_matches_thermo_benchmark() -> None:
    res = solve_peng_robinson(
        tc=507.6, pc=3_025_000.0, omega=0.2975, temperature=299.0, pressure=1.0e6
    )
    assert res.phase == "l"
    assert res.liquid is not None
    assert res.vapor is None
    assert res.liquid.molar_volume == pytest.approx(0.000130222125139, rel=1e-6)
    assert res.liquid.h_departure == pytest.approx(-31134.75084, rel=1e-5)
    assert res.liquid.s_departure == pytest.approx(-72.47561931, rel=1e-5)


def test_peng_robinson_ideal_gas_limit_low_pressure() -> None:
    res = solve_peng_robinson(
        tc=190.564, pc=4_599_200.0, omega=0.01142, temperature=300.0, pressure=100.0
    )
    assert res.phase == "g"
    assert res.vapor is not None
    assert res.vapor.compressibility_z == pytest.approx(1.0, abs=1e-5)
    assert res.vapor.fugacity_coefficient == pytest.approx(1.0, abs=1e-5)
    assert abs(res.vapor.h_departure) < 1.0


def test_peng_robinson_validation() -> None:
    with pytest.raises(ValueError, match="tc"):
        peng_robinson_parameters(0.0, 1e6, 0.1, 300.0)
    with pytest.raises(ValueError, match="pc"):
        peng_robinson_parameters(500.0, -1.0, 0.1, 300.0)
    with pytest.raises(ValueError, match="pressure"):
        solve_peng_robinson(507.6, 3_025_000.0, 0.2975, 400.0, 0.0)
    with pytest.raises(ValueError, match="covolume"):
        peng_robinson_pressure(507.6, 3_025_000.0, 0.2975, 400.0, 1e-8)
