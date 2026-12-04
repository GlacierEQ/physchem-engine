import pytest

from physchem_engine.chemistry.nasa7 import (
    adiabatic_flame_temperature,
    evaluate_nasa7,
    reaction_thermo_nasa7,
)


def test_nasa7_species_match_nist_janaf_standard_state() -> None:
    h2o = evaluate_nasa7("H2O", 298.15)
    assert h2o.enthalpy_j_mol == pytest.approx(-241_826.0, rel=1e-3)
    assert h2o.cp_j_mol_k == pytest.approx(33.59, rel=2e-3)
    assert h2o.entropy_j_mol_k == pytest.approx(188.83, rel=2e-3)

    co2 = evaluate_nasa7("CO2", 298.15)
    assert co2.enthalpy_j_mol == pytest.approx(-393_510.0, rel=1e-3)
    assert co2.cp_j_mol_k == pytest.approx(37.13, rel=2e-3)

    ch4 = evaluate_nasa7("CH4", 298.15)
    assert ch4.enthalpy_j_mol == pytest.approx(-74_600.0, rel=1e-3)

    nh3 = evaluate_nasa7("NH3", 298.15)
    assert nh3.enthalpy_j_mol == pytest.approx(-45_940.0, rel=3e-3)

    o2_high = evaluate_nasa7("O2", 1500.0)
    assert o2_high.cp_j_mol_k > evaluate_nasa7("O2", 300.0).cp_j_mol_k


def test_methane_combustion_and_adiabatic_flame_temperature() -> None:
    rxn = reaction_thermo_nasa7(
        {"CH4": 1.0, "O2": 2.0},
        {"CO2": 1.0, "H2O": 2.0},
        298.15,
    )
    assert rxn.delta_h_j_mol == pytest.approx(-802_300.0, rel=2e-3)
    assert rxn.delta_g_j_mol < 0.0

    t_ad = adiabatic_flame_temperature(
        {"CH4": 1.0, "O2": 2.0, "N2": 7.52},
        {"CO2": 1.0, "H2O": 2.0, "N2": 7.52},
        298.15,
    )
    assert 2250.0 < t_ad < 2360.0


def test_nasa7_validation() -> None:
    with pytest.raises(ValueError, match="unknown"):
        evaluate_nasa7("Xe", 300.0)
    with pytest.raises(ValueError, match="outside"):
        evaluate_nasa7("H2O", 50.0)
    with pytest.raises(ValueError, match="non-empty"):
        reaction_thermo_nasa7({}, {"H2O": 1.0}, 300.0)
    with pytest.raises(ValueError, match="positive"):
        reaction_thermo_nasa7({"H2": -1.0}, {"H2O": 1.0}, 300.0)
    with pytest.raises(ValueError, match="positive"):
        reaction_thermo_nasa7({"H2": 1.0}, {"H2O": 0.0}, 300.0)
    with pytest.raises(ValueError, match="non-empty"):
        adiabatic_flame_temperature({}, {"CO2": 1.0})
