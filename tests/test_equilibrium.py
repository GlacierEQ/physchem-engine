import pytest

from physchem_engine.chemistry.equilibrium import (
    STANDARD_PRESSURE_PA,
    minimize_gibbs_equilibrium,
)
from physchem_engine.chemistry.nasa7 import reaction_thermo_nasa7


def test_water_gas_shift_equilibrium_matches_exact_kp() -> None:
    temp_k = 1000.0
    res = minimize_gibbs_equilibrium(
        ["CO", "H2O", "CO2", "H2"],
        {"CO": 1.0, "H2O": 1.0},
        temp_k,
        STANDARD_PRESSURE_PA,
    )
    assert res.element_residual < 1e-11
    assert res.kkt_residual < 1e-11
    assert res.total_moles == pytest.approx(2.0, rel=1e-11)

    m = res.species_moles
    kp_obs = (m["CO2"] * m["H2"]) / (m["CO"] * m["H2O"])
    kp_exact = reaction_thermo_nasa7(
        {"CO": 1.0, "H2O": 1.0}, {"CO2": 1.0, "H2": 1.0}, temp_k
    ).equilibrium_constant_kp
    assert kp_obs == pytest.approx(kp_exact, rel=1e-9)


def test_coupled_methane_reforming_and_haber_bosch_le_chatelier() -> None:
    temp_k = 1100.0
    smr_1 = minimize_gibbs_equilibrium(
        ["CH4", "H2O", "CO", "CO2", "H2"],
        {"CH4": 1.0, "H2O": 2.0},
        temp_k,
        STANDARD_PRESSURE_PA,
    )
    smr_10 = minimize_gibbs_equilibrium(
        ["CH4", "H2O", "CO", "CO2", "H2"],
        {"CH4": 1.0, "H2O": 2.0},
        temp_k,
        10.0 * STANDARD_PRESSURE_PA,
    )
    assert smr_10.species_moles["CH4"] > smr_1.species_moles["CH4"]
    y = smr_1.mole_fractions
    kp_smr_obs = (y["CO"] * y["H2"] ** 3) / (y["CH4"] * y["H2O"])
    kp_smr_exact = reaction_thermo_nasa7(
        {"CH4": 1.0, "H2O": 1.0}, {"CO": 1.0, "H2": 3.0}, temp_k
    ).equilibrium_constant_kp
    assert kp_smr_obs == pytest.approx(kp_smr_exact, rel=1e-8)

    nh3_1 = minimize_gibbs_equilibrium(
        ["N2", "H2", "NH3"], {"N2": 1.0, "H2": 3.0}, 700.0, STANDARD_PRESSURE_PA
    )
    nh3_100 = minimize_gibbs_equilibrium(
        ["N2", "H2", "NH3"], {"N2": 1.0, "H2": 3.0}, 700.0, 100.0 * STANDARD_PRESSURE_PA
    )
    assert nh3_100.species_moles["NH3"] > nh3_1.species_moles["NH3"]


def test_equilibrium_validation() -> None:
    with pytest.raises(ValueError, match="at least one"):
        minimize_gibbs_equilibrium([], {}, 1000.0)
    with pytest.raises(ValueError, match="duplicate"):
        minimize_gibbs_equilibrium(["H2", "H2"], {"H2": 1.0}, 1000.0)
    with pytest.raises(ValueError, match="temperature_k"):
        minimize_gibbs_equilibrium(["H2"], {"H2": 1.0}, 0.0)
    with pytest.raises(ValueError, match="pressure_pa"):
        minimize_gibbs_equilibrium(["H2"], {"H2": 1.0}, 1000.0, 0.0)
    with pytest.raises(ValueError, match="max_iter"):
        minimize_gibbs_equilibrium(["H2"], {"H2": 1.0}, 1000.0, max_iter=0)
    with pytest.raises(ValueError, match="not in species_names"):
        minimize_gibbs_equilibrium(["H2"], {"O2": 1.0}, 1000.0)
    with pytest.raises(ValueError, match="non-negative"):
        minimize_gibbs_equilibrium(["H2"], {"H2": -1.0}, 1000.0)
    with pytest.raises(ValueError, match="elemental abundance"):
        minimize_gibbs_equilibrium(["H2"], {"H2": 0.0}, 1000.0)
