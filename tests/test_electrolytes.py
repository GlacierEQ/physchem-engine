import math

import pytest

from physchem_engine.chemistry.electrolytes import (
    davies_log_gamma,
    debye_huckel_a,
    debye_huckel_b,
    extended_log_gamma,
    ionic_strength,
    limiting_log_gamma,
)


def test_ionic_strength_matches_chempy_reference() -> None:
    assert ionic_strength([1e-3, 3e-3], [3, -1], require_neutral=True) == pytest.approx(
        0.006, rel=1e-15
    )
    assert ionic_strength([6.0, 4.0], [2, -3], require_neutral=True) == pytest.approx(
        30.0, rel=1e-15
    )


def test_debye_huckel_constants_water_298k_match_atkins_literature() -> None:
    dh_a = debye_huckel_a(relative_permittivity=78.38, temperature=298.15, solvent_density=997.047)
    dh_b = debye_huckel_b(relative_permittivity=78.38, temperature=298.15, solvent_density=997.047)
    dh_a_log10 = dh_a / math.log(10.0)
    assert dh_a_log10 == pytest.approx(0.509, abs=0.003)
    assert dh_b == pytest.approx(3.285e9, rel=5e-3)


def test_activity_coefficient_models_limits_and_ordering() -> None:
    dh_a = debye_huckel_a(78.38, 298.15, 997.047)
    dh_b = debye_huckel_b(78.38, 298.15, 997.047)

    assert limiting_log_gamma(0.0, 1, dh_a) == 0.0
    assert extended_log_gamma(0.0, 1, 3e-10, dh_a, dh_b) == 0.0
    assert davies_log_gamma(0.0, 1, dh_a) == 0.0

    lim = limiting_log_gamma(0.01, 1, dh_a)
    ext = extended_log_gamma(0.01, 1, 3.0e-10, dh_a, dh_b)
    dav = davies_log_gamma(0.01, 1, dh_a)
    assert lim < ext < 0.0
    assert lim < dav < 0.0


def test_electrolytes_validation() -> None:
    with pytest.raises(ValueError, match="electroneutral"):
        ionic_strength([0.1, 0.2], [1, -1], require_neutral=True)
    with pytest.raises(ValueError, match="same length"):
        ionic_strength([0.1], [1, -1])
    with pytest.raises(ValueError, match="at least one"):
        ionic_strength([], [])
    with pytest.raises(ValueError, match="molality"):
        ionic_strength([-0.1], [1])
    with pytest.raises(ValueError, match="charge"):
        ionic_strength([0.1], [float("nan")])

    for bad_kwargs in (
        {"relative_permittivity": 0.0, "temperature": 298.15, "solvent_density": 997.0},
        {"relative_permittivity": 78.38, "temperature": 0.0, "solvent_density": 997.0},
        {"relative_permittivity": 78.38, "temperature": 298.15, "solvent_density": 0.0},
        {
            "relative_permittivity": 78.38,
            "temperature": 298.15,
            "solvent_density": 997.0,
            "reference_molality": 0.0,
        },
    ):
        with pytest.raises(ValueError):
            debye_huckel_a(**bad_kwargs)
        with pytest.raises(ValueError):
            debye_huckel_b(**bad_kwargs)

    with pytest.raises(ValueError, match="ionic_str"):
        limiting_log_gamma(-0.1, 1, 1.17)
    with pytest.raises(ValueError, match="dh_a"):
        limiting_log_gamma(0.1, 1, 0.0)
    with pytest.raises(ValueError, match="reference_ionic_strength"):
        limiting_log_gamma(0.1, 1, 1.17, reference_ionic_strength=0.0)

    with pytest.raises(ValueError, match="ionic_str"):
        extended_log_gamma(-0.1, 1, 3e-10, 1.17, 3.28e9)
    with pytest.raises(ValueError, match="ion_size_m"):
        extended_log_gamma(0.1, 1, -1e-10, 1.17, 3.28e9)
    with pytest.raises(ValueError, match="dh_a and dh_b"):
        extended_log_gamma(0.1, 1, 3e-10, 0.0, 3.28e9)
    with pytest.raises(ValueError, match="reference_ionic_strength"):
        extended_log_gamma(0.1, 1, 3e-10, 1.17, 3.28e9, reference_ionic_strength=0.0)

    with pytest.raises(ValueError, match="ionic_str"):
        davies_log_gamma(-0.1, 1, 1.17)
    with pytest.raises(ValueError, match="dh_a"):
        davies_log_gamma(0.1, 1, 0.0)
    with pytest.raises(ValueError, match="reference_ionic_strength"):
        davies_log_gamma(0.1, 1, 1.17, reference_ionic_strength=0.0)
