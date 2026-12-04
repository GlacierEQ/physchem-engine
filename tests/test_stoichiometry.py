import pytest

from physchem_engine.chemistry.stoichiometry import (
    FormulaError,
    balance_equation,
    molar_mass,
    parse_formula,
    split_arrow,
)


def test_parse_simple_formula() -> None:
    parsed = parse_formula("H2O")
    assert parsed.counts == {"H": 2, "O": 1}


def test_parse_nested_groups() -> None:
    parsed = parse_formula("Ca(OH)2")
    assert parsed.counts == {"Ca": 1, "O": 2, "H": 2}


def test_parse_square_brackets_and_multipliers() -> None:
    parsed = parse_formula("[Cu(NH3)4]SO4")
    assert parsed.counts == {"Cu": 1, "N": 4, "H": 12, "S": 1, "O": 4}


def test_parse_two_letter_element() -> None:
    parsed = parse_formula("Fe2O3")
    assert parsed.counts == {"Fe": 2, "O": 3}


def test_parse_rejects_unknown_element() -> None:
    with pytest.raises(FormulaError, match="unknown element"):
        parse_formula("Xx2")


def test_parse_rejects_unbalanced_brackets() -> None:
    with pytest.raises(FormulaError, match="unbalanced opening"):
        parse_formula("Ca(OH2")
    with pytest.raises(FormulaError, match="unbalanced closing"):
        parse_formula("CaOH)2")


def test_parse_rejects_empty_and_garbage() -> None:
    with pytest.raises(FormulaError, match="non-empty"):
        parse_formula("")
    with pytest.raises(FormulaError, match="unexpected character"):
        parse_formula("H2O!")


def test_molar_mass_water_matches_literature() -> None:
    assert molar_mass("H2O") == pytest.approx(18.015, abs=0.002)


def test_molar_mass_carbon_dioxide_matches_literature() -> None:
    assert molar_mass("CO2") == pytest.approx(44.009, abs=0.002)


def test_molar_mass_glucose_matches_literature() -> None:
    assert molar_mass("C6H12O6") == pytest.approx(180.156, abs=0.01)


def test_molar_mass_is_additive_over_groups() -> None:
    assert molar_mass("Ca(OH)2") == pytest.approx(
        molar_mass("Ca") + 2 * molar_mass("O") + 2 * molar_mass("H"), rel=1e-12
    )


def test_split_arrow_handles_unicode_and_equals() -> None:
    left, right = split_arrow("H2 + O2 → H2O")
    assert left == ["H2", "O2"]
    assert right == ["H2O"]
    left2, right2 = split_arrow("CH4 + O2 = CO2 + H2O")
    assert left2 == ["CH4", "O2"]
    assert right2 == ["CO2", "H2O"]


def test_split_arrow_requires_arrow() -> None:
    with pytest.raises(FormulaError, match="must contain an arrow"):
        split_arrow("H2 O2 H2O")


def _coefficients(equation: str) -> list[int]:
    return [int(c) for c in balance_equation(equation)]


def _assert_balanced(equation: str) -> list[int]:
    coeffs = _coefficients(equation)
    reactants, products = split_arrow(equation)
    left, right = reactants, products

    from physchem_engine.chemistry.stoichiometry import parse_formula

    counts: dict[str, int] = {}
    for token, coefficient in zip(left, coeffs[: len(left)], strict=False):
        for element, n in parse_formula(token).counts.items():
            counts[element] = counts.get(element, 0) + n * coefficient
    for token, coefficient in zip(right, coeffs[len(left) :], strict=False):
        for element, n in parse_formula(token).counts.items():
            counts[element] = counts.get(element, 0) - n * coefficient
    assert all(v == 0 for v in counts.values()), f"unbalanced: {equation} -> {coeffs}"
    return coeffs


@pytest.mark.parametrize(
    "equation",
    [
        "H2 + O2 -> H2O",
        "CH4 + O2 -> CO2 + H2O",
        "Fe + O2 -> Fe2O3",
        "Al + O2 -> Al2O3",
        "C3H8 + O2 -> CO2 + H2O",
        "KMnO4 + HCl -> KCl + MnCl2 + H2O + Cl2",
        "N2 + H2 -> NH3",
        "C2H6 + O2 -> CO2 + H2O",
        "P4 + O2 -> P2O5",
        "S + O2 -> SO2",
        "NH3 + O2 -> NO + H2O",
        "CaCO3 -> CaO + CO2",
    ],
)
def test_balanced_equations_conserve_every_element(equation: str) -> None:
    coeffs = _assert_balanced(equation)
    assert all(c > 0 for c in coeffs)


def test_hydrogen_combustion_coefficients() -> None:
    assert _coefficients("H2 + O2 -> H2O") == [2, 1, 2]


def test_iron_oxidation_coefficients() -> None:
    assert _coefficients("Fe + O2 -> Fe2O3") == [4, 3, 2]


def test_ammonia_synthesis_coefficients() -> None:
    assert _coefficients("N2 + H2 -> NH3") == [1, 3, 2]


def test_coefficients_are_coprime() -> None:
    from functools import reduce
    from math import gcd

    coeffs = _coefficients("CH4 + O2 -> CO2 + H2O")
    assert reduce(gcd, coeffs) == 1


def test_balance_rejects_impossible_equation() -> None:
    with pytest.raises(FormulaError):
        balance_equation("H2 -> Fe2O3")
