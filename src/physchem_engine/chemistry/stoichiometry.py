"""Equation balancing over the rationals and molar mass from atomic weights."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

ATOMIC_MASS: dict[str, float] = {
    "H": 1.008,
    "He": 4.002602,
    "Li": 6.94,
    "Be": 9.0121831,
    "B": 10.81,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "F": 18.998403163,
    "Ne": 20.1797,
    "Na": 22.98976928,
    "Mg": 24.305,
    "Al": 26.9815385,
    "Si": 28.085,
    "P": 30.973761998,
    "S": 32.06,
    "Cl": 35.45,
    "Ar": 39.948,
    "K": 39.0983,
    "Ca": 40.078,
    "Ti": 47.867,
    "Cr": 51.9961,
    "Mn": 54.938044,
    "Fe": 55.845,
    "Co": 58.933194,
    "Ni": 58.6934,
    "Cu": 63.546,
    "Zn": 65.38,
    "Ga": 69.723,
    "As": 74.921595,
    "Se": 78.971,
    "Br": 79.904,
    "Kr": 83.798,
    "Ag": 107.8682,
    "Cd": 112.414,
    "I": 126.90447,
    "Xe": 131.293,
    "Cs": 132.90545196,
    "Ba": 137.327,
    "W": 183.84,
    "Pt": 195.084,
    "Au": 196.966569,
    "Hg": 200.592,
    "Pb": 207.2,
    "U": 238.02891,
}


@dataclass(frozen=True, slots=True)
class ParsedSpecies:
    formula: str
    counts: dict[str, int]


class FormulaError(ValueError):
    pass


def _read_count(formula: str, index: int, error_label: str) -> tuple[int, int]:
    digits_start = index
    length = len(formula)
    while index < length and formula[index].isdigit():
        index += 1
    count = int(formula[digits_start:index]) if digits_start < index else 1
    if count < 1:
        raise FormulaError(f"zero {error_label} in {formula!r}")
    return count, index


def _merge_group(stack: list[dict[str, int]], formula: str, index: int) -> int:
    if len(stack) == 1:
        raise FormulaError(f"unbalanced closing bracket in {formula!r}")
    multiplier, next_index = _read_count(formula, index + 1, "group multiplier")
    group = stack.pop()
    target = stack[-1]
    for symbol, count in group.items():
        target[symbol] = target.get(symbol, 0) + count * multiplier
    return next_index


def _read_element(stack: list[dict[str, int]], formula: str, index: int) -> int:
    symbol_start = index
    index += 1
    length = len(formula)
    while index < length and formula[index].islower():
        index += 1
    symbol = formula[symbol_start:index]
    if symbol not in ATOMIC_MASS:
        raise FormulaError(f"unknown element {symbol!r} in {formula!r}")
    count, next_index = _read_count(formula, index, "atom count")
    stack[-1][symbol] = stack[-1].get(symbol, 0) + count
    return next_index


def parse_formula(formula: str) -> ParsedSpecies:
    if not formula or not formula.strip():
        raise FormulaError("formula must be non-empty")

    stack: list[dict[str, int]] = [{}]
    index = 0
    length = len(formula)
    while index < length:
        char = formula[index]
        if char in {"(", "["}:
            stack.append({})
            index += 1
        elif char in {")", "]"}:
            index = _merge_group(stack, formula, index)
        elif char.isupper():
            index = _read_element(stack, formula, index)
        else:
            raise FormulaError(f"unexpected character {char!r} in {formula!r}")

    if len(stack) != 1:
        raise FormulaError(f"unbalanced opening bracket in {formula!r}")
    counts = stack[0]
    if not counts:
        raise FormulaError(f"no elements parsed from {formula!r}")
    return ParsedSpecies(formula=formula, counts=counts)


def molar_mass(formula: str) -> float:
    parsed = parse_formula(formula)
    return float(sum(ATOMIC_MASS[symbol] * count for symbol, count in parsed.counts.items()))


def split_arrow(equation: str) -> tuple[list[str], list[str]]:
    normalized = equation.replace("\u2192", "->").replace("=", "->")
    if "->" not in normalized:
        raise FormulaError(f"equation must contain an arrow: {equation!r}")
    left, right = normalized.split("->", 1)
    reactants = [token.strip() for token in left.split("+") if token.strip()]
    products = [token.strip() for token in right.split("+") if token.strip()]
    if not reactants or not products:
        raise FormulaError(f"equation needs species on both sides: {equation!r}")
    return reactants, products


def _element_matrix(species: list[str]) -> tuple[list[str], list[list[Fraction]]]:
    formulas = [parse_formula(token) for token in species]
    elements: list[str] = []
    for parsed in formulas:
        for symbol in parsed.counts:
            if symbol not in elements:
                elements.append(symbol)
    elements.sort()

    rows: list[list[Fraction]] = []
    for symbol in elements:
        row = [Fraction(parsed.counts.get(symbol, 0)) for parsed in formulas]
        rows.append(row)
    return elements, rows


def _rref_rational(
    matrix: list[list[Fraction]],
) -> tuple[list[list[Fraction]], list[int]]:
    rows = len(matrix)
    cols = len(matrix[0])
    work = [row[:] for row in matrix]
    pivot_columns: list[int] = []
    pivot_row = 0
    for col in range(cols):
        pivot = next((r for r in range(pivot_row, rows) if work[r][col] != 0), None)
        if pivot is None:
            continue
        work[pivot_row], work[pivot] = work[pivot], work[pivot_row]
        divisor = work[pivot_row][col]
        work[pivot_row] = [value / divisor for value in work[pivot_row]]
        _eliminate_column(work, pivot_row, col)
        pivot_columns.append(col)
        pivot_row += 1
        if pivot_row == rows:
            break
    return work, pivot_columns


def _eliminate_column(work: list[list[Fraction]], pivot_row: int, col: int) -> None:
    pivot_values = work[pivot_row]
    for r, row in enumerate(work):
        if r != pivot_row and row[col] != 0:
            factor = row[col]
            work[r] = [a - factor * b for a, b in zip(row, pivot_values, strict=False)]


def _null_space_basis(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    if not matrix:
        return []
    cols = len(matrix[0])
    work, pivot_columns = _rref_rational(matrix)
    free_columns = [c for c in range(cols) if c not in pivot_columns]
    basis: list[list[Fraction]] = []
    for free in free_columns:
        vector = [Fraction(0) for _ in range(cols)]
        vector[free] = Fraction(1)
        for index, pivot_col in enumerate(pivot_columns):
            vector[pivot_col] = -work[index][free]
        basis.append(vector)
    return basis


def _orient_null_vector(vector: list[Fraction], n_reactants: int, equation: str) -> list[Fraction]:
    if all(value == 0 for value in vector):
        raise FormulaError(f"degenerate null space for {equation!r}")
    first_nonzero_reactant = next((v for v in vector[:n_reactants] if v != 0), None)
    if first_nonzero_reactant is None:
        raise FormulaError(f"every reactant has zero coefficient; check species in {equation!r}")
    if first_nonzero_reactant < 0:
        vector = [-value for value in vector]
    if any(v <= 0 for v in vector[:n_reactants]) or any(v >= 0 for v in vector[n_reactants:]):
        raise FormulaError(f"equation requires negative coefficient; check species in {equation!r}")
    return [abs(value) for value in vector]


def balance_equation(equation: str) -> list[str]:
    reactants, products = split_arrow(equation)
    _, matrix = _element_matrix(reactants + products)
    basis = _null_space_basis(matrix)
    if not basis:
        raise FormulaError(f"no non-trivial balancing found for {equation!r}")

    coefficients_as_fraction = _orient_null_vector(basis[0], len(reactants), equation)
    lcm_denominator = 1
    for value in coefficients_as_fraction:
        lcm_denominator = (
            lcm_denominator * value.denominator // _gcd(lcm_denominator, value.denominator)
        )
    coefficients = [int(value * lcm_denominator) for value in coefficients_as_fraction]
    if any(coefficient <= 0 for coefficient in coefficients):
        raise FormulaError(f"failed to balance {equation!r}")
    return [str(c) for c in coefficients]


def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return abs(a)


@lru_cache(maxsize=256)
def cached_molar_mass(formula: str) -> float:
    return molar_mass(formula)
