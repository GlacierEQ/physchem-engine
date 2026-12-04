"""Ideal-gas chemical equilibrium via Gordon-McBride Gibbs free energy minimization."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from physchem_engine.chemistry.nasa7 import evaluate_nasa7
from physchem_engine.chemistry.stoichiometry import parse_formula
from physchem_engine.chemistry.thermo import R_GAS

STANDARD_PRESSURE_PA = 101_325.0
FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class EquilibriumResult:
    temperature_k: float
    pressure_pa: float
    species_moles: dict[str, float]
    mole_fractions: dict[str, float]
    total_moles: float
    gibbs_energy_j: float
    element_residual: float
    kkt_residual: float
    iterations: int


def _validate_scalars(
    species_names: Sequence[str],
    temperature_k: float,
    pressure_pa: float,
    max_iter: int,
    tol: float,
) -> None:
    if not species_names:
        raise ValueError("at least one species is required")
    if len(set(species_names)) != len(species_names):
        raise ValueError("duplicate species are not allowed")
    if not math.isfinite(temperature_k) or temperature_k <= 0.0:
        raise ValueError(f"temperature_k must be finite and positive, got {temperature_k!r}")
    if not math.isfinite(pressure_pa) or pressure_pa <= 0.0:
        raise ValueError(f"pressure_pa must be finite and positive, got {pressure_pa!r}")
    if max_iter < 1 or tol <= 0.0 or not math.isfinite(tol):
        raise ValueError("max_iter must be >= 1 and tol must be finite and positive")


def _build_element_constraints(
    species_names: Sequence[str],
    initial_moles: Mapping[str, float],
) -> tuple[FloatArray, FloatArray]:
    parsed = {sp: parse_formula(sp).counts for sp in species_names}
    elements = sorted({el for counts in parsed.values() for el in counts})
    a_mat = np.array(
        [[float(parsed[sp].get(el, 0)) for sp in species_names] for el in elements],
        dtype=np.float64,
    )
    b_vec = np.zeros(len(elements), dtype=np.float64)
    for sp, moles in initial_moles.items():
        if sp not in parsed:
            raise ValueError(f"initial species {sp!r} is not in species_names")
        if not math.isfinite(moles) or moles < 0.0:
            raise ValueError(f"initial moles for {sp!r} must be finite and non-negative")
        for idx, el in enumerate(elements):
            b_vec[idx] += float(parsed[sp].get(el, 0)) * moles
    if float(np.sum(b_vec)) <= 0.0:
        raise ValueError("total elemental abundance must be strictly positive")
    return a_mat, b_vec


def _solve_newton_step(
    a_mat: FloatArray,
    b_vec: FloatArray,
    n_vec: FloatArray,
    mu_vec: FloatArray,
) -> tuple[FloatArray, float]:
    n_elem = b_vec.size
    dim = n_elem + 1
    lhs = np.zeros((dim, dim), dtype=np.float64)
    rhs = np.zeros(dim, dtype=np.float64)

    an_mat = a_mat * n_vec[np.newaxis, :]
    lhs[:n_elem, :n_elem] = an_mat @ a_mat.T
    ak_n = an_mat.sum(axis=1)
    lhs[:n_elem, n_elem] = -ak_n
    lhs[n_elem, :n_elem] = -ak_n
    rhs[:n_elem] = (ak_n - b_vec) - (an_mat @ mu_vec)
    rhs[n_elem] = float(np.dot(n_vec, mu_vec))

    sol = np.linalg.solve(lhs, rhs)
    return sol[:n_elem], float(sol[n_elem])


def minimize_gibbs_equilibrium(
    species_names: Sequence[str],
    initial_moles: Mapping[str, float],
    temperature_k: float,
    pressure_pa: float = STANDARD_PRESSURE_PA,
    *,
    max_iter: int = 200,
    tol: float = 1e-12,
) -> EquilibriumResult:
    _validate_scalars(species_names, temperature_k, pressure_pa, max_iter, tol)
    a_mat, b_vec = _build_element_constraints(species_names, initial_moles)
    rt = R_GAS * temperature_k
    ln_p = math.log(pressure_pa / STANDARD_PRESSURE_PA)
    c_vec = np.array(
        [evaluate_nasa7(sp, temperature_k).gibbs_j_mol / rt + ln_p for sp in species_names],
        dtype=np.float64,
    )

    init_scale = max(sum(initial_moles.values()), 1.0)
    n_vec = np.array(
        [max(initial_moles.get(sp, 0.0), 1e-3 * init_scale) for sp in species_names],
        dtype=np.float64,
    )

    for iteration in range(1, max_iter + 1):
        n_tot = float(np.sum(n_vec))
        mu_vec = c_vec + np.log(n_vec / n_tot)
        pi_vec, d_ln_n_tot = _solve_newton_step(a_mat, b_vec, n_vec, mu_vec)
        d_ln_n = d_ln_n_tot - (a_mat.T @ pi_vec) - mu_vec
        max_step = float(np.max(np.abs(d_ln_n)))
        lam = 1.0 if max_step <= 2.0 else 2.0 / max_step
        n_vec = np.maximum(1e-30, n_vec * np.exp(lam * d_ln_n))

        n_tot = float(np.sum(n_vec))
        mu_next = c_vec + np.log(n_vec / n_tot)
        elem_res = float(np.max(np.abs(a_mat @ n_vec - b_vec)))
        active = n_vec > 1e-12 * n_tot
        kkt_res = float(np.max(np.abs(mu_next[active] + (a_mat.T @ pi_vec)[active])))
        if elem_res < tol and kkt_res < tol:
            gibbs_j = float(rt * np.dot(n_vec, mu_next))
            return EquilibriumResult(
                temperature_k=temperature_k,
                pressure_pa=pressure_pa,
                species_moles={sp: float(n_vec[i]) for i, sp in enumerate(species_names)},
                mole_fractions={sp: float(n_vec[i] / n_tot) for i, sp in enumerate(species_names)},
                total_moles=n_tot,
                gibbs_energy_j=gibbs_j,
                element_residual=elem_res,
                kkt_residual=kkt_res,
                iterations=iteration,
            )

    raise RuntimeError(f"Gibbs minimization failed to converge in {max_iter} steps")
