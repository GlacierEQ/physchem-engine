"""NASA-7 polynomial thermochemistry adapted from Cantera GRI-Mech 3.0 (BSD-3-Clause)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from scipy.optimize import brentq

from physchem_engine.chemistry.thermo import R_GAS

Coeffs7 = tuple[float, float, float, float, float, float, float]


@dataclass(frozen=True, slots=True)
class ThermoState:
    species: str
    temperature_k: float
    cp_j_mol_k: float
    enthalpy_j_mol: float
    entropy_j_mol_k: float
    gibbs_j_mol: float


@dataclass(frozen=True, slots=True)
class ReactionThermo:
    temperature_k: float
    delta_h_j_mol: float
    delta_s_j_mol_k: float
    delta_g_j_mol: float
    equilibrium_constant_kp: float


@dataclass(frozen=True, slots=True)
class Nasa7Species:
    name: str
    t_low: float
    t_mid: float
    t_high: float
    low_coeffs: Coeffs7
    high_coeffs: Coeffs7

    def evaluate(self, temperature_k: float) -> ThermoState:
        if not math.isfinite(temperature_k) or not self.t_low <= temperature_k <= self.t_high:
            msg = (
                f"temperature {temperature_k!r} K outside "
                f"[{self.t_low}, {self.t_high}] K for {self.name}"
            )
            raise ValueError(msg)
        c = self.low_coeffs if temperature_k <= self.t_mid else self.high_coeffs
        t = temperature_k
        t2 = t * t
        t3 = t2 * t
        t4 = t3 * t
        cp_r = c[0] + c[1] * t + c[2] * t2 + c[3] * t3 + c[4] * t4
        h_rt = (
            c[0]
            + 0.5 * c[1] * t
            + (1.0 / 3.0) * c[2] * t2
            + 0.25 * c[3] * t3
            + 0.2 * c[4] * t4
            + c[5] / t
        )
        s_r = (
            c[0] * math.log(t)
            + c[1] * t
            + 0.5 * c[2] * t2
            + (1.0 / 3.0) * c[3] * t3
            + 0.25 * c[4] * t4
            + c[6]
        )
        cp = cp_r * R_GAS
        h = h_rt * R_GAS * t
        s = s_r * R_GAS
        return ThermoState(self.name, t, cp, h, s, h - t * s)


GRI30_SPECIES: dict[str, Nasa7Species] = {
    "H2": Nasa7Species(
        "H2",
        200.0,
        1000.0,
        3500.0,
        (
            2.34433112,
            7.98052075e-3,
            -1.9478151e-5,
            2.01572094e-8,
            -7.37611761e-12,
            -917.935173,
            0.683010238,
        ),
        (
            3.3372792,
            -4.94024731e-5,
            4.99456778e-7,
            -1.79566394e-10,
            2.00255376e-14,
            -950.158922,
            -3.20502331,
        ),
    ),
    "O2": Nasa7Species(
        "O2",
        200.0,
        1000.0,
        3500.0,
        (
            3.78245636,
            -2.99673416e-3,
            9.84730201e-6,
            -9.68129509e-9,
            3.24372837e-12,
            -1063.94356,
            3.65767573,
        ),
        (
            3.28253784,
            1.48308754e-3,
            -7.57966669e-7,
            2.09470555e-10,
            -2.16717794e-14,
            -1088.45772,
            5.45323129,
        ),
    ),
    "H2O": Nasa7Species(
        "H2O",
        200.0,
        1000.0,
        3500.0,
        (
            4.19864056,
            -2.0364341e-3,
            6.52040211e-6,
            -5.48797062e-9,
            1.77197817e-12,
            -30293.7267,
            -0.849032208,
        ),
        (
            3.03399249,
            2.17691804e-3,
            -1.64072518e-7,
            -9.7041987e-11,
            1.68200992e-14,
            -30004.2971,
            4.9667701,
        ),
    ),
    "N2": Nasa7Species(
        "N2",
        298.0,
        1000.0,
        5000.0,
        (3.298677, 1.4082404e-3, -3.963222e-6, 5.641515e-9, -2.444854e-12, -1020.8999, 3.950372),
        (2.92664, 1.4879768e-3, -5.68476e-7, 1.0097038e-10, -6.753351e-15, -922.7977, 5.980528),
    ),
    "CO": Nasa7Species(
        "CO",
        200.0,
        1000.0,
        3500.0,
        (
            3.57953347,
            -6.1035368e-4,
            1.01681433e-6,
            9.07005884e-10,
            -9.04424499e-13,
            -14344.086,
            3.50840928,
        ),
        (
            2.71518561,
            2.06252743e-3,
            -9.98825771e-7,
            2.30053008e-10,
            -2.03647716e-14,
            -14151.8724,
            7.81868772,
        ),
    ),
    "CO2": Nasa7Species(
        "CO2",
        200.0,
        1000.0,
        3500.0,
        (
            2.35677352,
            8.98459677e-3,
            -7.12356269e-6,
            2.45919022e-9,
            -1.43699548e-13,
            -48371.9697,
            9.90105222,
        ),
        (
            3.85746029,
            4.41437026e-3,
            -2.21481404e-6,
            5.23490188e-10,
            -4.72084164e-14,
            -48759.166,
            2.27163806,
        ),
    ),
    "CH4": Nasa7Species(
        "CH4",
        200.0,
        1000.0,
        3500.0,
        (
            5.14987613,
            -0.0136709788,
            4.91800599e-5,
            -4.84743026e-8,
            1.66693956e-11,
            -10246.6476,
            -4.64130376,
        ),
        (
            0.074851495,
            0.0133909467,
            -5.73285809e-6,
            1.22292535e-9,
            -1.0181523e-13,
            -9468.34459,
            18.437318,
        ),
    ),
    "NH3": Nasa7Species(
        "NH3",
        200.0,
        1000.0,
        6000.0,
        (
            4.2860274,
            -4.660523e-3,
            2.1718513e-5,
            -2.2808887e-8,
            8.2638046e-12,
            -6741.7285,
            -0.62537277,
        ),
        (
            2.6344521,
            5.666256e-3,
            -1.7278676e-6,
            2.3867161e-10,
            -1.2578786e-14,
            -6544.6958,
            6.5662928,
        ),
    ),
    "NO": Nasa7Species(
        "NO",
        200.0,
        1000.0,
        6000.0,
        (4.2184763, -4.638976e-3, 1.1041022e-5, -9.3361354e-9, 2.803577e-12, 9844.623, 2.2808464),
        (
            3.2606056,
            1.1911043e-3,
            -4.2917048e-7,
            6.9457669e-11,
            -4.0336099e-15,
            9920.9746,
            6.3693027,
        ),
    ),
    "OH": Nasa7Species(
        "OH",
        200.0,
        1000.0,
        3500.0,
        (
            3.99201543,
            -2.40131752e-3,
            4.61793841e-6,
            -3.88113333e-9,
            1.3641147e-12,
            3615.08056,
            -0.103925458,
        ),
        (
            3.09288767,
            5.48429716e-4,
            1.26505228e-7,
            -8.79461556e-11,
            1.17412376e-14,
            3858.657,
            4.4766961,
        ),
    ),
}


def evaluate_nasa7(species: str, temperature_k: float) -> ThermoState:
    if species not in GRI30_SPECIES:
        raise ValueError(f"unknown GRI-3.0 species {species!r}")
    return GRI30_SPECIES[species].evaluate(temperature_k)


def reaction_thermo_nasa7(
    reactants: Mapping[str, float],
    products: Mapping[str, float],
    temperature_k: float,
) -> ReactionThermo:
    if not reactants or not products:
        raise ValueError("reactants and products must be non-empty")
    dh = 0.0
    ds = 0.0
    for sp, coeff in products.items():
        if coeff <= 0.0:
            raise ValueError(f"stoichiometric coefficient for {sp!r} must be positive")
        st = evaluate_nasa7(sp, temperature_k)
        dh += coeff * st.enthalpy_j_mol
        ds += coeff * st.entropy_j_mol_k
    for sp, coeff in reactants.items():
        if coeff <= 0.0:
            raise ValueError(f"stoichiometric coefficient for {sp!r} must be positive")
        st = evaluate_nasa7(sp, temperature_k)
        dh -= coeff * st.enthalpy_j_mol
        ds -= coeff * st.entropy_j_mol_k
    dg = dh - temperature_k * ds
    exponent = -dg / (R_GAS * temperature_k)
    kp = math.inf if exponent > 700.0 else (0.0 if exponent < -700.0 else math.exp(exponent))
    return ReactionThermo(temperature_k, dh, ds, dg, kp)


def adiabatic_flame_temperature(
    reactants: Mapping[str, float],
    products: Mapping[str, float],
    t_initial_k: float = 298.15,
    *,
    t_max_k: float = 3500.0,
) -> float:
    if not reactants or not products:
        raise ValueError("reactants and products must be non-empty")
    h_reactants = sum(
        moles * evaluate_nasa7(sp, t_initial_k).enthalpy_j_mol for sp, moles in reactants.items()
    )

    def residual(temp_k: float) -> float:
        h_prod = sum(
            moles * evaluate_nasa7(sp, temp_k).enthalpy_j_mol for sp, moles in products.items()
        )
        return h_prod - h_reactants

    t_low = max(GRI30_SPECIES[sp].t_low for sp in products)
    t_high = min(t_max_k, *(GRI30_SPECIES[sp].t_high for sp in products))
    return float(brentq(residual, t_low, t_high, xtol=1e-8))
