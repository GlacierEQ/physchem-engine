"""Verified physics and chemistry numerics built on NumPy and SciPy."""

from physchem_engine.chemistry.electrolytes import (
    davies_log_gamma,
    debye_huckel_a,
    debye_huckel_b,
    extended_log_gamma,
    ionic_strength,
    limiting_log_gamma,
)
from physchem_engine.chemistry.eos import (
    PengRobinsonPhase,
    PengRobinsonResult,
    peng_robinson_parameters,
    peng_robinson_pressure,
    solve_peng_robinson,
)
from physchem_engine.chemistry.equilibrium import (
    EquilibriumResult,
    minimize_gibbs_equilibrium,
)
from physchem_engine.chemistry.kinetics import (
    arrhenius,
    eyring_rate,
    first_order_decay,
    second_order_decay,
)
from physchem_engine.chemistry.nasa7 import (
    GRI30_SPECIES,
    Nasa7Species,
    ReactionThermo,
    ThermoState,
    adiabatic_flame_temperature,
    evaluate_nasa7,
    reaction_thermo_nasa7,
)
from physchem_engine.chemistry.stoichiometry import balance_equation, molar_mass
from physchem_engine.chemistry.thermo import equilibrium_constant, gibbs_free_energy
from physchem_engine.physics.integrators import (
    IntegratorResult,
    rk4_step,
    solve_ivp_rk45,
    velocity_verlet_step,
)
from physchem_engine.physics.kepler import kepler_period, two_body_trajectory
from physchem_engine.physics.universal import (
    LagrangeCoefficients,
    lagrange_coefficients,
    propagate_universal,
    stumpff_c2,
    stumpff_c3,
)
from physchem_engine.physics.yoshida import (
    NBodyResult,
    integrate_nbody_yoshida4,
    nbody_accelerations,
    nbody_invariants,
    yoshida4_nbody_step,
)

__version__ = "0.3.0"

__all__ = [
    "GRI30_SPECIES",
    "EquilibriumResult",
    "IntegratorResult",
    "LagrangeCoefficients",
    "NBodyResult",
    "Nasa7Species",
    "PengRobinsonPhase",
    "PengRobinsonResult",
    "ReactionThermo",
    "ThermoState",
    "__version__",
    "adiabatic_flame_temperature",
    "arrhenius",
    "balance_equation",
    "davies_log_gamma",
    "debye_huckel_a",
    "debye_huckel_b",
    "equilibrium_constant",
    "evaluate_nasa7",
    "extended_log_gamma",
    "eyring_rate",
    "first_order_decay",
    "gibbs_free_energy",
    "integrate_nbody_yoshida4",
    "ionic_strength",
    "kepler_period",
    "lagrange_coefficients",
    "limiting_log_gamma",
    "minimize_gibbs_equilibrium",
    "molar_mass",
    "nbody_accelerations",
    "nbody_invariants",
    "peng_robinson_parameters",
    "peng_robinson_pressure",
    "propagate_universal",
    "reaction_thermo_nasa7",
    "rk4_step",
    "second_order_decay",
    "solve_ivp_rk45",
    "solve_peng_robinson",
    "stumpff_c2",
    "stumpff_c3",
    "two_body_trajectory",
    "velocity_verlet_step",
    "yoshida4_nbody_step",
]
