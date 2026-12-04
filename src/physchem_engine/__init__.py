"""Verified physics and chemistry numerics built on NumPy and SciPy."""

from physchem_engine.chemistry.kinetics import (
    arrhenius,
    first_order_decay,
    second_order_decay,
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

__version__ = "0.1.0"

__all__ = [
    "IntegratorResult",
    "__version__",
    "arrhenius",
    "balance_equation",
    "equilibrium_constant",
    "first_order_decay",
    "gibbs_free_energy",
    "kepler_period",
    "molar_mass",
    "rk4_step",
    "second_order_decay",
    "solve_ivp_rk45",
    "two_body_trajectory",
    "velocity_verlet_step",
]
