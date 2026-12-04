"""Command-line interface for physchem-engine."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

import numpy as np

from physchem_engine import __version__
from physchem_engine.chemistry.eos import solve_peng_robinson
from physchem_engine.chemistry.equilibrium import STANDARD_PRESSURE_PA, minimize_gibbs_equilibrium
from physchem_engine.chemistry.kinetics import (
    arrhenius,
    eyring_rate,
    first_order_decay,
    half_life_first_order,
)
from physchem_engine.chemistry.nasa7 import evaluate_nasa7
from physchem_engine.chemistry.stoichiometry import balance_equation, molar_mass
from physchem_engine.chemistry.thermo import equilibrium_constant, gibbs_free_energy
from physchem_engine.physics.kepler import MU_SUN, circular_orbit_state, kepler_period
from physchem_engine.physics.universal import propagate_universal


def _add_chemistry_parsers(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    mass_parser = subparsers.add_parser("mass", help="Molar mass of a formula")
    mass_parser.add_argument("formula", help="Chemical formula, e.g. H2O")

    balance_parser = subparsers.add_parser("balance", help="Balance a chemical equation")
    balance_parser.add_argument("equation", help="e.g. 'H2 + O2 -> H2O'")

    arrhenius_parser = subparsers.add_parser("arrhenius", help="Rate constant from Arrhenius")
    arrhenius_parser.add_argument("--a", type=float, required=True, help="Pre-exponential factor")
    arrhenius_parser.add_argument(
        "--ea", type=float, required=True, help="Activation energy (J/mol)"
    )
    arrhenius_parser.add_argument("--t", type=float, required=True, help="Temperature (K)")

    eyring_parser = subparsers.add_parser("eyring", help="Transition-state Eyring rate constant")
    eyring_parser.add_argument(
        "--dh", type=float, required=True, help="Activation enthalpy (J/mol)"
    )
    eyring_parser.add_argument(
        "--ds", type=float, required=True, help="Activation entropy (J/(mol*K))"
    )
    eyring_parser.add_argument("--t", type=float, required=True, help="Temperature (K)")

    decay_parser = subparsers.add_parser("decay", help="First-order decay concentration")
    decay_parser.add_argument("--c0", type=float, required=True, help="Initial concentration")
    decay_parser.add_argument("--k", type=float, required=True, help="Rate constant")
    decay_parser.add_argument("--t", type=float, required=True, help="Time")
    decay_parser.add_argument("--half-life", action="store_true", help="Report half-life instead")

    thermo_parser = subparsers.add_parser("gibbs", help="Gibbs free energy")
    thermo_parser.add_argument("--h", type=float, required=True, help="Enthalpy (J)")
    thermo_parser.add_argument("--s", type=float, required=True, help="Entropy (J/K)")
    thermo_parser.add_argument("--t", type=float, required=True, help="Temperature (K)")

    eq_parser = subparsers.add_parser("equilibrium", help="Equilibrium constant from dG")
    eq_parser.add_argument("--dg", type=float, required=True, help="Gibbs energy (J/mol)")
    eq_parser.add_argument("--t", type=float, required=True, help="Temperature (K)")

    eos_parser = subparsers.add_parser("eos", help="Peng-Robinson cubic equation of state")
    eos_parser.add_argument("--tc", type=float, required=True, help="Critical temperature (K)")
    eos_parser.add_argument("--pc", type=float, required=True, help="Critical pressure (Pa)")
    eos_parser.add_argument("--omega", type=float, required=True, help="Acentric factor (-)")
    eos_parser.add_argument("--t", type=float, required=True, help="Temperature (K)")
    eos_parser.add_argument("--p", type=float, required=True, help="Pressure (Pa)")

    nasa_parser = subparsers.add_parser("nasa7", help="NASA-7 GRI-3.0 species thermodynamics")
    nasa_parser.add_argument("species", help="Species name, e.g. H2O, CO2, CH4")
    nasa_parser.add_argument("--t", type=float, required=True, help="Temperature (K)")

    gibbs_eq_parser = subparsers.add_parser(
        "gibbs-eq", help="Ideal-gas chemical equilibrium via Gibbs minimization"
    )
    gibbs_eq_parser.add_argument("--species", nargs="+", required=True, help="Candidate species")
    gibbs_eq_parser.add_argument(
        "--init",
        nargs="+",
        required=True,
        help="Initial moles as SPECIES=MOLES pairs, e.g. CO=1 H2O=1",
    )
    gibbs_eq_parser.add_argument("--t", type=float, required=True, help="Temperature (K)")
    gibbs_eq_parser.add_argument(
        "--p", type=float, default=STANDARD_PRESSURE_PA, help="Pressure (Pa)"
    )


def _add_physics_parsers(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    kepler_parser = subparsers.add_parser("orbit", help="Kepler period for a circular orbit")
    kepler_parser.add_argument("--radius", type=float, required=True, help="Orbital radius (m)")
    kepler_parser.add_argument(
        "--mu", type=float, default=MU_SUN, help="Standard gravitational parameter (m^3/s^2)"
    )

    prop_parser = subparsers.add_parser("propagate", help="Universal-variable Kepler propagation")
    prop_parser.add_argument(
        "--r0", type=float, nargs=3, required=True, help="Initial position (m)"
    )
    prop_parser.add_argument(
        "--v0", type=float, nargs=3, required=True, help="Initial velocity (m/s)"
    )
    prop_parser.add_argument("--tof", type=float, required=True, help="Time of flight (s)")
    prop_parser.add_argument(
        "--mu", type=float, default=MU_SUN, help="Standard gravitational parameter (m^3/s^2)"
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="physchem-engine",
        description="Verified physics and chemistry numerics.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_chemistry_parsers(subparsers)
    _add_physics_parsers(subparsers)
    return parser


def _cmd_orbit(args: argparse.Namespace) -> dict[str, Any]:
    period = kepler_period(args.radius, args.mu)
    position, velocity = circular_orbit_state(args.radius, args.mu)
    return {
        "radius": args.radius,
        "period_seconds": period,
        "period_days": period / 86400.0,
        "circular_speed": float((velocity**2).sum() ** 0.5),
        "position": position.tolist(),
    }


def _cmd_propagate(args: argparse.Namespace) -> dict[str, Any]:
    r0 = np.array(args.r0, dtype=np.float64)
    v0 = np.array(args.v0, dtype=np.float64)
    pos, vel = propagate_universal(r0, v0, args.tof, mu=args.mu)
    return {"position": pos.tolist(), "velocity": vel.tolist()}


def _cmd_eos(args: argparse.Namespace) -> dict[str, Any]:
    res = solve_peng_robinson(args.tc, args.pc, args.omega, args.t, args.p)
    return {
        "temperature": res.temperature,
        "pressure": res.pressure,
        "phase": res.phase,
        "liquid": asdict(res.liquid) if res.liquid is not None else None,
        "vapor": asdict(res.vapor) if res.vapor is not None else None,
    }


def _cmd_decay(args: argparse.Namespace) -> dict[str, Any]:
    if args.half_life:
        return {"rate_constant": args.k, "half_life": half_life_first_order(args.k)}
    return {
        "time": args.t,
        "concentration": first_order_decay(args.c0, args.k, args.t),
    }


def _cmd_gibbs_eq(args: argparse.Namespace) -> dict[str, Any]:
    initial: dict[str, float] = {}
    for token in args.init:
        if "=" not in token:
            raise ValueError(f"expected SPECIES=MOLES, got {token!r}")
        sp, raw_moles = token.split("=", 1)
        initial[sp.strip()] = float(raw_moles)
    return asdict(minimize_gibbs_equilibrium(args.species, initial, args.t, args.p))


HANDLERS: dict[str, Callable[[argparse.Namespace], dict[str, Any]]] = {
    "mass": lambda a: {"formula": a.formula, "molar_mass": molar_mass(a.formula)},
    "balance": lambda a: {"equation": a.equation, "coefficients": balance_equation(a.equation)},
    "arrhenius": lambda a: {"temperature": a.t, "rate_constant": arrhenius(a.a, a.ea, a.t)},
    "eyring": lambda a: {"temperature": a.t, "rate_constant": eyring_rate(a.dh, a.ds, a.t)},
    "decay": _cmd_decay,
    "gibbs": lambda a: {
        "temperature": a.t,
        "gibbs_free_energy": gibbs_free_energy(a.h, a.s, a.t),
    },
    "equilibrium": lambda a: {
        "temperature": a.t,
        "equilibrium_constant": equilibrium_constant(a.dg, a.t),
    },
    "eos": _cmd_eos,
    "nasa7": lambda a: asdict(evaluate_nasa7(a.species, a.t)),
    "gibbs-eq": _cmd_gibbs_eq,
    "orbit": _cmd_orbit,
    "propagate": _cmd_propagate,
}


def _dispatch(args: argparse.Namespace) -> dict[str, Any]:
    handler = HANDLERS.get(args.command)
    if handler is None:
        raise AssertionError(f"unhandled command {args.command!r}")
    return handler(args)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        payload = _dispatch(args)
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 2
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
