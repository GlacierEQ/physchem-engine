"""Command-line interface for physchem-engine."""

import argparse
import json
import sys
from typing import Any

from physchem_engine import __version__
from physchem_engine.chemistry.kinetics import arrhenius, first_order_decay, half_life_first_order
from physchem_engine.chemistry.stoichiometry import balance_equation, molar_mass
from physchem_engine.chemistry.thermo import equilibrium_constant, gibbs_free_energy
from physchem_engine.physics.kepler import MU_SUN, circular_orbit_state, kepler_period


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="physchem-engine",
        description="Verified physics and chemistry numerics.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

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

    decay_parser = subparsers.add_parser("decay", help="First-order decay concentration")
    decay_parser.add_argument("--c0", type=float, required=True, help="Initial concentration")
    decay_parser.add_argument("--k", type=float, required=True, help="Rate constant")
    decay_parser.add_argument("--t", type=float, required=True, help="Time")
    decay_parser.add_argument("--half-life", action="store_true", help="Report half-life instead")

    thermo_parser = subparsers.add_parser("gibbs", help="Gibbs free energy")
    thermo_parser.add_argument("--h", type=float, required=True, help="Enthalpy (J)")
    thermo_parser.add_argument("--s", type=float, required=True, help="Entropy (J/K)")
    thermo_parser.add_argument("--t", type=float, required=True, help="Temperature (K)")

    kepler_parser = subparsers.add_parser("orbit", help="Kepler period for a circular orbit")
    kepler_parser.add_argument("--radius", type=float, required=True, help="Orbital radius (m)")
    kepler_parser.add_argument(
        "--mu", type=float, default=MU_SUN, help="Standard gravitational parameter (m^3/s^2)"
    )

    eq_parser = subparsers.add_parser("equilibrium", help="Equilibrium constant from dG")
    eq_parser.add_argument("--dg", type=float, required=True, help="Gibbs energy (J/mol)")
    eq_parser.add_argument("--t", type=float, required=True, help="Temperature (K)")

    return parser


def _dispatch(args: argparse.Namespace) -> dict[str, Any]:
    if args.command == "mass":
        return {"formula": args.formula, "molar_mass": molar_mass(args.formula)}
    if args.command == "balance":
        return {"equation": args.equation, "coefficients": balance_equation(args.equation)}
    if args.command == "arrhenius":
        return {
            "temperature": args.t,
            "rate_constant": arrhenius(args.a, args.ea, args.t),
        }
    if args.command == "decay":
        if args.half_life:
            return {"rate_constant": args.k, "half_life": half_life_first_order(args.k)}
        return {
            "time": args.t,
            "concentration": first_order_decay(args.c0, args.k, args.t),
        }
    if args.command == "gibbs":
        return {
            "temperature": args.t,
            "gibbs_free_energy": gibbs_free_energy(args.h, args.s, args.t),
        }
    if args.command == "orbit":
        period = kepler_period(args.radius, args.mu)
        position, velocity = circular_orbit_state(args.radius, args.mu)
        return {
            "radius": args.radius,
            "period_seconds": period,
            "period_days": period / 86400.0,
            "circular_speed": float((velocity**2).sum() ** 0.5),
            "position": position.tolist(),
        }
    if args.command == "equilibrium":
        return {
            "temperature": args.t,
            "equilibrium_constant": equilibrium_constant(args.dg, args.t),
        }
    raise AssertionError(f"unhandled command {args.command!r}")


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
