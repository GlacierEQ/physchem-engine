# physchem-engine

Verified physics and chemistry numerics built on NumPy and SciPy. Every routine
is checked against a closed-form solution or a literature value, not against
itself.

## What it does

| Area | Routine | Verified against |
|---|---|---|
| Physics | classical RK4 integrator | harmonic oscillator closed form, energy drift < 1e-9 |
| Physics | velocity Verlet (symplectic) | energy conserved over 200 periods, drift < 1e-4 |
| Physics | adaptive RK45 via SciPy | agrees with RK4 and the analytic solution to 1e-9 |
| Physics | two-body Kepler propagation | Earth year, lunar month, energy and angular momentum conservation |
| Physics | Stumpff & Vallado universal Kepler propagator (`poliastro`, MIT) | Curtis Ex. 3.7, elliptic full-period return, parabolic & hyperbolic invariants |
| Physics | 4th-order symplectic Yoshida N-body integrator (Yoshida 1990) | Figure-8 3-body choreography & Sun-Earth-Jupiter energy ($\Delta E/E_0 < 10^{-8}$) & momentum conservation |
| Chemistry | NASA-7 GRI-3.0 thermochemistry (`Cantera/cantera`, BSD-3) | NIST-JANAF 298.15 K $H^\circ, C_p^\circ, S^\circ$ & CH4-air adiabatic flame temperature |
| Chemistry | Chemical equilibrium Gibbs minimization (Gordon-McBride) | Exact $K_p$ for WGS, coupled 5-species methane reforming, Haber-Bosch pressure shift |
| Chemistry | Arrhenius & Eyring transition-state kinetics (`chempy`, BSD-2) | closed-form values, CODATA $k_B/h$, temperature scaling |
| Chemistry | Peng-Robinson cubic EOS (`thermo`, MIT) | n-hexane two-phase & subcooled liquid benchmarks ($V, H_{\text{dep}}, S_{\text{dep}}, G_{\text{dep}}$) |
| Chemistry | Debye-Huckel & Davies electrolytes (`chempy`, BSD-2) | Atkins water 298.15 K $A_{10} \approx 0.509$, electroneutral ionic strength |
| Chemistry | first/second-order decay | analytic half-life to 1e-12 |
| Chemistry | Gibbs free energy, `K_eq`, van 't Hoff | definition round-trips, sign transitions |
| Chemistry | equation balancing | rational null space over ℚ; every element conserved |
| Chemistry | molar mass | water 18.015, CO2 44.009, glucose 180.156 |

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream licenses and attribution.

## Install

```sh
uv sync
```

Requires Python 3.14+.

## Run

```sh
uv run physchem-engine mass H2O
uv run physchem-engine balance "Fe + O2 -> Fe2O3"
uv run physchem-engine arrhenius --a 1e13 --ea 75000 --t 298.15
uv run physchem-engine decay --c0 2.0 --k 0.05 --t 13.86
uv run physchem-engine orbit --radius 1.495978707e11
uv run physchem-engine gibbs --h 50000 --s 100 --t 300
uv run physchem-engine equilibrium --dg -20000 --t 298.15
uv run physchem-engine eyring --dh 75000 --ds -30 --t 298.15
uv run physchem-engine eos --tc 507.6 --pc 3025000 --omega 0.2975 --t 400 --p 1000000
uv run physchem-engine propagate --r0 7000000 -12124000 0 --v0 2667.9 4621.0 0 --tof 3600 --mu 3.986004418e14
```

## Check

```sh
uv run ruff format --check .
uv run ruff check .
uv run mypy src tests
uv run pytest --cov=physchem_engine --cov-report=term-missing
```

All four must pass. `pytest` enforces a floor of 85% branch coverage and
excludes the slow convergence suite by default:

```sh
uv run pytest -m slow
```

## Library use

```python
import numpy as np

from physchem_engine import arrhenius, balance_equation, kepler_period, molar_mass

molar_mass("C6H12O6")  # 180.156
arrhenius(1e13, 75_000.0, 298.15)  # rate constant
balance_equation("Fe + O2 -> Fe2O3")  # ['4', '3', '2']
kepler_period(1.495978707e11)  # Earth year in seconds
```

## Design notes

- **Fail closed.** Invalid input raises `ValueError` with the offending value;
  non-finite integration output raises `FloatingPointError`. No routine returns
  a default on missing proof.
- **Typed.** `mypy --strict` over `src` and `tests`; no `Any` leaks.
- **Pure core, thin CLI.** `cli.py` only parses and serialises; all numerics
  live in importable modules that tests exercise without the CLI.

## Layout

```
src/physchem_engine/
  physics/   integrators.py, kepler.py
  chemistry/ kinetics.py, thermo.py, stoichiometry.py
  cli.py
tests/       one file per module, analytic ground truth in each
```
