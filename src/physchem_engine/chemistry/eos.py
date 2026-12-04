"""Peng-Robinson cubic equation of state adapted from CalebBell/thermo (MIT)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from physchem_engine.chemistry.thermo import R_GAS

PR_C1 = 0.4572355289213822
PR_C2 = 0.07779607390388846
PR_ZC = 0.30740130869870385
SQRT_2 = math.sqrt(2.0)


@dataclass(frozen=True, slots=True)
class PengRobinsonPhase:
    compressibility_z: float
    molar_volume: float
    fugacity_coefficient: float
    h_departure: float
    s_departure: float
    g_departure: float


@dataclass(frozen=True, slots=True)
class PengRobinsonResult:
    temperature: float
    pressure: float
    a_alpha: float
    b: float
    da_alpha_dt: float
    phase: str
    liquid: PengRobinsonPhase | None
    vapor: PengRobinsonPhase | None


def peng_robinson_parameters(
    tc: float,
    pc: float,
    omega: float,
    temperature: float,
    *,
    gas_constant: float = R_GAS,
) -> tuple[float, float, float]:
    if tc <= 0.0 or not math.isfinite(tc):
        raise ValueError(f"tc must be finite and positive, got {tc!r}")
    if pc <= 0.0 or not math.isfinite(pc):
        raise ValueError(f"pc must be finite and positive, got {pc!r}")
    if not math.isfinite(omega):
        raise ValueError(f"omega must be finite, got {omega!r}")
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be finite and positive, got {temperature!r}")
    if gas_constant <= 0.0 or not math.isfinite(gas_constant):
        raise ValueError(f"gas_constant must be finite and positive, got {gas_constant!r}")

    kappa = 0.37464 + 1.54226 * omega - 0.26992 * omega * omega
    sqrt_tr = math.sqrt(temperature / tc)
    sqrt_alpha = 1.0 + kappa * (1.0 - sqrt_tr)
    alpha = sqrt_alpha * sqrt_alpha

    a = PR_C1 * (gas_constant * gas_constant * tc * tc) / pc
    b = PR_C2 * (gas_constant * tc) / pc
    a_alpha = a * alpha
    da_alpha_dt = -a * kappa * sqrt_alpha / math.sqrt(temperature * tc)
    return a_alpha, b, da_alpha_dt


def peng_robinson_pressure(
    tc: float,
    pc: float,
    omega: float,
    temperature: float,
    molar_volume: float,
    *,
    gas_constant: float = R_GAS,
) -> float:
    a_alpha, b, _ = peng_robinson_parameters(tc, pc, omega, temperature, gas_constant=gas_constant)
    if molar_volume <= b or not math.isfinite(molar_volume):
        raise ValueError(f"molar_volume must exceed covolume b={b!r}, got {molar_volume!r}")
    denom = molar_volume * (molar_volume + b) + b * (molar_volume - b)
    return float((gas_constant * temperature) / (molar_volume - b) - a_alpha / denom)


def _phase_properties(
    z: float,
    a_dimless: float,
    b_dimless: float,
    a_alpha: float,
    da_alpha_dt: float,
    b: float,
    temperature: float,
    pressure: float,
    gas_constant: float,
) -> PengRobinsonPhase:
    molar_volume = z * gas_constant * temperature / pressure
    log_arg = (z + (1.0 + SQRT_2) * b_dimless) / (z + (1.0 - SQRT_2) * b_dimless)
    log_term = math.log(log_arg)
    ln_phi = (
        (z - 1.0) - math.log(z - b_dimless) - (a_dimless / (2.0 * SQRT_2 * b_dimless)) * log_term
    )
    fugacity_coeff = math.exp(ln_phi)
    h_dep = (
        gas_constant * temperature * (z - 1.0)
        + ((temperature * da_alpha_dt - a_alpha) / (2.0 * SQRT_2 * b)) * log_term
    )
    s_dep = gas_constant * math.log(z - b_dimless) + (da_alpha_dt / (2.0 * SQRT_2 * b)) * log_term
    g_dep = h_dep - temperature * s_dep
    return PengRobinsonPhase(
        compressibility_z=z,
        molar_volume=molar_volume,
        fugacity_coefficient=fugacity_coeff,
        h_departure=h_dep,
        s_departure=s_dep,
        g_departure=g_dep,
    )


def solve_peng_robinson(
    tc: float,
    pc: float,
    omega: float,
    temperature: float,
    pressure: float,
    *,
    gas_constant: float = R_GAS,
) -> PengRobinsonResult:
    if pressure <= 0.0 or not math.isfinite(pressure):
        raise ValueError(f"pressure must be finite and positive, got {pressure!r}")

    a_alpha, b, da_alpha_dt = peng_robinson_parameters(
        tc, pc, omega, temperature, gas_constant=gas_constant
    )
    rt = gas_constant * temperature
    a_dimless = a_alpha * pressure / (rt * rt)
    b_dimless = b * pressure / rt

    c2 = -(1.0 - b_dimless)
    c1 = a_dimless - 3.0 * b_dimless * b_dimless - 2.0 * b_dimless
    c0 = -(a_dimless * b_dimless - b_dimless * b_dimless - b_dimless**3)

    roots = np.roots(np.array([1.0, c2, c1, c0], dtype=np.float64))
    real_roots = sorted(
        float(r.real) for r in roots if abs(r.imag) < 1e-9 and float(r.real) > b_dimless
    )
    if not real_roots:
        raise FloatingPointError("Peng-Robinson cubic produced no physical root Z > B")

    if len(real_roots) >= 2:
        liquid = _phase_properties(
            real_roots[0],
            a_dimless,
            b_dimless,
            a_alpha,
            da_alpha_dt,
            b,
            temperature,
            pressure,
            gas_constant,
        )
        vapor = _phase_properties(
            real_roots[-1],
            a_dimless,
            b_dimless,
            a_alpha,
            da_alpha_dt,
            b,
            temperature,
            pressure,
            gas_constant,
        )
        return PengRobinsonResult(
            temperature, pressure, a_alpha, b, da_alpha_dt, "l/g", liquid, vapor
        )

    single = _phase_properties(
        real_roots[0],
        a_dimless,
        b_dimless,
        a_alpha,
        da_alpha_dt,
        b,
        temperature,
        pressure,
        gas_constant,
    )
    if temperature < tc and single.compressibility_z < PR_ZC:
        return PengRobinsonResult(temperature, pressure, a_alpha, b, da_alpha_dt, "l", single, None)
    return PengRobinsonResult(temperature, pressure, a_alpha, b, da_alpha_dt, "g", None, single)
