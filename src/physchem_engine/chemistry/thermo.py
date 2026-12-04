"""Thermodynamic relations: Gibbs free energy and equilibrium constants."""

import math

R_GAS = 8.31446261815324


def gibbs_free_energy(
    enthalpy: float,
    entropy: float,
    temperature: float,
) -> float:
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature!r}")
    return float(enthalpy - temperature * entropy)


def equilibrium_constant(
    delta_g: float, temperature: float, *, gas_constant: float = R_GAS
) -> float:
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature!r}")
    if gas_constant <= 0.0:
        raise ValueError(f"gas_constant must be positive, got {gas_constant!r}")

    exponent = -delta_g / (gas_constant * temperature)
    if exponent > 700.0:
        return math.inf
    return float(math.exp(exponent))


def van_t_hoff(
    k1: float,
    t1: float,
    t2: float,
    delta_h: float,
    *,
    gas_constant: float = R_GAS,
) -> float:
    if k1 <= 0.0:
        raise ValueError(f"k1 must be positive, got {k1!r}")
    if t1 <= 0.0 or t2 <= 0.0:
        raise ValueError(f"temperatures must be positive, got t1={t1!r} t2={t2!r}")
    if gas_constant <= 0.0:
        raise ValueError(f"gas_constant must be positive, got {gas_constant!r}")

    exponent = (delta_h / gas_constant) * (1.0 / t1 - 1.0 / t2)
    if exponent > 700.0:
        return math.inf
    if exponent < -700.0:
        return 0.0
    return float(k1 * math.exp(exponent))


def activation_energy_from_rates(
    rate1: float,
    t1: float,
    rate2: float,
    t2: float,
    *,
    gas_constant: float = R_GAS,
) -> float:
    if rate1 <= 0.0 or rate2 <= 0.0:
        raise ValueError(f"rates must be positive, got {rate1!r} and {rate2!r}")
    if t1 <= 0.0 or t2 <= 0.0:
        raise ValueError(f"temperatures must be positive, got t1={t1!r} t2={t2!r}")
    if t1 == t2:
        raise ValueError("temperatures must differ to extract activation energy")
    if gas_constant <= 0.0:
        raise ValueError(f"gas_constant must be positive, got {gas_constant!r}")

    return float(gas_constant * math.log(rate2 / rate1) / (1.0 / t1 - 1.0 / t2))
