"""Electrolyte ionic strength and Debye-Huckel/Davies models adapted from chempy (BSD-2)."""

from __future__ import annotations

import math
from collections.abc import Sequence

ELEMENTARY_CHARGE = 1.602176634e-19
AVOGADRO = 6.02214076e23
BOLTZMANN = 1.380649e-23
VACUUM_PERMITTIVITY = 8.8541878128e-12
FARADAY = ELEMENTARY_CHARGE * AVOGADRO
R_GAS = BOLTZMANN * AVOGADRO


def ionic_strength(
    molalities: Sequence[float],
    charges: Sequence[int | float],
    *,
    require_neutral: bool = False,
) -> float:
    if len(molalities) != len(charges):
        raise ValueError("molalities and charges must have the same length")
    if not molalities:
        raise ValueError("at least one ionic species is required")
    total = 0.0
    net_charge = 0.0
    for molality, charge in zip(molalities, charges, strict=True):
        if molality < 0.0 or not math.isfinite(molality):
            raise ValueError(f"molality must be finite and non-negative, got {molality!r}")
        if not math.isfinite(charge):
            raise ValueError(f"charge must be finite, got {charge!r}")
        total += molality * float(charge) ** 2
        net_charge += molality * float(charge)
    if require_neutral and abs(net_charge) > max(1e-12, 1e-12 * total):
        raise ValueError(f"solution is not electroneutral: net charge={net_charge!r}")
    return 0.5 * total


def debye_huckel_a(
    relative_permittivity: float,
    temperature: float,
    solvent_density: float,
    *,
    reference_molality: float = 1.0,
) -> float:
    if relative_permittivity <= 0.0 or not math.isfinite(relative_permittivity):
        raise ValueError(f"relative_permittivity must be positive, got {relative_permittivity!r}")
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be positive, got {temperature!r}")
    if solvent_density <= 0.0 or not math.isfinite(solvent_density):
        raise ValueError(f"solvent_density must be positive, got {solvent_density!r}")
    if reference_molality <= 0.0 or not math.isfinite(reference_molality):
        raise ValueError(f"reference_molality must be positive, got {reference_molality!r}")

    prefactor = (FARADAY**3) / (4.0 * math.pi * AVOGADRO)
    denominator = 2.0 * (VACUUM_PERMITTIVITY * relative_permittivity * R_GAS * temperature) ** 3
    return float(prefactor * math.sqrt(solvent_density * reference_molality / denominator))


def debye_huckel_b(
    relative_permittivity: float,
    temperature: float,
    solvent_density: float,
    *,
    reference_molality: float = 1.0,
) -> float:
    if relative_permittivity <= 0.0 or not math.isfinite(relative_permittivity):
        raise ValueError(f"relative_permittivity must be positive, got {relative_permittivity!r}")
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be positive, got {temperature!r}")
    if solvent_density <= 0.0 or not math.isfinite(solvent_density):
        raise ValueError(f"solvent_density must be positive, got {solvent_density!r}")
    if reference_molality <= 0.0 or not math.isfinite(reference_molality):
        raise ValueError(f"reference_molality must be positive, got {reference_molality!r}")

    return float(
        FARADAY
        * math.sqrt(
            (2.0 * solvent_density * reference_molality)
            / (relative_permittivity * VACUUM_PERMITTIVITY * R_GAS * temperature)
        )
    )


def limiting_log_gamma(
    ionic_str: float,
    charge: int | float,
    dh_a: float,
    *,
    reference_ionic_strength: float = 1.0,
) -> float:
    if ionic_str < 0.0 or not math.isfinite(ionic_str):
        raise ValueError(f"ionic_str must be finite and non-negative, got {ionic_str!r}")
    if dh_a <= 0.0 or not math.isfinite(dh_a):
        raise ValueError(f"dh_a must be positive, got {dh_a!r}")
    if reference_ionic_strength <= 0.0:
        raise ValueError(
            f"reference_ionic_strength must be positive, got {reference_ionic_strength!r}"
        )
    return float(-dh_a * (float(charge) ** 2) * math.sqrt(ionic_str / reference_ionic_strength))


def extended_log_gamma(
    ionic_str: float,
    charge: int | float,
    ion_size_m: float,
    dh_a: float,
    dh_b: float,
    *,
    linear_term: float = 0.0,
    reference_ionic_strength: float = 1.0,
) -> float:
    if ionic_str < 0.0 or not math.isfinite(ionic_str):
        raise ValueError(f"ionic_str must be finite and non-negative, got {ionic_str!r}")
    if ion_size_m < 0.0 or not math.isfinite(ion_size_m):
        raise ValueError(f"ion_size_m must be finite and non-negative, got {ion_size_m!r}")
    if dh_a <= 0.0 or dh_b <= 0.0:
        raise ValueError("Debye-Huckel parameters dh_a and dh_b must be positive")
    if reference_ionic_strength <= 0.0:
        raise ValueError("reference_ionic_strength must be positive")
    ratio = ionic_str / reference_ionic_strength
    sqrt_ratio = math.sqrt(ratio)
    return float(
        -dh_a * (float(charge) ** 2) * sqrt_ratio / (1.0 + dh_b * ion_size_m * sqrt_ratio)
        + linear_term * ratio
    )


def davies_log_gamma(
    ionic_str: float,
    charge: int | float,
    dh_a: float,
    *,
    c_param: float = -0.3,
    reference_ionic_strength: float = 1.0,
) -> float:
    if ionic_str < 0.0 or not math.isfinite(ionic_str):
        raise ValueError(f"ionic_str must be finite and non-negative, got {ionic_str!r}")
    if dh_a <= 0.0 or not math.isfinite(dh_a):
        raise ValueError(f"dh_a must be positive, got {dh_a!r}")
    if reference_ionic_strength <= 0.0:
        raise ValueError("reference_ionic_strength must be positive")
    ratio = ionic_str / reference_ionic_strength
    sqrt_ratio = math.sqrt(ratio)
    return float(-dh_a * (float(charge) ** 2) * (sqrt_ratio / (1.0 + sqrt_ratio) + c_param * ratio))
