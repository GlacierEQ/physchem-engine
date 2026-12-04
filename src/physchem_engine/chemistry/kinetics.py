"""Chemical kinetics with closed-form solutions used as ground truth."""

import math

R_GAS = 8.31446261815324
BOLTZMANN_OVER_PLANCK = 1.380649e-23 / 6.62607015e-34


def arrhenius(
    pre_exponential: float,
    activation_energy: float,
    temperature: float,
    *,
    gas_constant: float = R_GAS,
) -> float:
    if pre_exponential <= 0.0:
        raise ValueError(f"pre_exponential must be positive, got {pre_exponential!r}")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature!r}")
    if gas_constant <= 0.0:
        raise ValueError(f"gas_constant must be positive, got {gas_constant!r}")

    exponent = -activation_energy / (gas_constant * temperature)
    if exponent < -700.0:
        return 0.0
    return float(pre_exponential * math.exp(exponent))


def temperature_for_rate(
    target_rate: float,
    pre_exponential: float,
    activation_energy: float,
    *,
    gas_constant: float = R_GAS,
) -> float:
    if target_rate <= 0.0:
        raise ValueError(f"target_rate must be positive, got {target_rate!r}")
    if pre_exponential <= 0.0:
        raise ValueError(f"pre_exponential must be positive, got {pre_exponential!r}")
    if target_rate >= pre_exponential:
        raise ValueError(
            f"target_rate must be below pre_exponential, got {target_rate!r} vs {pre_exponential!r}"
        )
    if gas_constant <= 0.0:
        raise ValueError(f"gas_constant must be positive, got {gas_constant!r}")

    return float(-activation_energy / (gas_constant * math.log(target_rate / pre_exponential)))


def first_order_decay(initial_concentration: float, rate: float, time: float) -> float:
    if initial_concentration < 0.0:
        raise ValueError(
            f"initial_concentration must be non-negative, got {initial_concentration!r}"
        )
    if rate < 0.0:
        raise ValueError(f"rate must be non-negative, got {rate!r}")
    if time < 0.0:
        raise ValueError(f"time must be non-negative, got {time!r}")
    return float(initial_concentration * math.exp(-rate * time))


def half_life_first_order(rate: float) -> float:
    if rate <= 0.0:
        raise ValueError(f"rate must be positive, got {rate!r}")
    return float(math.log(2.0) / rate)


def second_order_decay(initial_concentration: float, rate: float, time: float) -> float:
    if initial_concentration < 0.0:
        raise ValueError(
            f"initial_concentration must be non-negative, got {initial_concentration!r}"
        )
    if rate < 0.0:
        raise ValueError(f"rate must be non-negative, got {rate!r}")
    if time < 0.0:
        raise ValueError(f"time must be non-negative, got {time!r}")
    if initial_concentration == 0.0:
        return 0.0
    return float(initial_concentration / (1.0 + rate * initial_concentration * time))


def half_life_second_order(initial_concentration: float, rate: float) -> float:
    if initial_concentration <= 0.0:
        raise ValueError(f"initial_concentration must be positive, got {initial_concentration!r}")
    if rate <= 0.0:
        raise ValueError(f"rate must be positive, got {rate!r}")
    return float(1.0 / (rate * initial_concentration))


def michaelis_menten(
    vmax: float,
    substrate_concentration: float,
    michaelis_constant: float,
) -> float:
    if vmax < 0.0:
        raise ValueError(f"vmax must be non-negative, got {vmax!r}")
    if substrate_concentration < 0.0:
        raise ValueError(
            f"substrate_concentration must be non-negative, got {substrate_concentration!r}"
        )
    if michaelis_constant <= 0.0:
        raise ValueError(f"michaelis_constant must be positive, got {michaelis_constant!r}")
    return float(vmax * substrate_concentration / (michaelis_constant + substrate_concentration))


def eyring_rate(
    delta_h_activation: float,
    delta_s_activation: float,
    temperature: float,
    *,
    transmission_coefficient: float = 1.0,
    gas_constant: float = R_GAS,
) -> float:
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be finite and positive, got {temperature!r}")
    if transmission_coefficient <= 0.0 or not math.isfinite(transmission_coefficient):
        msg = (
            "transmission_coefficient must be finite and positive, "
            f"got {transmission_coefficient!r}"
        )
        raise ValueError(msg)
    if gas_constant <= 0.0 or not math.isfinite(gas_constant):
        raise ValueError(f"gas_constant must be finite and positive, got {gas_constant!r}")
    if not (math.isfinite(delta_h_activation) and math.isfinite(delta_s_activation)):
        raise ValueError("activation enthalpy and entropy must be finite")

    exponent = delta_s_activation / gas_constant - delta_h_activation / (gas_constant * temperature)
    if exponent < -700.0:
        return 0.0
    if exponent > 700.0:
        return math.inf
    return float(
        transmission_coefficient * BOLTZMANN_OVER_PLANCK * temperature * math.exp(exponent)
    )
