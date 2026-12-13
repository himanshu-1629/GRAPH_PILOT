"""Custom Qiskit Aer NoiseModel definitions and illustrative profiles.

IMPORTANT:
    All built-in profiles are illustrative experimental settings for local simulation only.
    They are NOT measured calibrations from any physical quantum processor (QPU).

Transpilation basis assumption:
    - Basis gates: ``["rz", "sx", "x", "cx"]``
    - ``rz`` is treated as a virtual frame update (ideal / zero error).
    - ``sx`` and ``x`` receive 1-qubit depolarizing noise (``p_1q``).
    - ``cx`` receives 2-qubit depolarizing noise (``p_2q``).
    - ``measure`` receives symmetric readout bit-flip error:
      ``P(meas=1 | prep=0) = P(meas=0 | prep=1) = p_readout``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error


NOISE_BASIS_GATES: tuple[str, ...] = ("rz", "sx", "x", "cx")
NOISY_1Q_GATES: tuple[str, ...] = ("sx", "x")
NOISY_2Q_GATES: tuple[str, ...] = ("cx",)
VIRTUAL_IDEAL_GATES: tuple[str, ...] = ("rz",)


@dataclass(frozen=True)
class NoiseProfile:
    """Validated illustrative noise profile probabilities."""

    name: str
    description: str
    p_1q_depolarizing: float
    p_2q_depolarizing: float
    p_readout_bit_flip: float
    is_illustrative: bool = True

    def validate(self) -> None:
        for field_name, val, upper in (
            ("p_1q_depolarizing", self.p_1q_depolarizing, 1.0),
            ("p_2q_depolarizing", self.p_2q_depolarizing, 1.0),
            ("p_readout_bit_flip", self.p_readout_bit_flip, 0.5),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise TypeError(f"{field_name} must be numeric, got {type(val).__name__}.")
            fv = float(val)
            if not math.isfinite(fv) or fv < 0.0 or fv > upper:
                raise ValueError(f"{field_name} must be in [0, {upper}], got {val!r}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "basis_gates": list(NOISE_BASIS_GATES),
            "noisy_1q_gates": list(NOISY_1Q_GATES),
            "noisy_2q_gates": list(NOISY_2Q_GATES),
            "virtual_ideal_gates": list(VIRTUAL_IDEAL_GATES),
            "readout_error_convention": "symmetric: P(1|0) = P(0|1) = p_readout_bit_flip",
        }


ILLUSTRATIVE_NOISE_PROFILES: dict[str, NoiseProfile] = {
    "low": NoiseProfile(
        name="low",
        description="Illustrative low-noise profile (NOT physical QPU calibration).",
        p_1q_depolarizing=0.001,
        p_2q_depolarizing=0.01,
        p_readout_bit_flip=0.02,
    ),
    "moderate": NoiseProfile(
        name="moderate",
        description="Illustrative moderate-noise profile (NOT physical QPU calibration).",
        p_1q_depolarizing=0.005,
        p_2q_depolarizing=0.02,
        p_readout_bit_flip=0.05,
    ),
    "high": NoiseProfile(
        name="high",
        description="Illustrative high-noise profile (NOT physical QPU calibration).",
        p_1q_depolarizing=0.01,
        p_2q_depolarizing=0.05,
        p_readout_bit_flip=0.10,
    ),
}


def get_noise_profile(name: str) -> NoiseProfile:
    key = name.strip().lower()
    if key not in ILLUSTRATIVE_NOISE_PROFILES:
        available = ", ".join(ILLUSTRATIVE_NOISE_PROFILES.keys())
        raise ValueError(f"Unknown noise profile {name!r}. Available: {available}.")
    return ILLUSTRATIVE_NOISE_PROFILES[key]


def build_aer_noise_model(
    profile: NoiseProfile,
    *,
    include_gate_noise: bool = True,
    include_readout_noise: bool = True,
) -> NoiseModel:
    """Build a Qiskit Aer :class:`NoiseModel` targeting ``NOISE_BASIS_GATES``."""
    profile.validate()
    nm = NoiseModel(basis_gates=list(NOISE_BASIS_GATES))

    if include_gate_noise:
        if profile.p_1q_depolarizing > 0.0:
            err_1q = depolarizing_error(float(profile.p_1q_depolarizing), 1)
            nm.add_all_qubit_quantum_error(err_1q, list(NOISY_1Q_GATES))
        if profile.p_2q_depolarizing > 0.0:
            err_2q = depolarizing_error(float(profile.p_2q_depolarizing), 2)
            nm.add_all_qubit_quantum_error(err_2q, list(NOISY_2Q_GATES))

    if include_readout_noise and profile.p_readout_bit_flip > 0.0:
        r = float(profile.p_readout_bit_flip)
        ro_err = ReadoutError([[1.0 - r, r], [r, 1.0 - r]])
        nm.add_all_qubit_readout_error(ro_err)

    return nm
