"""False Data Injection module (spec Section 9.3, plus the BUS-1 slack guardrail from Section 3)."""
from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from src.topology.asset_mapping import SLACK_BUS, bus_to_pp

INTENSITY_FACTORS: Dict[str, float] = {
    "low": 0.01,
    "medium": 0.03,
    "high": 0.06,
}


@dataclass(frozen=True)
class FDIConfig:
    target_bus: str = "BUS-18"
    start_time: float = 60.0
    duration_seconds: float = 30.0
    intensity: Literal["low", "medium", "high"] = "medium"
    measurement: str = "vm_pu"
    mode: Literal["relative", "additive", "ramp"] = "relative"
    direction: Literal[1, -1] = 1
    custom_magnitude: Optional[float] = None
    allow_slack_target: bool = False

    def validate(self) -> None:
        if self.duration_seconds <= 0:
            raise ValueError("duration_seconds must be positive.")
        if self.start_time < 0:
            raise ValueError("start_time must be non-negative.")
        if self.intensity.lower() not in INTENSITY_FACTORS and self.custom_magnitude is None:
            raise ValueError(f"Unsupported intensity: {self.intensity}")
        if self.direction not in (1, -1):
            raise ValueError("direction must be +1 or -1.")
        if self.mode not in ("relative", "additive", "ramp"):
            raise ValueError(f"Unsupported FDI mode: {self.mode}")
        bus_to_pp(self.target_bus)  # raises on an unknown bus id
        if self.target_bus == SLACK_BUS and not self.allow_slack_target:
            raise ValueError("FDI on BUS-1 (slack) requires allow_slack_target=True.")

    @classmethod
    def from_yaml_section(cls, attack: dict) -> "FDIConfig":
        return cls(
            target_bus=attack["target_bus"],
            start_time=float(attack.get("start_time_seconds", attack.get("start_time"))),
            duration_seconds=float(attack.get("duration_seconds", attack.get("duration"))),
            intensity=attack.get("intensity", "medium"),
            measurement=attack.get("measurement", "vm_pu"),
            mode=attack.get("mode", "relative"),
            direction=int(attack.get("direction", 1)),
            custom_magnitude=attack.get("custom_magnitude"),
        )


def apply_fdi(
    telemetry_df: pd.DataFrame,
    config: FDIConfig,
    elapsed_seconds: float,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Apply False Data Injection (FDI) to a copy of observed telemetry while
    preserving ground-truth dataframes untouched.

    Returns:
        observed_df: Manipulated telemetry DataFrame (detector-visible).
        attack_truth: Ground-truth audit metadata (evaluation-only).
    """
    config.validate()
    required_cols = {"bus_id", "measurement", "value"}
    missing = required_cols - set(telemetry_df.columns)
    if missing:
        raise ValueError(f"telemetry_df missing required columns: {missing}")

    observed_df = telemetry_df.copy(deep=True)
    end_time = config.start_time + config.duration_seconds
    in_window = config.start_time <= elapsed_seconds < end_time

    attack_truth: Dict[str, object] = {
        "time": float(elapsed_seconds),
        "attack_active": False,
        "attack_type": "FDI",
        "target_bus": config.target_bus,
        "measurement": config.measurement,
        "applied_delta": 0.0,
    }

    if not in_window:
        return observed_df, attack_truth

    base_mag = (
        float(config.custom_magnitude)
        if config.custom_magnitude is not None
        else INTENSITY_FACTORS[config.intensity.lower()]
    )

    if config.mode == "ramp":
        progress = (elapsed_seconds - config.start_time) / config.duration_seconds
        effective_mag = base_mag * np.clip(progress, 0.0, 1.0)
    else:
        effective_mag = base_mag

    signed_mag = config.direction * effective_mag
    mask = (observed_df["bus_id"] == config.target_bus) & (
        observed_df["measurement"] == config.measurement
    )

    if mask.any():
        original_vals = observed_df.loc[mask, "value"].to_numpy(dtype=float)
        if config.mode in ("relative", "ramp"):
            deltas = original_vals * signed_mag
        else:  # additive
            deltas = np.full_like(original_vals, signed_mag)

        observed_df.loc[mask, "value"] = original_vals + deltas
        attack_truth["attack_active"] = True
        attack_truth["applied_delta"] = float(np.mean(deltas))

    return observed_df, attack_truth
