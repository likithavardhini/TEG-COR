"""Sensor model: turns ground truth into noisy detector-visible telemetry (before any attack)."""
import numpy as np
import pandas as pd

# Measurements a field sensor reports. va_degree and loading_percent stay truth-only.
OBSERVED_MEASUREMENTS = ("vm_pu", "p_mw", "q_mvar", "i_ka", "line_closed")  # line_closed is noise-free
OBSERVED_COLUMNS = ["time", "asset_id", "bus_id", "branch_id", "measurement", "value"]


def add_sensor_noise(truth: pd.DataFrame, noise_cfg: dict, rng: np.random.Generator) -> pd.DataFrame:
    obs = truth[truth.measurement.isin(OBSERVED_MEASUREMENTS)].copy().reset_index(drop=True)
    z = rng.standard_normal(len(obs))
    v = obs.value.to_numpy(dtype=float)
    m = obs.measurement.to_numpy()
    out = v.copy()
    additive = m == "vm_pu"
    out[additive] = v[additive] + noise_cfg["vm_pu_std"] * z[additive]
    for name, key in (("p_mw", "p_mw_rel_std"), ("q_mvar", "q_mvar_rel_std"), ("i_ka", "i_ka_rel_std")):
        sel = m == name
        out[sel] = v[sel] * (1.0 + noise_cfg[key] * z[sel])
    obs["value"] = out
    return obs[OBSERVED_COLUMNS]
