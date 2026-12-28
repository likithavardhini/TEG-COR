"""Runs the three independent layer detectors on detector-visible data only.

Inputs are the observed telemetry and the collector packet log. Ground truth,
attack metadata and the scenario configuration are deliberately not parameters.
"""
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.detection.control_validator import command_events, validate_control
from src.detection.cyber_detector import cyber_features, detect_cyber
from src.detection.physical_detector import (WLSEstimator, detect_physical, detect_voltage_steps,
                                             residual_series, sidak_threshold)
from src.graph.event_schema import Event
from src.telemetry.cyber_emulator import received_telemetry
from src.telemetry.event_normalizer import normalize
from src.topology.asset_mapping import DeviceMap, asset_config, use_network_from
from src.topology.ieee33 import load_network


@dataclass
class DetectionResult:
    events: list[Event]
    residuals: pd.DataFrame        # per-step physical statistics
    cyber_features: pd.DataFrame   # C_t per device and step


def load_detector_config(path: str = "config/detector_config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_threshold(det_cfg: dict) -> float:
    path = Path(det_cfg["physical"]["threshold_file"])
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `python main.py calibrate` first")
    return float(json.loads(path.read_text(encoding="utf-8"))["tau_r"])


@lru_cache(maxsize=2)
def _static(network: str = "ieee33"):
    """Network model and device map for a feeder; read-only, so loaded once per feeder per process."""
    net = load_network(network)
    return net, DeviceMap(net, asset_config(network))


def run_detectors(observed: pd.DataFrame, packets: pd.DataFrame, det_cfg: dict,
                  tau_r: float, run_tag: str = "run", network: str = "ieee33") -> DetectionResult:
    net, dmap = _static(network)
    use_network_from(net)                 # re-assert sizes in case the cached net differs from the last one used
    clk = det_cfg["clock_uncertainty_ms"] / 1000.0
    received = received_telemetry(observed, packets, dmap)
    times = np.sort(observed.time.unique())
    step = float(np.median(np.diff(times))) if len(times) > 1 else 1.0

    est = WLSEstimator(net, det_cfg["physical"]["sensor_sigma"])
    series = residual_series(est, received, tau_r=tau_r, max_bad=det_cfg["physical"].get("max_bad_data", 3))
    phys_raw = detect_physical(series, tau_r, det_cfg["physical"]["persistence_steps"])
    phys_raw += detect_voltage_steps(received, det_cfg["physical"]["sensor_sigma"]["vm_pu_std"],
                                     det_cfg["physical"]["step_alpha_per_sample"])

    devices = sorted(set(packets.src[packets.msg_type == "telemetry"]))
    feats = cyber_features(packets, devices, times, step, det_cfg["cyber"])
    cyber_raw = detect_cyber(feats, det_cfg["cyber"])

    ctrl_raw = command_events(packets, dmap) + validate_control(packets, received, dmap, det_cfg["control"])

    events = (normalize(phys_raw, "physical", "physical_detector", dmap, clk, run_tag)
              + normalize(cyber_raw, "cyber", "cyber_detector", dmap, clk, run_tag)
              + normalize(ctrl_raw, "control", "control_validator", dmap, clk, run_tag))
    events.sort(key=lambda e: (e.event_time, e.layer))
    return DetectionResult(events, series, feats)


def calibrate_physical(scenario_cfg: dict, det_cfg: dict) -> dict:
    """Pick tau_r on benign runs: max(Sidak bound, empirical (1 - alpha) quantile of per-step max |r_N|)."""
    from src.simulation.scenario import run_scenario   # simulator used only to create benign calibration data

    alpha = det_cfg["physical"]["alpha_per_step"]
    net = load_network()
    dmap = DeviceMap(net)
    maxima = []
    for seed in det_cfg["physical"]["calibration_seeds"]:
        res = run_scenario(scenario_cfg, attack_enabled=False, seed=seed)
        est = WLSEstimator(net, det_cfg["physical"]["sensor_sigma"])
        s = residual_series(est, received_telemetry(res.observed_telemetry, res.packets, dmap))
        maxima.append(s.max_abs_rn.to_numpy())
    maxima = np.concatenate(maxima)
    m = len(WLSEstimator(net, det_cfg["physical"]["sensor_sigma"]).meas_kind)
    sidak = sidak_threshold(alpha, m)
    empirical = float(np.quantile(maxima, 1 - alpha))
    tau = max(sidak, empirical)
    return {"tau_r": tau, "sidak_threshold": sidak, "empirical_quantile": empirical, "alpha_per_step": alpha,
            "n_steps": int(len(maxima)), "benign_exceedance_rate": float(np.mean(maxima > tau)),
            "benign_max_abs_rn": float(maxima.max()), "seeds": det_cfg["physical"]["calibration_seeds"]}
