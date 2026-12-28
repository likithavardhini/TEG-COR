"""Scenario runner: config -> separated ground_truth / observed_telemetry / packets / attack_truth streams.

A scenario is a list of `actions` (see config/scenario_actions.md). The pilot's legacy `attack:` section
is translated into one FDI action, so config/attack_config.yaml keeps working unchanged.
"""
import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.attacks.control_injection import validate_control_injection
from src.attacks.dos import degradation_impairment, dos_impairment
from src.attacks.fdi import FDIConfig, apply_fdi
from src.attacks.replay import apply_replay_values, replay_spec
from src.attacks.stealthy_fdi import apply_stealthy_fdi, stealthy_spec
from src.simulation.disturbance import build_timeline
from src.simulation.load_profiles import make_profile
from src.simulation.power_flow import run_trajectory
from src.telemetry.cyber_emulator import emulate, tag_devices
from src.telemetry.sensor_noise import add_sensor_noise
from src.topology.asset_mapping import DeviceMap, asset_config
from src.topology.ieee33 import load_network

ACTION_TYPES = {"FDI", "STEALTHY_FDI", "DOS", "REPLAY", "CONTROL_INJECTION", "BRANCH_FAULT", "LOAD_CHANGE",
                "SWITCHING", "COMM_DEGRADATION"}
ATTACK_TYPES = ("FDI", "STEALTHY_FDI", "DOS", "REPLAY", "CONTROL_INJECTION")


@dataclass
class ScenarioResult:
    ground_truth: pd.DataFrame        # simulator truth, evaluation only
    observed_telemetry: pd.DataFrame  # values as the collector would decode them (detector-visible)
    attack_truth: pd.DataFrame        # per-step FDI audit, evaluation only
    config: dict
    packets: pd.DataFrame | None = None   # collector-side OT packet log (detector-visible)
    timeline: object | None = None        # physical/OT schedule, evaluation only


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def scenario_actions(cfg: dict) -> list[dict]:
    actions = list(cfg.get("actions") or [])
    attack = cfg.get("attack") or {}
    if attack.get("enabled"):
        if attack["type"] != "FDI":
            raise ValueError("The legacy attack: section only supports FDI; use actions: for other types")
        actions.append({"type": "FDI", **{k: attack[k] for k in attack if k not in ("enabled", "type", "campaign_type")}})
    for a in actions:
        if a["type"] not in ACTION_TYPES:
            raise ValueError(f"Unknown action type {a['type']!r}")
        if a["type"] == "CONTROL_INJECTION":
            validate_control_injection(a)
    return actions


def run_scenario(cfg: dict, attack_enabled: bool | None = None, seed: int | None = None) -> ScenarioResult:
    cfg = copy.deepcopy(cfg)
    if attack_enabled is not None:
        cfg.setdefault("attack", {})["enabled"] = attack_enabled
        if not attack_enabled:
            cfg["actions"] = [a for a in cfg.get("actions") or [] if a["type"] not in ATTACK_TYPES]
    if seed is not None:
        cfg["experiment"]["seed"] = seed
    actions = scenario_actions(cfg)

    sim = cfg["simulation"]
    times = np.arange(0.0, sim["duration_seconds"], sim["step_seconds"])
    ops = cfg["operating_conditions"]
    profile = make_profile(ops["load_profile"], ops.get("load_scale_factor", 1.0))

    network = cfg.get("grid", {}).get("network", "ieee33")
    net = load_network(network)
    dmap = DeviceMap(net, asset_config(network))
    timeline = build_timeline(actions, cfg.get("control_commands"), net, dmap, profile)
    truth = run_trajectory(net, times, timeline.state_at)

    # Noise is drawn before any attack, so an attacked run and its unattacked twin with the same seed
    # differ only where the attack acts.
    rng = np.random.default_rng(cfg["experiment"]["seed"])
    observed = add_sensor_noise(truth, cfg["grid"]["sensor_noise"], rng)

    audit = pd.DataFrame({"time": times, "attack_active": False, "attack_type": "NONE"})
    for a in [a for a in actions if a["type"] == "FDI"]:
        fdi_cfg = FDIConfig.from_yaml_section(a)
        fdi_cfg.validate()
        frames, active = [], []
        for t, frame in observed.groupby("time", sort=True):
            obs_t, truth_t = apply_fdi(frame, fdi_cfg, float(t))
            frames.append(obs_t)
            active.append(truth_t["attack_active"])
        observed = pd.concat(frames).sort_index()
        audit.loc[np.array(active), ["attack_active", "attack_type"]] = [True, "FDI"]
    observed = observed.reset_index(drop=True)

    for a in [a for a in actions if a["type"] == "STEALTHY_FDI"]:
        spec = stealthy_spec(a)
        observed, info = apply_stealthy_fdi(observed, net, dmap, cfg["grid"]["sensor_noise"], spec)
        active = np.array([spec.factor(float(t)) > 0 for t in times]) & (info["steps_active"] > 0)
        audit.loc[active, ["attack_active", "attack_type"]] = [True, "STEALTHY_FDI"]
        audit.attrs.setdefault("stealthy_fdi", []).append(info)

    replays = [replay_spec(a) for a in actions if a["type"] == "REPLAY"]
    if replays:
        devices = tag_devices(observed, dmap)
        for rp in replays:
            observed = apply_replay_values(observed, devices, rp)

    impairments = ([dos_impairment(a) for a in actions if a["type"] == "DOS"]
                   + [degradation_impairment(a) for a in actions if a["type"] == "COMM_DEGRADATION"])
    # Separate RNG stream so the OT emulator never shifts the sensor-noise draws.
    comm_rng = np.random.default_rng([cfg["experiment"]["seed"], 1])
    packets = emulate(observed, dmap, cfg["communication"], comm_rng, commands=timeline.commands,
                      impairments=impairments, replays=replays)
    return ScenarioResult(truth, observed, audit, cfg, packets, timeline)
