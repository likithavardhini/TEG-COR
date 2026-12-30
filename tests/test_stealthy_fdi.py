"""E10: the stealthy (residual-evading) FDI attack and the authenticated-meter defence.

Checks that the attack (a) passes the physical bad-data detector where the naive attack does not, (b) keeps the
WLS residual near its benign level, (c) stays physically plausible only in load mode, and that the authenticated
cross-check exposes or the attack is prevented when the target's own meter is trusted. Also the action wiring
and spec validation.
"""
import copy

import numpy as np
import pytest

from src.detection.physical_detector import WLSEstimator, sidak_threshold
from src.detection.pipeline import load_detector_config, run_detectors
from src.evaluation.stealthy_fdi import analyze_received, _secured_buses
from src.simulation.scenario import ACTION_TYPES, load_config, run_scenario
from src.telemetry.cyber_emulator import received_telemetry
from src.topology.asset_mapping import DeviceMap
from src.topology.ieee33 import load_network
from src.attacks.stealthy_fdi import stealthy_spec

TARGET = "BUS-18"
START, DUR, RAMP = 40.0, 50.0, 15.0
WIN = (70.0, 90.0)


@pytest.fixture(scope="module")
def env():
    net = load_network()
    det = load_detector_config()
    base = load_config("config/attack_config.yaml")
    base["attack"]["enabled"] = False
    base["simulation"]["duration_seconds"] = 120.0
    return {"net": net, "dmap": DeviceMap(net), "det": det,
            "tau": sidak_threshold(det["physical"]["alpha_per_step"], 97), "base": base}


def _run(env, action):
    cfg = copy.deepcopy(env["base"])
    cfg["actions"] = [action] if action else []
    res = run_scenario(cfg)
    out = run_detectors(res.observed_telemetry, res.packets, env["det"], env["tau"])
    phys = sum(1 for e in out.events if e.layer == "physical")
    s = out.residuals
    w = (s.time >= WIN[0]) & (s.time < WIN[1])
    jd = float(np.nanmedian(s.J[w] / s.dof[w]))
    info = (res.attack_truth.attrs.get("stealthy_fdi") or [{}])[0]
    return res, phys, jd, info


def _act(kind, secured=()):
    common = {"target_bus": TARGET, "start": START, "duration": DUR, "ramp_seconds": RAMP,
              "secured_devices": list(secured)}
    if kind == "naive":
        return {"type": "STEALTHY_FDI", "mode": "local", "delta": -0.03, "only_voltage": True, **common}
    if kind == "local":
        return {"type": "STEALTHY_FDI", "mode": "local", "delta": -0.03, **common}
    return {"type": "STEALTHY_FDI", "mode": "load", "load_multiplier": 3.0, **common}


def test_action_registered_and_filtered(env):
    assert "STEALTHY_FDI" in ACTION_TYPES
    cfg = copy.deepcopy(env["base"])
    cfg["actions"] = [_act("load")]
    disabled = run_scenario(cfg, attack_enabled=False)
    assert not (disabled.attack_truth.attack_active).any()           # the attack was stripped
    assert not disabled.attack_truth.attrs.get("stealthy_fdi")


def test_naive_is_caught(env):
    _, phys, jd, _ = _run(env, _act("naive"))
    assert phys >= 3                       # the single forged reading raises persistent residual events
    assert jd > 1.5                        # and inflates the global chi-square


def test_stealthy_load_evades_and_is_consistent(env):
    res, phys, jd, info = _run(env, _act("load"))
    assert phys == 0                       # no physical events: the forged data are self-consistent
    assert jd < 1.3                        # residual stays near its benign level (~1)
    assert info["steps_active"] > 0 and info["readings_altered"] > 1
    assert info["max_load_ratio"] < 10.0   # plausible: no load is inflated beyond a few times nominal


def test_local_attack_is_implausible(env):
    _, phys, _, info = _run(env, _act("local"))
    assert phys == 0                       # also evades the detector ...
    assert info["max_load_ratio"] > 10.0   # ... but only by posting absurd load readings


def test_cross_check_detects_or_prevents(env):
    """With no trusted meters the attack is silent; with the target's own meter trusted it cannot both move the
    target's voltage belief and stay hidden."""
    base_res, _, _, _ = _run(env, _act("load"))
    est = WLSEstimator(env["net"], env["det"]["physical"]["sensor_sigma"])
    received = received_telemetry(base_res.observed_telemetry, base_res.packets, env["dmap"])
    alarm0, peak0, _ = analyze_received(est, received, set(), TARGET, env["tau"], window=WIN)
    assert not alarm0 and peak0 == 0.0

    sec_res, phys, _, _ = _run(env, _act("load", secured=["IED-18", "IED-17"]))
    received = received_telemetry(sec_res.observed_telemetry, sec_res.packets, env["dmap"])
    est = WLSEstimator(env["net"], env["det"]["physical"]["sensor_sigma"])
    alarm, peak, vm_est = analyze_received(est, received, _secured_buses(["IED-18", "IED-17"], env["dmap"]),
                                           TARGET, env["tau"], window=WIN)
    gt = sec_res.ground_truth
    w = (gt.time >= WIN[0]) & (gt.time < WIN[1]) & (gt.bus_id == TARGET) & (gt.measurement == "vm_pu")
    displacement = abs(vm_est - float(gt.loc[w, "value"].median()))
    assert (alarm or phys > 0) or displacement < 0.01     # detected, or prevented (belief barely moved)


def test_aware_attacker_feasibility(env):
    """The aware attacker can move a target's voltage with no meters authenticated, but not when the target's
    own meter (or enough of its neighbourhood) is authenticated."""
    from src.evaluation.stealthy_fdi import _aware_setup, aware_attackable
    model, x, J, row_bus, dmap = _aware_setup()
    assert aware_attackable(J, row_bus, model.vm_index, "BUS-18", set())                 # nothing secured
    assert not aware_attackable(J, row_bus, model.vm_index, "BUS-18", {"BUS-18"})         # own meter secured
    assert not aware_attackable(J, row_bus, model.vm_index, "BUS-18",
                                {f"BUS-{n}" for n in range(2, 34)})                       # everything secured


def test_spec_validation():
    good = {"type": "STEALTHY_FDI", "target_bus": "BUS-18", "mode": "local", "delta": -0.03,
            "start": 10.0, "duration": 20.0}
    assert stealthy_spec(good).target_buses == ("BUS-18",)
    with pytest.raises(ValueError):
        stealthy_spec({**good, "target_bus": "BUS-1"})              # slack bus cannot be targeted
    with pytest.raises(ValueError):
        stealthy_spec({**good, "delta": 0.0})                      # zero change is not an attack
    with pytest.raises(ValueError):
        stealthy_spec({**good, "mode": "bogus"})
