"""M4 exit criteria: every scenario class produces its Section 5 observables, and the batch
runner generates labeled scenarios across all five dataset families."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

from src.detection.physical_detector import sidak_threshold
from src.detection.pipeline import load_detector_config, run_detectors
from src.graph.graph_builder import build_graph, load_correlation_config
from src.graph.graph_features import graph_features
from src.simulation.disturbance import build_timeline, downstream_buses
from src.simulation.load_profiles import make_profile
from src.simulation.scenario import load_config, run_scenario
from src.topology.asset_mapping import DeviceMap
from src.topology.ieee33 import load_network
from src.training.dataset_builder import SUBTYPES, ScenarioSampler, assign_splits, family_counts, generate

RESIDUAL = {"voltage_residual_high", "power_residual_high"}


@pytest.fixture(scope="module")
def env():
    net = load_network()
    det = load_detector_config()
    base = load_config("config/attack_config.yaml")
    base["attack"]["enabled"] = False
    base["simulation"]["duration_seconds"] = 120.0
    return {"net": net, "dmap": DeviceMap(net), "det": det, "corr": load_correlation_config(), "base": base,
            "tau": sidak_threshold(det["physical"]["alpha_per_step"], 97)}


def run(env, actions, **cfg_updates):
    cfg = copy.deepcopy(env["base"])
    cfg["actions"] = actions
    cfg.update(cfg_updates)
    res = run_scenario(cfg)
    out = run_detectors(res.observed_telemetry, res.packets, env["det"], env["tau"])
    g = build_graph(out.events, env["net"], env["dmap"], env["corr"])
    return res, out, g


def kinds(events, layer=None):
    return {e.event_type for e in events if layer is None or e.layer == layer}


def peak_graph(g, t_range):
    return max((graph_features(g, float(t)) for t in t_range), key=lambda f: (f["graph_lcc_size"], f["graph_S_G"]))


def v_truth(res, bus, t):
    gt = res.ground_truth
    return float(gt[(gt.bus_id == bus) & (gt.measurement == "vm_pu") & (gt.time == t)].value.iloc[0])


# ---------- timeline mechanics ----------

def test_downstream_buses(env):
    assert downstream_buses(env["net"], env["dmap"], "BRANCH-10") == [f"BUS-{n}" for n in range(11, 19)]
    assert downstream_buses(env["net"], env["dmap"], "BRANCH-17") == ["BUS-18"]
    assert downstream_buses(env["net"], env["dmap"], "BRANCH-36") == []          # open tie


def test_fault_expands_into_protection_sequence(env):
    tl = build_timeline([{"type": "BRANCH_FAULT", "branch": "BRANCH-25", "time": 49.5, "protection_delay_s": 1.0,
                          "restore": {"tie": "BRANCH-37", "delay_s": 10}}], None, env["net"], env["dmap"], make_profile("normal"))
    assert [(c["kind"], c["action"], round(c["time"], 2)) for c in tl.commands] == [
        ("protection", "pickup", 49.52), ("protection", "trip", 50.5), ("scada", "close", 60.5)]
    s49, s50, s51, s61 = (tl.state_at(t) for t in (49.0, 50.0, 51.0, 61.0))
    assert not s49.shunts and s50.shunts and not s51.shunts                       # fault until the breaker opens
    assert s50.line_closed[24] and not s51.line_closed[24]                         # BRANCH-25 opens
    assert not s51.line_closed[36] and s61.line_closed[36]                         # tie BRANCH-37 restores


# ---------- physical fault ----------

def test_branch_fault_with_restoration(env):
    res, out, g = run(env, [{"type": "BRANCH_FAULT", "branch": "BRANCH-25", "time": 49.5, "protection_delay_s": 1.0,
                             "restore": {"tie": "BRANCH-37", "delay_s": 10}}])
    dead = downstream_buses(env["net"], env["dmap"], "BRANCH-25")
    assert v_truth(res, "BUS-30", 50.0) < v_truth(res, "BUS-30", 49.0) - 0.05       # sag while faulted
    assert all(v_truth(res, b, 55.0) == 0.0 for b in dead)                          # outage after trip
    assert all(v_truth(res, b, 65.0) > 0.85 for b in dead)                          # restored through the tie
    ev = out.events
    assert kinds(ev, "control") == {"protection_pickup", "protection_trip", "command_issued"}
    assert kinds(ev, "cyber") == set()
    assert not kinds(ev) & RESIDUAL                                                  # estimator follows the new topology
    assert sorted(e.bus_id for e in ev if e.event_type == "bus_deenergized") == sorted(dead)
    assert sorted(e.bus_id for e in ev if e.event_type == "bus_reenergized") == sorted(dead)
    f = peak_graph(g, range(48, 70))
    assert f["graph_edges_precedes"] > 0 and f["graph_edges_conflicts_with"] == 0


# ---------- cyberattacks ----------

def test_control_injection(env):
    res, out, g = run(env, [{"type": "CONTROL_INJECTION", "target_branch": "BRANCH-27", "action": "open", "time": 60.3}])
    ev = out.events
    unauth = [e for e in ev if e.layer == "control" and e.event_type == "unauth_command"]
    assert [(e.branch_id, e.event_time) for e in unauth] == [("BRANCH-27", 60.3)]
    dead = downstream_buses(env["net"], env["dmap"], "BRANCH-27")
    assert {(e.bus_id, e.event_time) for e in ev if e.event_type == "bus_deenergized"} == {(b, 61.0) for b in dead}
    assert not kinds(ev) & RESIDUAL
    edges = {(g.G.nodes[u]["event_type"], k, g.G.nodes[v]["event_type"]) for u, v, k in g.G.edges(keys=True)
             if g.G.nodes[u]["kind"] == "event" and g.G.nodes[v]["kind"] == "event"}
    assert ("unauth_command", "PRECEDES", "bus_deenergized") in edges


def test_dos_is_cyber_only(env):
    targets = ["IED-17", "IED-18"]
    res, out, _ = run(env, [{"type": "DOS", "targets": targets, "start": 50, "duration": 30, "loss_rate": 0.9}])
    cyber = [e for e in out.events if e.layer == "cyber"]
    assert {e.asset_id for e in cyber} == set(targets)
    assert "packet_drop_spike" in kinds(cyber)
    assert all(50 <= e.event_time <= 85 for e in cyber)
    assert kinds(out.events, "physical") == set() and kinds(out.events, "control") == set()
    got = res.packets[(res.packets.msg_type == "telemetry") & res.packets.src.isin(targets)
                      & res.packets.sample_time.between(50, 79)]
    assert len(got) < 0.3 * 2 * 30                                                   # most frames lost


def test_replay_resends_recorded_frames(env):
    act = {"type": "REPLAY", "targets": ["IED-30"], "start": 60, "duration": 30, "record_offset_s": 40}
    res, out, _ = run(env, [act])
    cyber = [e for e in out.events if e.layer == "cyber"]
    assert {e.asset_id for e in cyber} == {"IED-30"}
    assert {"replay_suspected", "sequence_timestamp_anomaly"} <= kinds(cyber)
    assert kinds(out.events, "physical") == set()                                    # static load: physically invisible
    o = res.observed_telemetry
    v = o[(o.bus_id == "BUS-30") & (o.measurement == "vm_pu")].set_index("time").value
    np.testing.assert_array_equal(v.loc[60:89].to_numpy(), v.loc[20:49].to_numpy())
    p = res.packets[(res.packets.src == "IED-30") & (res.packets.msg_type == "telemetry")].set_index("sample_time")
    replayed, original = p.loc[60:89], p.loc[20:49]
    common = replayed.index[np.isin(replayed.index - 40, original.index)]
    assert len(common) > 20
    assert (replayed.loc[common].payload_hash.to_numpy() == original.loc[common - 40].payload_hash.to_numpy()).all()
    base, _, _ = run(env, [])
    pd.testing.assert_frame_equal(res.ground_truth, base.ground_truth)               # the grid itself is untouched


def test_multi_bus_fdi_flags_every_target(env):
    acts = [{"type": "FDI", "target_bus": "BUS-14", "start_time": 60, "duration": 30, "intensity": "medium"},
            {"type": "FDI", "target_bus": "BUS-31", "start_time": 60, "duration": 30, "intensity": "medium", "direction": -1}]
    _, out, _ = run(env, acts)
    resid = [e for e in out.events if e.event_type in RESIDUAL]
    assert {e.bus_id for e in resid} == {"BUS-14", "BUS-31"}
    for bus in ("BUS-14", "BUS-31"):
        assert sum(e.bus_id == bus for e in resid) >= 25


# ---------- benign disturbances ----------

@pytest.mark.parametrize("name,actions", [
    ("load_step", [{"type": "LOAD_CHANGE", "start": 50, "magnitude": 0.15}]),
    ("load_ramp", [{"type": "LOAD_CHANGE", "start": 40, "magnitude": -0.15, "ramp_seconds": 30}]),
    ("reconfiguration", [{"type": "SWITCHING", "commands": [{"time": 50.2, "target": "BRANCH-37", "action": "close"},
                                                            {"time": 52.2, "target": "BRANCH-28", "action": "open"}]}]),
])
def test_benign_physical_changes_raise_no_alarms(env, name, actions):
    _, out, g = run(env, actions)
    ev = out.events
    assert not kinds(ev) & RESIDUAL
    assert kinds(ev, "cyber") == set()
    assert kinds(ev, "control") <= {"command_issued"}
    assert peak_graph(g, range(40, 120, 2))["graph_edges_conflicts_with"] == 0


def test_benign_network_degradation_is_cyber_only(env):
    _, out, _ = run(env, [{"type": "COMM_DEGRADATION", "start": 40, "duration": 40, "loss_rate": 0.03,
                           "extra_latency_ms": 120}])
    assert kinds(out.events, "cyber") and kinds(out.events, "cyber") <= {"latency_spike", "packet_drop_spike"}
    assert kinds(out.events, "physical") == set() and kinds(out.events, "control") == set()


# ---------- coordinated ----------

def test_control_injection_masked_by_replay_spans_three_layers(env):
    dead = downstream_buses(env["net"], env["dmap"], "BRANCH-27")
    targets = sorted({env["dmap"].bus_ied[b] for b in dead} | {env["dmap"].branch_device["BRANCH-27"]})
    _, out, g = run(env, [{"type": "CONTROL_INJECTION", "target_branch": "BRANCH-27", "action": "open", "time": 60.3},
                          {"type": "REPLAY", "targets": targets, "start": 60, "duration": 40, "record_offset_s": 45}])
    assert {"unauth_command", "command_without_response"} <= kinds(out.events, "control")   # breaker looks closed
    assert "replay_suspected" in kinds(out.events, "cyber")
    assert kinds(out.events, "physical")
    assert peak_graph(g, range(60, 110, 2))["graph_lcc_layers"] == 3


def test_fault_hidden_by_dos_conflicts(env):
    _, out, g = run(env, [{"type": "BRANCH_FAULT", "branch": "BRANCH-25", "time": 49.5, "protection_delay_s": 1.0},
                          {"type": "DOS", "targets": ["IED-26", "IED-25", "IED-24"], "start": 45, "duration": 20,
                           "loss_rate": 1.0}])
    assert "protection_trip" not in kinds(out.events, "control")          # the relay's report never arrived
    assert "state_change_without_command" in kinds(out.events, "control")
    assert "packet_drop_spike" in kinds(out.events, "cyber")
    f = peak_graph(g, range(45, 80))
    assert f["graph_edges_conflicts_with"] > 0 and f["graph_lcc_layers"] == 3


# ---------- batch generation ----------

def test_family_counts_and_sampler_determinism():
    ds = load_config("config/dataset_config.yaml")
    counts = family_counts(ds, 0.01)
    assert set(counts) == set(SUBTYPES) and all(counts[f] % len(SUBTYPES[f]) == 0 for f in counts)
    sampler = ScenarioSampler(ds)
    for fam, subs in SUBTYPES.items():
        for st in subs:
            a1 = sampler.sample(fam, st, np.random.default_rng([5, 7]))
            a2 = sampler.sample(fam, st, np.random.default_rng([5, 7]))
            assert json.dumps(a1, sort_keys=True) == json.dumps(a2, sort_keys=True)


def test_splits_are_grouped_and_stratified():
    labels = pd.DataFrame({"family": ["f"] * 20 + ["g"] * 20, "subtype": ["a"] * 20 + ["b"] * 20})
    s = assign_splits(labels, {"train": 0.7, "validation": 0.15, "test": 0.15}, seed=1)
    assert s.notna().all()
    for fam in ("f", "g"):
        counts = s[labels.family == fam].value_counts()
        assert counts["train"] == 14 and counts["validation"] == 3 and counts["test"] == 3


def test_generate_writes_labeled_runs_for_all_families(tmp_path):
    ds = load_config("config/dataset_config.yaml")
    ds["duration_seconds"] = 100.0
    ds["timing"] = {"onset_seconds": [20, 30], "attack_duration_seconds": [15, 30]}
    labels = generate(ds, "t", 0.0, out_root=str(tmp_path / "sim"), processed_root=str(tmp_path / "proc"), log=lambda *_: None)
    assert set(labels.family) == set(SUBTYPES)
    assert set(labels.subtype) == {s for v in SUBTYPES.values() for s in v}
    assert set(labels.incident_class) == {"BENIGN", "PHYSICAL_FAULT", "CYBER_ATTACK", "MIXED_CYBER_PHYSICAL"}
    assert labels.campaign_id.is_unique and labels.split.notna().all()
    for c in ("incident_class", "attack_type", "affected_bus_ids", "affected_branch_ids", "campaign_id"):
        assert c in labels
    run_dir = tmp_path / "sim" / "t" / labels.run_id.iloc[-1]
    obs = pd.read_parquet(run_dir / "observed" / "observed_telemetry.parquet")
    assert set(obs.columns) == {"time", "asset_id", "bus_id", "branch_id", "measurement", "value"}
    assert json.loads((run_dir / "ground_truth" / "labels.json").read_text())["run_id"] == labels.run_id.iloc[-1]
    assert (tmp_path / "proc" / "t" / "labels.parquet").exists()


def test_authorized_switching_never_collapses_the_voltage():
    """Restoration and reconfiguration are only sampled when the grid can support them at peak load."""
    from src.simulation.power_flow import run_trajectory
    from src.training.dataset_builder import plan_runs
    net, worst = load_network(), []
    dmap = DeviceMap(net)
    plan = [(c, l) for c, l in plan_runs(load_config("config/dataset_config.yaml"), "t", 0.15)
            if l["subtype"] in ("RECONFIGURATION", "BRANCH_FAULT")]
    for cfg, lab in plan:
        oc = cfg["operating_conditions"]
        tl = build_timeline(cfg["actions"], None, net, dmap, make_profile(oc["load_profile"], oc["load_scale_factor"]))
        gt = run_trajectory(net, np.array([170.0]), tl.state_at)        # long after any switching
        v = gt[gt.measurement == "vm_pu"].value
        worst.append(v[v > 0].min())
        if lab["subtype"] == "RECONFIGURATION":
            assert (v > 0).all()
    assert len(worst) > 20 and min(worst) >= 0.85


def test_parallel_generation_matches_serial(tmp_path):
    ds = load_config("config/dataset_config.yaml")
    ds["duration_seconds"] = 100.0
    ds["timing"] = {"onset_seconds": [20, 30], "attack_duration_seconds": [15, 30]}
    ds["families"] = {"physical_fault": 2, "coordinated": 4}
    tabs = [generate(ds, "t", 1.0, str(tmp_path / f"s{w}"), str(tmp_path / f"p{w}"), lambda *_: None, workers=w) for w in (1, 2)]
    pd.testing.assert_frame_equal(*tabs)
    for rid in tabs[0].run_id:
        a, b = (pd.read_parquet(tmp_path / f"s{w}" / "t" / rid / "observed" / "packets.parquet") for w in (1, 2))
        pd.testing.assert_frame_equal(a, b)
