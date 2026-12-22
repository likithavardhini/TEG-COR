"""Sprint 1 exit criteria (spec Sections 14.1, M1-M3 and Appendix B)."""
import dataclasses

import numpy as np
import pandas as pd
import pandapower as pp
import pytest

from src.attacks.fdi import FDIConfig, apply_fdi
from src.simulation.load_profiles import make_profile
from src.simulation.power_flow import run_trajectory
from src.simulation.scenario import load_config, run_scenario
from src.topology.asset_mapping import (
    all_bus_ids, branch_endpoints, branch_to_pp, bus_to_pp, pp_to_branch, pp_to_bus,
)
from src.topology.ieee33 import feeder_graph, load_network

KEY = ["time", "asset_id", "measurement"]
FORBIDDEN_OBSERVED_COLUMNS = {"attack_active", "attack_type", "target_bus", "applied_delta",
                              "scenario_label", "campaign_truth", "incident_class", "true_value"}


@pytest.fixture(scope="module")
def cfg():
    return load_config("config/attack_config.yaml")


@pytest.fixture(scope="module")
def attacked(cfg):
    return run_scenario(cfg)


@pytest.fixture(scope="module")
def baseline(cfg):
    return run_scenario(cfg, attack_enabled=False)


# ---------- M1: topology and mapping ----------

def test_bus_mapping_roundtrip():
    assert bus_to_pp("BUS-18") == 17
    assert pp_to_bus(17) == "BUS-18"
    assert [bus_to_pp(pp_to_bus(i)) for i in range(33)] == list(range(33))
    for bad in ("BUS-0", "BUS-34", "18", "bus-18", None):
        with pytest.raises(ValueError):
            bus_to_pp(bad)


def test_branch_mapping_matches_network():
    net = load_network()
    assert branch_to_pp("BRANCH-17") == 16 and pp_to_branch(16) == "BRANCH-17"
    assert set(branch_endpoints(net, "BRANCH-17")) == {"BUS-17", "BUS-18"}
    for k in range(1, 18):
        assert set(branch_endpoints(net, f"BRANCH-{k}")) == {f"BUS-{k}", f"BUS-{k + 1}"}
    ties = {frozenset(branch_endpoints(net, f"BRANCH-{k}")) for k in range(33, 38)}
    assert ties == {frozenset(p) for p in [("BUS-8", "BUS-21"), ("BUS-9", "BUS-15"), ("BUS-12", "BUS-22"),
                                           ("BUS-18", "BUS-33"), ("BUS-25", "BUS-29")]}


def test_bus18_is_a_leaf_of_the_radial_feeder():
    g = feeder_graph(load_network())
    assert g.number_of_edges() == 32 and len(g) == 33
    assert list(g.neighbors("BUS-18")) == ["BUS-17"]


@pytest.mark.parametrize("profile", ["normal", "peak"])
def test_power_flow_converges(profile):
    net = load_network()
    truth = run_trajectory(net, np.array([0.0]), make_profile(profile))
    v = truth[truth.measurement == "vm_pu"].set_index("bus_id").value
    assert v.idxmin() == "BUS-18"
    if profile == "normal":
        assert v["BUS-18"] == pytest.approx(0.9131, abs=1e-4)


# ---------- M2/M3: data separation and FDI ----------

def test_ground_truth_identical_to_unattacked_baseline(attacked, baseline):
    pd.testing.assert_frame_equal(attacked.ground_truth, baseline.ground_truth)


def test_only_bus18_vm_changes_inside_window(attacked, baseline):
    a = attacked.observed_telemetry.set_index(KEY).sort_index()
    b = baseline.observed_telemetry.set_index(KEY).sort_index()
    assert a.index.equals(b.index)
    changed = a[~np.isclose(a.value, b.value, rtol=0, atol=0)]
    assert set(changed.bus_id) == {"BUS-18"}
    assert set(changed.index.get_level_values("measurement")) == {"vm_pu"}
    t = changed.index.get_level_values("time")
    assert t.min() == 60.0 and t.max() == 89.0 and len(changed) == 30


def test_medium_relative_bias_is_three_percent(attacked, baseline):
    sel = lambda r: r.observed_telemetry.query("bus_id == 'BUS-18' and measurement == 'vm_pu' and 60 <= time < 90").sort_values("time").value.to_numpy()
    np.testing.assert_allclose(sel(attacked) / sel(baseline), 1.03, rtol=1e-12)
    assert attacked.attack_truth.attack_active.sum() == 30


def test_observed_stream_carries_no_ground_truth(attacked):
    cols = set(attacked.observed_telemetry.columns)
    assert not cols & FORBIDDEN_OBSERVED_COLUMNS
    assert not set(attacked.observed_telemetry.measurement) & {"va_degree", "loading_percent"}


def test_runs_are_reproducible_by_seed(cfg, attacked):
    again = run_scenario(cfg)
    pd.testing.assert_frame_equal(again.observed_telemetry, attacked.observed_telemetry)
    other = run_scenario(cfg, seed=7)
    assert not np.allclose(other.observed_telemetry.value, attacked.observed_telemetry.value)


def test_noise_level_matches_config(baseline):
    obs = baseline.observed_telemetry.query("measurement == 'vm_pu'").set_index(["time", "bus_id"]).value
    tru = baseline.ground_truth.query("measurement == 'vm_pu'").set_index(["time", "bus_id"]).value
    assert (obs - tru.loc[obs.index]).std() == pytest.approx(0.003, rel=0.05)


# ---------- FDI module unit tests ----------

def _frame(v=0.9):
    return pd.DataFrame({"bus_id": ["BUS-18", "BUS-17"], "measurement": ["vm_pu", "vm_pu"], "value": [v, v]})


@pytest.mark.parametrize("mode,direction,t,expected", [
    ("relative", 1, 60.0, 0.9 * 1.03),
    ("relative", -1, 75.0, 0.9 * 0.97),
    ("additive", 1, 75.0, 0.93),
    ("ramp", 1, 75.0, 0.9 * 1.015),
    ("relative", 1, 90.0, 0.9),   # window end is exclusive
    ("relative", 1, 59.0, 0.9),
])
def test_fdi_modes(mode, direction, t, expected):
    out, truth = apply_fdi(_frame(), FDIConfig(mode=mode, direction=direction), t)
    assert out.value.iloc[0] == pytest.approx(expected)
    assert out.value.iloc[1] == 0.9
    assert truth["attack_active"] == (60.0 <= t < 90.0)


def test_fdi_does_not_mutate_input():
    f = _frame()
    apply_fdi(f, FDIConfig(), 70.0)
    assert f.value.tolist() == [0.9, 0.9]


@pytest.mark.parametrize("bad", [
    {"duration_seconds": 0}, {"start_time": -1}, {"intensity": "extreme"},
    {"direction": 2}, {"target_bus": "BUS-99"}, {"target_bus": "BUS-1"},
])
def test_fdi_config_validation(bad):
    with pytest.raises(ValueError):
        dataclasses.replace(FDIConfig(), **bad).validate()
