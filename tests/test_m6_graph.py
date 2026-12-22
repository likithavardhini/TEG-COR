"""M6 exit criteria: traceable cross-layer graph paths on FDI and fault cases (spec Sections 7.3, 8, 14).

The FDI case uses the real simulated pilot. The physical-fault case is a hand-built event
stream (protection trip + downstream voltage sags) because fault simulation arrives in M4.
"""
import math

import pytest

from src.detection.physical_detector import sidak_threshold
from src.detection.pipeline import load_detector_config, run_detectors
from src.graph.event_schema import SCHEMA_VERSION, Event
from src.graph.graph_builder import RELATIONS, TemporalEventGraph, build_graph, load_correlation_config
from src.graph.graph_features import evidence_paths, graph_features, incident_subgraph
from src.simulation.scenario import load_config, run_scenario
from src.topology.asset_mapping import DeviceMap
from src.topology.ieee33 import load_network

CLK = 0.005


@pytest.fixture(scope="module")
def net():
    return load_network()


@pytest.fixture(scope="module")
def corr():
    return load_correlation_config()


@pytest.fixture
def g(net, corr):
    return TemporalEventGraph(net, DeviceMap(net), corr)


def ev(eid, t, layer, etype, asset, bus=None, branch=None, conf=0.99, score=5.0, clk=CLK):
    return Event(event_id=eid, event_time=t, arrival_time=t + 0.01, layer=layer, event_type=etype,
                 asset_id=asset, bus_id=bus, branch_id=branch, anomaly_score=score, confidence=conf,
                 clock_uncertainty=clk, provenance={"module": "test", "schema_version": SCHEMA_VERSION})


def rels(g, kind="event"):
    return {(u, k, v) for u, v, k in g.G.edges(keys=True)
            if g.G.nodes[u]["kind"] == kind and g.G.nodes[v]["kind"] == kind}


# ---------- static schema ----------

def test_static_asset_layer(g):
    types = {}
    for _, a in g.G.nodes(data=True):
        types[a["node_type"]] = types.get(a["node_type"], 0) + 1
    assert types == {"BUS": 33, "BRANCH": 37, "IED": 32, "RTU": 6, "CONTROLLER": 1}
    connected = [(u, v) for u, v, k in g.G.edges(keys=True) if k == "CONNECTED_TO"]
    assert len(connected) == 64                               # 32 closed branches, both directions
    assert not g.G.has_edge("BUS-18", "BUS-33")               # tie-line is open
    assert g.G.has_edge("IED-18", "BUS-18", key="MEASURES")
    assert g.G.has_edge("IED-18", "BRANCH-17", key="CONTROLS")
    assert g.G.has_edge("RTU-03", "IED-18", key="COMMUNICATES_WITH")
    assert {k for *_, k in g.G.edges(keys=True)} <= RELATIONS


def test_distance_definition(g):
    a = {"asset_id": "IED-18", "bus_id": "BUS-18"}
    assert g.distance(a, {"asset_id": "IED-18", "bus_id": None}) == 0
    assert g.distance(a, {"asset_id": "RTU-03", "bus_id": None}) == 1          # RTU section contains BUS-18
    assert g.distance(a, {"asset_id": "IED-17", "bus_id": "BUS-17"}) == 2      # 1 hop + 1
    assert g.distance(a, {"asset_id": "IED-30", "bus_id": "BUS-30"}) == g.hops["BUS-18"]["BUS-30"] + 1


# ---------- FDI pilot (real pipeline output) ----------

@pytest.fixture(scope="module")
def fdi_graph(net, corr):
    det = load_detector_config()
    res = run_scenario(load_config("config/attack_config.yaml"))
    events = run_detectors(res.observed_telemetry, res.packets, det,
                           sidak_threshold(det["physical"]["alpha_per_step"], 97)).events
    return build_graph(events, net, DeviceMap(net), corr)


def test_fdi_forms_one_conflict_component(fdi_graph):
    f = graph_features(fdi_graph, 89.0)
    # 28 residual events + the voltage step at 60 s; the step is physics-consistent context, so it is not linked.
    assert f["graph_nodes_physical_event"] == 29 and f["graph_nodes_control_event"] == 1
    assert f["graph_components"] == 2 and f["graph_lcc_size"] == 29 and f["graph_lcc_layers"] == 2
    assert f["graph_edges_conflicts_with"] == 28
    assert f["graph_edges_precedes"] == 0 and f["graph_edges_correlates_with"] == 0
    assert f["graph_S_G"] > 0.99
    ctx = [a for _, a in fdi_graph.G.nodes(data=True) if a.get("event_type") == "no_command_issued"]
    assert len(ctx) == 1 and ctx[0]["bus_id"] == "BUS-18" and ctx[0]["asset_id"] == "IED-18"


def test_fdi_evidence_path_is_traceable(fdi_graph):
    paths = evidence_paths(fdi_graph, 90.0)
    assert any("PHYSICAL_EVENT(voltage_residual_high@BUS-18" in p and "--CONFLICTS_WITH--> CONTROL_EVENT(no_command_issued@BUS-18" in p for p in paths)
    assert any(p.startswith("PHYSICAL_EVENT(") and p.endswith("--ASSOCIATED_WITH--> BUS-18") for p in paths)
    assert "IED-18 --MEASURES--> BUS-18" in paths
    sub = incident_subgraph(fdi_graph, 90.0)
    assert {"BUS-18", "IED-18"} <= set(sub.nodes)


def test_fdi_graph_is_empty_before_the_attack(fdi_graph):
    assert graph_features(fdi_graph, 55.0)["graph_event_nodes"] == 0


# ---------- physical fault (hand-built event stream) ----------

def fault_events():
    trip = ev("trip", 50.0, "control", "command_issued", "IED-11", bus="BUS-11", branch="BRANCH-10", conf=1.0, score=0.0)
    sags = [ev(f"sag{b}", 50.5, "physical", "voltage_sag", f"IED-{b}", bus=f"BUS-{b}") for b in (11, 12, 13, 14)]
    return [trip, *sags]


def test_fault_links_trip_to_sags_by_precedes(g):
    for e in fault_events():
        g.add_event(e)
    edges = rels(g)
    assert {(u, v) for u, k, v in edges if k == "PRECEDES"} == {("trip", "sag11"), ("trip", "sag12"), ("trip", "sag13")}
    assert not any(k == "CONFLICTS_WITH" for _, k, _ in edges)               # the command explains the change
    assert not any(a.get("event_type") == "no_command_issued" for _, a in g.G.nodes(data=True))
    # BUS-14 is downstream of BRANCH-10 (so no conflict) but 4 > d_max from the trip (so no edge either).
    assert "BUS-14" in g.downstream["BRANCH-10"] and g.G.degree("sag14") == 1   # only its BUS anchor
    assert g.G.has_edge("trip", "BRANCH-10", key="ASSOCIATED_WITH")
    assert g.G.has_edge("trip", "IED-11", key="EXPECTED_RESPONSE_OF")
    paths = evidence_paths(g, 51.0)
    assert any("CONTROL_EVENT(command_issued@BUS-11" in p and "--PRECEDES--> PHYSICAL_EVENT(voltage_sag@BUS-11" in p for p in paths)


def test_fault_and_fdi_differ_structurally(g, fdi_graph):
    for e in fault_events():
        g.add_event(e)
    fault, fdi = graph_features(g, 51.0), graph_features(fdi_graph, 90.0)
    assert fault["graph_edges_precedes"] > 0 and fault["graph_edges_conflicts_with"] == 0
    assert fdi["graph_edges_precedes"] == 0 and fdi["graph_edges_conflicts_with"] > 0


# ---------- edge rules ----------

def test_time_coincidence_alone_never_creates_an_edge(g):
    g.add_event(ev("p", 10.0, "physical", "voltage_residual_high", "IED-18", bus="BUS-18"))
    g.add_event(ev("far", 10.0, "cyber", "replay_suspected", "IED-30"))
    g.add_event(ev("near", 10.2, "cyber", "replay_suspected", "IED-18"))
    edges = rels(g)
    assert ("near", "CORRELATES_WITH", "p") in edges
    assert not any("far" in (u, v) for u, _, v in edges)


def test_precedes_respects_causal_order(g):
    g.add_event(ev("p", 10.0, "physical", "voltage_residual_high", "IED-18", bus="BUS-18"))
    g.add_event(ev("late_cmd", 11.0, "control", "command_issued", "IED-18", bus="BUS-18", branch="BRANCH-17", conf=1.0, score=0.0))
    assert not any(k == "PRECEDES" for _, k, _ in rels(g))


def test_clock_uncertainty_widens_the_window(g):
    s = math.sqrt(2) * CLK                     # sigma_clk,ij for two events with 5 ms each
    g.add_event(ev("c", 0.0, "control", "command_issued", "IED-18", bus="BUS-18", branch="BRANCH-17", conf=1.0, score=0.0))
    g.add_event(ev("in", 30.0 + 0.5 * s, "physical", "voltage_sag", "IED-18", bus="BUS-18"))
    g.add_event(ev("out", 30.0 + 2.0 * s, "physical", "voltage_sag", "IED-18", bus="BUS-18"))
    edges = rels(g)
    assert ("c", "PRECEDES", "in") in edges and ("c", "PRECEDES", "out") not in edges


def test_edge_weight_formula(g, corr):
    g.add_event(ev("c", 10.0, "control", "command_issued", "IED-18", bus="BUS-18", branch="BRANCH-17", conf=1.0, score=0.0))
    g.add_event(ev("p", 13.0, "physical", "voltage_sag", "IED-17", bus="BUS-17", conf=0.8))
    w = g.G.edges["c", "p", "PRECEDES"]["weight"]
    dt_eff = 3.0 - corr["clock_tolerance_kappa"] * math.sqrt(2) * CLK
    expected = math.exp(-dt_eff / corr["temporal_decay_tau_seconds"]) * math.exp(-2 / corr["spatial_decay_lambda_hops"]) * 1.0 * 1.0 * 0.8
    assert w == pytest.approx(expected, rel=1e-12)


def test_pruning_keeps_static_topology(g):
    n_static = g.G.number_of_nodes()
    g.add_event(ev("p", 0.0, "physical", "voltage_residual_high", "IED-18", bus="BUS-18"))
    assert g.G.number_of_nodes() == n_static + 2                 # event + derived no_command context
    assert g.prune(400.0) == 2
    assert g.G.number_of_nodes() == n_static


def test_unmapped_assets_are_recorded_not_linked(g):
    g.add_event(ev("x", 5.0, "cyber", "replay_suspected", "IED-99"))
    assert ("x", "IED-99") in g.G.graph["unmapped"]
    assert g.G.out_degree("x") == 0


def test_features_are_bus_agnostic(fdi_graph):
    assert not [k for k in graph_features(fdi_graph, 90.0) if "BUS" in k.upper() or "IED" in k.upper()]
