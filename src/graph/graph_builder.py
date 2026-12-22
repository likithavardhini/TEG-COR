"""Temporal heterogeneous event graph G_t = (V_t, E_t, R) (spec Sections 7.3 and 8).

Static asset nodes: BUS, BRANCH, IED, RTU, CONTROLLER.
Dynamic event nodes: CYBER_EVENT, CONTROL_EVENT, PHYSICAL_EVENT.
Event-to-asset edges anchor each event to its mapped assets. Event-to-event
edges are created only when all three hold: clock-adjusted time gap within
W_corr, topological distance within d_max, and a permitted (type, relation,
type) triple in the compatibility matrix. Timestamp proximity alone never
creates an edge.
"""
import math
import uuid
from dataclasses import dataclass

import networkx as nx
import yaml

from src.graph.event_schema import SCHEMA_VERSION, Event
from src.topology.asset_mapping import DeviceMap, N_RADIAL_BRANCHES
from src.topology.ieee33 import feeder_graph

RELATIONS = {"OBSERVED_ON", "ASSOCIATED_WITH", "MEASURES", "CONTROLS", "CONNECTED_TO", "COMMUNICATES_WITH",
             "PRECEDES", "EXPECTED_RESPONSE_OF", "CONFLICTS_WITH", "CORRELATES_WITH"}
EVENT_NODE_TYPE = {"cyber": "CYBER_EVENT", "control": "CONTROL_EVENT", "physical": "PHYSICAL_EVENT"}
COMMAND_CONTEXT_TYPES = {"command_issued", "no_command_issued", "command_without_response",
                         "protection_pickup", "protection_trip"}
EXPLAINING_TYPES = ("command_issued", "unauth_command", "protection_pickup", "protection_trip")
_NS = uuid.UUID("0b9d3c3e-2f7a-4d8e-a1b5-7c6d5e4f3a2b")


def load_correlation_config(path: str = "config/correlation_config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass(frozen=True)
class Rule:
    source: str
    relation: str
    target: str
    c: float
    source_events: frozenset
    target_events: frozenset

    def matches(self, src: dict, dst: dict) -> bool:
        return (src["node_type"] == self.source and dst["node_type"] == self.target
                and (not self.source_events or src["event_type"] in self.source_events)
                and (not self.target_events or dst["event_type"] in self.target_events))


class TemporalEventGraph:
    def __init__(self, net, dmap: DeviceMap, cfg: dict):
        self.cfg = cfg
        self.dmap = dmap
        self.W = cfg["window_seconds"]
        self.tau = cfg["temporal_decay_tau_seconds"]
        self.lam = cfg["spatial_decay_lambda_hops"]
        self.kappa = cfg["clock_tolerance_kappa"]
        self.d_max = cfg["max_topological_distance"]
        self.context_types = set(cfg.get("context_event_types", []))
        self.rules = [Rule(r["source"], r["relation"], r["target"], float(r["c"]),
                           frozenset(r.get("source_events", [])), frozenset(r.get("target_events", [])))
                      for r in cfg["compatibility"]]
        for r in self.rules:
            if r.relation not in RELATIONS or not 0 < r.c <= 1:
                raise ValueError(f"Invalid compatibility rule {r}")
        self.feeder = feeder_graph(net)
        self.hops = dict(nx.all_pairs_shortest_path_length(self.feeder))
        # Buses electrically downstream of each branch on the radial feeder (rooted at the slack bus).
        tree = nx.bfs_tree(self.feeder, "BUS-1")
        self.downstream = {}
        for br, (a, b) in dmap.branch_buses.items():
            child = b if tree.has_edge(a, b) else a if tree.has_edge(b, a) else None
            self.downstream[br] = ({child} | nx.descendants(tree, child)) if child else set()
        self.G = nx.MultiDiGraph(unmapped=[])
        self._build_static(net)

    # ---------- static topology ----------
    def _build_static(self, net):
        G, d = self.G, self.dmap
        for bus in self.feeder.nodes:
            G.add_node(bus, kind="asset", node_type="BUS")
        for br, (a, b) in d.branch_buses.items():
            G.add_node(br, kind="asset", node_type="BRANCH")
        for u, v, data in self.feeder.edges(data=True):
            G.add_edge(u, v, key="CONNECTED_TO", relation="CONNECTED_TO", branch_id=data["branch_id"])
            G.add_edge(v, u, key="CONNECTED_TO", relation="CONNECTED_TO", branch_id=data["branch_id"])
        G.add_node(d.controller, kind="asset", node_type="CONTROLLER")
        for rtu in sorted(set(d.bus_rtu.values())):
            G.add_node(rtu, kind="asset", node_type="RTU")
            G.add_edge(d.controller, rtu, key="COMMUNICATES_WITH", relation="COMMUNICATES_WITH")
        for ied, bus in d.ied_bus.items():
            G.add_node(ied, kind="asset", node_type="IED")
            G.add_edge(ied, bus, key="MEASURES", relation="MEASURES")
            G.add_edge(d.bus_rtu[bus], ied, key="COMMUNICATES_WITH", relation="COMMUNICATES_WITH")
        G.add_edge(d.bus_rtu["BUS-1"], "BUS-1", key="MEASURES", relation="MEASURES")
        for br, dev in d.branch_device.items():
            G.add_edge(dev, br, key="CONTROLS", relation="CONTROLS")

    # ---------- helpers ----------
    def event_nodes(self, t_lo: float = -math.inf, t_hi: float = math.inf) -> list[str]:
        return [n for n, a in self.G.nodes(data=True)
                if a["kind"] == "event" and t_lo <= a["event_time"] <= t_hi]

    def _buses_of(self, a: dict) -> set[str]:
        if a.get("bus_id"):
            return {a["bus_id"]}
        dev = a["asset_id"]
        bus = self.dmap.bus_for_device(dev)
        if bus:
            return {bus}
        return {b for b, r in self.dmap.bus_rtu.items() if r == dev}   # RTU-level event: its whole section

    def distance(self, a: dict, b: dict) -> float:
        """Heterogeneous topological distance d_ij (spec Section 7.3)."""
        if a["asset_id"] == b["asset_id"] or (a.get("bus_id") and a.get("bus_id") == b.get("bus_id")):
            return 0
        ba, bb = self._buses_of(a), self._buses_of(b)
        if not ba or not bb:
            return math.inf
        if ba & bb:   # a device-level event and an event on a bus that device measures
            return 1
        return min(self.hops[x][y] for x in ba for y in bb) + 1

    def dt_eff(self, a: dict, b: dict) -> float:
        s = math.sqrt(a["clock_uncertainty"] ** 2 + b["clock_uncertainty"] ** 2)
        return max(0.0, abs(a["event_time"] - b["event_time"]) - self.kappa * s)

    def weight(self, a: dict, b: dict, c: float) -> float:
        return (math.exp(-self.dt_eff(a, b) / self.tau) * math.exp(-self.distance(a, b) / self.lam)
                * c * a["confidence"] * b["confidence"])

    def _causal_ok(self, rule: Rule, src: dict, dst: dict) -> bool:
        if rule.relation == "PRECEDES":     # cause may not follow effect beyond clock tolerance
            s = math.sqrt(src["clock_uncertainty"] ** 2 + dst["clock_uncertainty"] ** 2)
            return src["event_time"] <= dst["event_time"] + self.kappa * s
        return True

    # ---------- mutation ----------
    def _add_event_node(self, e: Event) -> str:
        attrs = e.model_dump()
        attrs.update(kind="event", node_type=EVENT_NODE_TYPE[e.layer])
        self.G.add_node(e.event_id, **attrs)
        return e.event_id

    def _anchor(self, n: str):
        a = self.G.nodes[n]
        targets = []
        if a["layer"] == "physical":
            targets += [("ASSOCIATED_WITH", a.get("bus_id")), ("ASSOCIATED_WITH", a.get("branch_id"))]
        elif a["layer"] == "control":
            rel = "EXPECTED_RESPONSE_OF" if a["event_type"] in COMMAND_CONTEXT_TYPES else "OBSERVED_ON"
            targets += [(rel, a["asset_id"]), ("ASSOCIATED_WITH", a.get("branch_id"))]
        else:
            targets += [("OBSERVED_ON", a["asset_id"])]
        for rel, target in targets:
            if target is None:
                continue
            if target in self.G and self.G.nodes[target]["kind"] == "asset":
                self.G.add_edge(n, target, key=rel, relation=rel)
            else:
                self.G.graph["unmapped"].append((n, target))

    def _link(self, n: str) -> list[tuple]:
        """Create every permitted event-event edge between n and the events already in the graph."""
        a = self.G.nodes[n]
        new = []
        lo, hi = a["event_time"] - self.W - 1.0, a["event_time"] + self.W + 1.0
        for m in self.event_nodes(lo, hi):
            if m == n:
                continue
            b = self.G.nodes[m]
            for src_id, src, dst_id, dst in ((n, a, m, b), (m, b, n, a)):
                for rule in self.rules:
                    if not rule.matches(src, dst) or self.G.has_edge(src_id, dst_id, key=rule.relation):
                        continue
                    if self.dt_eff(src, dst) > self.W or self.distance(src, dst) > self.d_max:
                        continue
                    if not self._causal_ok(rule, src, dst):
                        continue
                    w = self.weight(src, dst, rule.c)
                    self.G.add_edge(src_id, dst_id, key=rule.relation, relation=rule.relation, weight=w,
                                    dt_eff=self.dt_eff(src, dst), distance=self.distance(src, dst), c=rule.c)
                    new.append((src_id, rule.relation, dst_id, w))
        return new

    def _command_context(self, n: str) -> None:
        """For a physical anomaly with no nearby command in the window, add a no_command_issued node.

        This is the 'absence of an explaining command' evidence of spec Sections 8.1 and 15.2,
        derived from the command log already in the graph (command_issued / unauth_command nodes).
        """
        a = self.G.nodes[n]
        tol = self.kappa * math.sqrt(2) * a["clock_uncertainty"]
        for m in self.event_nodes(a["event_time"] - self.W, a["event_time"] + tol):
            b = self.G.nodes[m]
            if b["layer"] == "control" and b["event_type"] in EXPLAINING_TYPES and (
                    b["event_type"] == "protection_pickup"      # a fault sags the whole feeder
                    or self.distance(a, b) <= self.d_max
                    or a["bus_id"] in self.downstream.get(b.get("branch_id"), ())):
                return   # a switching action explains changes near it and anywhere downstream of its branch
            if b["layer"] == "control" and b["event_type"] == "no_command_issued" and b["bus_id"] == a["bus_id"]:
                return   # reuse the open no-command node for this bus
        ctx = Event(
            event_id=str(uuid.uuid5(_NS, f"no_command|{a['bus_id']}|{a['event_time']:.6f}")),
            event_time=a["event_time"], arrival_time=a["arrival_time"], layer="control",
            event_type="no_command_issued", asset_id=a["asset_id"], bus_id=a["bus_id"],
            anomaly_score=0.0, confidence=1.0, clock_uncertainty=a["clock_uncertainty"],
            provenance={"module": "graph_builder", "schema_version": SCHEMA_VERSION,
                        "derived_from": n, "lookback_seconds": self.W})
        m = self._add_event_node(ctx)
        self._anchor(m)
        self._link(m)     # earlier unexplained events near this bus may also conflict with it

    def add_event(self, e: Event) -> list[tuple]:
        """Insert one event (in arrival order) and return the event-event edges it created."""
        if e.event_id in self.G:
            return []
        n = self._add_event_node(e)
        self._anchor(n)
        if e.layer == "physical" and e.bus_id and e.event_type in self.context_types:
            self._command_context(n)
        return self._link(n)

    def prune(self, t_now: float) -> int:
        old = self.event_nodes(t_hi=t_now - self.cfg["retention_seconds"])
        self.G.remove_nodes_from(old)
        return len(old)


def build_graph(events: list[Event], net, dmap: DeviceMap, cfg: dict) -> TemporalEventGraph:
    g = TemporalEventGraph(net, dmap, cfg)
    for e in sorted(events, key=lambda e: (e.arrival_time, e.event_time)):
        g.add_event(e)
    return g
