"""Graph features X_graph, correlation score S_G and evidence paths (spec Sections 7.3, 10.3, 11.1).

S_G(K) = 1 - exp(-sum of w_ij over the event-to-event edges of component K). Event-to-asset
anchor edges carry no weight and are not part of S_G. Every feature is bus-agnostic.
"""
import math
from collections import Counter

import networkx as nx

from src.graph.graph_builder import TemporalEventGraph

EVENT_EDGE_RELATIONS = ("PRECEDES", "CONFLICTS_WITH", "CORRELATES_WITH")
EVENT_NODE_TYPES = ("CYBER_EVENT", "CONTROL_EVENT", "PHYSICAL_EVENT")


def event_subgraph(g: TemporalEventGraph, t_now: float, window: float | None = None) -> nx.MultiDiGraph:
    """Event nodes inside [t_now - W, t_now], plus event nodes directly linked to them, and their weighted
    event-to-event edges. The one-hop closure keeps a shared context node (e.g. no_command_issued, stamped
    at the first anomaly) while the anomalies that point at it are still inside the window.
    """
    W = g.W if window is None else window
    core = g.event_nodes(t_now - W, t_now)
    nodes = set(core)
    for n in core:
        for nb in nx.all_neighbors(g.G, n):
            a = g.G.nodes[nb]
            if a["kind"] == "event" and a["event_time"] <= t_now:
                nodes.add(nb)
    H = nx.MultiDiGraph()
    H.add_nodes_from((n, g.G.nodes[n]) for n in nodes)
    keep = set(nodes)
    for u, v, k, d in g.G.edges(keys=True, data=True):
        if u in keep and v in keep and d["relation"] in EVENT_EDGE_RELATIONS:
            H.add_edge(u, v, key=k, **d)
    return H


def components(H: nx.MultiDiGraph) -> list[set]:
    return sorted(nx.connected_components(H.to_undirected(as_view=True)), key=len, reverse=True)


def s_g(H: nx.MultiDiGraph, comp: set) -> float:
    total = sum(d["weight"] for u, v, d in H.edges(data=True) if u in comp and v in comp)
    return 1.0 - math.exp(-total)


def graph_features(g: TemporalEventGraph, t_now: float, window: float | None = None) -> dict:
    H = event_subgraph(g, t_now, window)
    comps = components(H)
    f = {"time": t_now, "graph_event_nodes": H.number_of_nodes(), "graph_event_edges": H.number_of_edges()}
    types = Counter(a["node_type"] for _, a in H.nodes(data=True))
    for t in EVENT_NODE_TYPES:
        f[f"graph_nodes_{t.lower()}"] = types.get(t, 0)
    weights = [d["weight"] for *_, d in H.edges(data=True)]
    f["graph_weight_sum"] = sum(weights)
    f["graph_weight_max"] = max(weights, default=0.0)
    for rel in EVENT_EDGE_RELATIONS:
        w = [d["weight"] for *_, d in H.edges(data=True) if d["relation"] == rel]
        f[f"graph_edges_{rel.lower()}"] = len(w)
        f[f"graph_{rel.lower()}_weight_sum"] = sum(w)
        f[f"graph_{rel.lower()}_weight_max"] = max(w, default=0.0)
    scores = [s_g(H, c) for c in comps]
    f["graph_S_G"] = max(scores, default=0.0)
    f["graph_components"] = len(comps)
    largest = comps[0] if comps else set()
    f["graph_lcc_size"] = len(largest)
    f["graph_lcc_hop_diameter"] = (nx.diameter(H.subgraph(largest).to_undirected()) if len(largest) > 1 else 0)
    f["graph_lcc_layers"] = len({H.nodes[n]["layer"] for n in largest})
    f["graph_lcc_S_G"] = s_g(H, largest) if largest else 0.0
    return f


def _label(g: TemporalEventGraph, n: str) -> str:
    a = g.G.nodes[n]
    if a["kind"] == "asset":
        return n
    where = a.get("bus_id") or a.get("branch_id") or a["asset_id"]
    score = f", score={a['anomaly_score']:.2f}" if a["anomaly_score"] else ""
    return f"{a['node_type']}({a['event_type']}@{where}{score}, t={a['event_time']:g})"


def evidence_paths(g: TemporalEventGraph, t_now: float, top_k: int = 3, window: float | None = None) -> list[str]:
    """Highest-weight event-event edges of the strongest component, each with its asset anchoring."""
    H = event_subgraph(g, t_now, window)
    comps = components(H)
    if not comps:
        return []
    comp = max(comps, key=lambda c: s_g(H, c))
    edges = sorted(((u, v, d) for u, v, d in H.edges(data=True) if u in comp and v in comp),
                   key=lambda e: e[2]["weight"], reverse=True)[:top_k]
    lines, seen = [], set()
    for u, v, d in edges:
        lines.append(f"{_label(g, u)} --{d['relation']}--> {_label(g, v)}  [w={d['weight']:.3f}]")
        for n in (u, v):
            for _, asset, rel in g.G.out_edges(n, keys=True):
                if g.G.nodes[asset]["kind"] != "asset" or (n, rel, asset) in seen:
                    continue
                seen.add((n, rel, asset))
                lines.append(f"{_label(g, n)} --{rel}--> {asset}")
                for dev, _, r2 in g.G.in_edges(asset, keys=True):
                    if r2 in ("MEASURES", "CONTROLS") and (dev, r2, asset) not in seen:
                        seen.add((dev, r2, asset))
                        lines.append(f"{dev} --{r2}--> {asset}")
    return lines


def incident_subgraph(g: TemporalEventGraph, t_now: float, window: float | None = None) -> nx.MultiDiGraph:
    """Strongest component plus its anchor assets, for export and drawing."""
    H = event_subgraph(g, t_now, window)
    comps = components(H)
    if not comps:
        return nx.MultiDiGraph()
    comp = max(comps, key=lambda c: s_g(H, c))
    nodes = set(comp)
    for n in comp:
        nodes |= {v for _, v in g.G.out_edges(n) if g.G.nodes[v]["kind"] == "asset"}
    nodes |= {u for v in list(nodes) if g.G.nodes[v].get("node_type") in ("BUS", "BRANCH")
              for u, _, k in g.G.in_edges(v, keys=True) if k in ("MEASURES", "CONTROLS")}
    return g.G.subgraph(nodes).copy()
