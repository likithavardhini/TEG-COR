"""Plotly figures for the dashboard. Every function draws pipeline output passed to it and nothing else."""
import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.correlation.localizer import BUSES
from src.graph.graph_features import components, event_subgraph, s_g

THEMES = {
    "light": {"surface": "#ffffff", "page": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "mark": "#c4c4c4",
              "cyber": "#257de0", "control": "#f47230", "physical": "#00b894", "pos": "#ec4647", "neg": "#257de0",
              "ramp": ["#eaf3fe", "#84b9f3", "#257de0", "#0e3d7e"], "band": "rgba(37,125,224,0.08)"},
    "dark": {"surface": "#191919", "page": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030", "mark": "#5c5c5c",
             "cyber": "#338ced", "control": "#e76624", "physical": "#00a888", "pos": "#eb6263", "neg": "#338ced",
             "ramp": ["#22303f", "#1757ac", "#338ced", "#cce3fd"], "band": "rgba(51,140,237,0.14)"},
}
SYMBOL = {"cyber": "circle", "control": "diamond", "physical": "square"}
LAYERS = ("cyber", "control", "physical")
DASH = {"CORRELATES_WITH": "solid", "PRECEDES": "dash", "CONFLICTS_WITH": "dot"}
NO_SUPPLY_PU = 0.5


def bus_positions() -> dict[str, tuple[float, float]]:
    """Schematic one-line layout: the main feeder on the middle row, the three laterals above and below."""
    pos = {f"BUS-{n}": (n, 0.0) for n in range(1, 19)}
    pos |= {f"BUS-{n}": (n - 17, 1.0) for n in range(19, 23)}
    pos |= {f"BUS-{n}": (n - 20 + 0.5, -1.0) for n in range(23, 26)}
    pos |= {f"BUS-{n}": (n - 19 + 0.5, -1.0) for n in range(26, 34)}
    return pos


def line_path(a: tuple, b: tuple) -> list[tuple[float, float]]:
    """Points of a line between two buses. Ties along a row bend around the buses in between."""
    if a[1] == b[1] and abs(a[0] - b[0]) > 1:
        y = a[1] + (0.5 if a[1] >= 0 else -0.5)
        step = 0.4 if a[0] < b[0] else -0.4
        return [a, (a[0] + step, y), (b[0] - step, y), b]
    return [a, b]


def _base(fig: go.Figure, th: dict, height: int, **kw) -> go.Figure:
    layout = dict(height=height, margin=dict(l=8, r=8, t=28, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                  font=dict(color=th["ink2"], size=13), hoverlabel=dict(font_size=13),
                  legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
    fig.update_layout(**{**layout, **kw})
    fig.update_xaxes(gridcolor=th["grid"], zeroline=False, linecolor=th["grid"])
    fig.update_yaxes(gridcolor=th["grid"], zeroline=False, linecolor=th["grid"])
    return fig


def latest(received: pd.DataFrame, measurement: str, key: str, t: float) -> pd.Series:
    """Last value of each device's measurement that had arrived by time t."""
    d = received[(received.measurement == measurement) & (received.arrival_time <= t)]
    return d.sort_values("time").groupby(key).value.last()


def feeder_map(received: pd.DataFrame, dmap, t: float, scores: dict | None, suspected: list[str], th: dict) -> go.Figure:
    """One-line diagram at time t. `scores` (bus -> confidence) colours the buses once a verdict exists."""
    pos, fig = bus_positions(), go.Figure()
    closed, volt = latest(received, "line_closed", "branch_id", t), latest(received, "vm_pu", "bus_id", t)
    for label, dash, want in (("Line closed", "solid", True), ("Line open", "dot", False)):
        x, y, mx, my, text = [], [], [], [], []
        for br, (a, b) in dmap.branch_buses.items():
            if br not in closed or bool(closed[br] >= 0.5) != want:
                continue
            path = line_path(pos[a], pos[b])
            x += [p[0] for p in path] + [None]
            y += [p[1] for p in path] + [None]
            mx.append((path[0][0] + path[-1][0]) / 2)
            my.append((path[len(path) // 2 - 1][1] + path[len(path) // 2][1]) / 2)
            text.append(f"{br}<br>{a} to {b}<br>Reported {'closed' if want else 'open'}")
        fig.add_scatter(x=x, y=y, mode="lines", name=label, hoverinfo="skip",
                        line=dict(color=th["ink2"] if want else th["mark"], width=2, dash=dash))
        fig.add_scatter(x=mx, y=my, mode="markers", marker=dict(size=14, opacity=0), hovertext=text, hoverinfo="text",
                        showlegend=False)
    dark = {b for b in BUSES if b in volt and volt[b] < NO_SUPPLY_PU}
    for name, group, symbol in (("Bus", [b for b in BUSES if b not in dark], "circle"),
                                ("Bus without supply", [b for b in BUSES if b in dark], "x")):
        if not group:
            continue
        hover = [f"<b>{b}</b><br>{dmap.device_for_bus(b)}, {dmap.bus_rtu[b]}<br>"
                 + (f"Reported voltage {volt[b]:.3f} p.u." if b in volt else "No voltage received yet")
                 + (f"<br>Location confidence {scores[b]:.0%}" if scores else "") for b in group]
        marker = dict(size=18, symbol=symbol, line=dict(color=th["ink2"], width=1.5),
                      color=[scores[b] for b in group] if scores else (th["surface"] if name == "Bus" else th["mark"]))
        if scores:
            marker.update(cmin=0, cmax=1, colorscale=[[i / 3, c] for i, c in enumerate(th["ramp"])], showscale=name == "Bus",
                          colorbar=dict(title=dict(text="Location<br>confidence", font_size=12), tickformat=".0%",
                                        thickness=10, len=0.9, outlinewidth=0))
        fig.add_scatter(x=[pos[b][0] for b in group], y=[pos[b][1] for b in group], mode="markers", name=name,
                        hovertext=hover, hoverinfo="text", marker=marker)
    for b in BUSES:
        hit = b in suspected
        fig.add_annotation(x=pos[b][0], y=pos[b][1], yshift=21 if pos[b][1] >= 0 else -21,
                           xshift=-9 if b == "BUS-2" else 0, showarrow=False,
                           text=f"<b>{b}</b>" if hit else b[4:],
                           font=dict(size=13 if hit else 11, color=th["ink"] if hit else th["ink2"]))
    _base(fig, th, 340)
    fig.update_xaxes(visible=False, range=[0.2, 18.8])
    fig.update_yaxes(visible=False, range=[-1.75, 1.5])
    return fig


def _where(a) -> str:
    return a.get("bus_id") or a.get("branch_id") or a["asset_id"]


def _event_hover(a: dict) -> str:
    val = ""
    if a.get("observed_value") is not None:
        val = f"<br>Observed {a['observed_value']:.4g}"
        if a.get("expected_value") is not None:
            val += f", expected {a['expected_value']:.4g}"
    return (f"<b>{a['event_type']}</b> at {_where(a)}<br>Device {a['asset_id']}, {a['layer']} layer<br>"
            f"Happened {a['event_time']:.2f} s, arrived {a['arrival_time']:.2f} s<br>Anomaly score {a['anomaly_score']:.2f}{val}")


def graph_links(g, w, t: float = np.inf) -> tuple[nx.MultiDiGraph, pd.DataFrame, float]:
    """(strongest component among events that had arrived by t, its links as a table, its correlation score)."""
    H = event_subgraph(g, w.end, w.end - w.start)
    H = H.subgraph([n for n, a in H.nodes(data=True) if a["arrival_time"] <= t])
    comps = components(H)
    if not comps:
        return nx.MultiDiGraph(), pd.DataFrame(), 0.0
    comp = max(comps, key=lambda c: s_g(H, c))
    K = nx.MultiDiGraph(H.subgraph(comp))
    rows = [{"from": f"{K.nodes[u]['event_type']} at {_where(K.nodes[u])}", "relation": d["relation"],
             "to": f"{K.nodes[v]['event_type']} at {_where(K.nodes[v])}", "weight": d["weight"], "time gap (s)": d["dt_eff"],
             "distance": d["distance"], "from_id": u, "to_id": v} for u, v, d in K.edges(data=True)]
    tab = pd.DataFrame(rows)
    return K, tab.sort_values("weight", ascending=False, ignore_index=True) if len(tab) else tab, s_g(H, comp)


def _number(name: str | None) -> int:
    digits = "".join(c for c in name or "" if c.isdigit())
    return int(digits) if digits else 0


def column_layout(g, K: nx.MultiDiGraph, nodes: set, assets: set) -> tuple[dict, dict[str, float]]:
    """One column per kind of node, sorted by location, so that each node has its own labelled slot."""
    cols: dict[str, list] = {}
    for layer in LAYERS:
        cols[f"{layer.capitalize()} alerts"] = sorted((n for n in nodes if K.nodes[n]["layer"] == layer), key=lambda n: (
            _number(K.nodes[n].get("bus_id") or K.nodes[n]["asset_id"]), K.nodes[n]["event_time"], n))
    places = {a for a in assets if g.G.nodes[a]["node_type"] in ("BUS", "BRANCH")}
    cols["Location"] = sorted(places, key=lambda a: (a.startswith("BRANCH"), _number(a)))
    cols["Devices"] = sorted(assets - places, key=lambda a: (not a.startswith("IED"), _number(a)))
    cols = {k: v for k, v in cols.items() if v}
    pos, heads, x = {}, {}, 0.0
    for name, members in cols.items():
        heads[name] = x
        for i, n in enumerate(members):      # neighbours in a column are staggered so links between them stay visible
            pos[n] = (x + 0.08 * (i % 2), 1 - (i + 0.5) / len(members))
        x += 1.5 if name.endswith("alerts") else 0.8      # alert labels are long
    return pos, heads


def event_graph(g, K: nx.MultiDiGraph, links: pd.DataFrame, top: int, assets: bool, th: dict) -> go.Figure:
    """The `top` strongest links between alerts, optionally with the buses, lines and devices they sit on."""
    show = links.head(top).rename(columns={"from": "source"})
    nodes = set(show.from_id) | set(show.to_id)
    anchors = []
    if assets:
        for n in sorted(nodes):
            for _, a, rel in g.G.out_edges(n, keys=True):
                if g.G.nodes[a]["kind"] == "asset":
                    anchors.append((n, a, rel))
        for a in sorted({a for _, a, _ in anchors}):
            for dev, _, rel in g.G.in_edges(a, keys=True):
                if rel in ("MEASURES", "CONTROLS"):
                    anchors.append((dev, a, rel))
    A = sorted({x for u, v, _ in anchors for x in (u, v) if g.G.nodes[x]["kind"] == "asset"})
    pos, columns = column_layout(g, K, nodes, set(A))
    fig = go.Figure()

    def lines(pairs, name, color, dash, width, legend=True):
        x = [c for u, v in pairs for c in (pos[u][0], pos[v][0], None)]
        y = [c for u, v in pairs for c in (pos[u][1], pos[v][1], None)]
        fig.add_scatter(x=x, y=y, mode="lines", name=name, legendgroup=name, showlegend=legend, hoverinfo="skip",
                        line=dict(color=color, width=width, dash=dash))
    if anchors:
        lines([(u, v) for u, v, _ in anchors], "Location and device links", th["mark"], "solid", 1)
        fig.add_scatter(x=[(pos[u][0] + pos[v][0]) / 2 for u, v, _ in anchors], y=[(pos[u][1] + pos[v][1]) / 2 for u, v, _ in anchors],
                        mode="markers", marker=dict(size=10, opacity=0), showlegend=False, hoverinfo="text",
                        hovertext=[rel for *_, rel in anchors])
    for rel, dash in DASH.items():
        sel, first = show[show.relation == rel], True
        for lo, hi, width in ((0, 0.3, 1), (0.3, 0.6, 2), (0.6, 1.01, 3.5)):
            part = sel[(sel.weight >= lo) & (sel.weight < hi)]
            if len(part):
                lines(list(zip(part.from_id, part.to_id)), rel, th["ink2"], dash, width, first)
                first = False
    fig.add_scatter(x=[(pos[r.from_id][0] + pos[r.to_id][0]) / 2 for r in show.itertuples()],
                    y=[(pos[r.from_id][1] + pos[r.to_id][1]) / 2 for r in show.itertuples()], mode="markers",
                    marker=dict(size=12, opacity=0), showlegend=False, hoverinfo="text",
                    hovertext=[f"<b>{r.relation}</b><br>{r.source}<br>to {r.to}<br>Weight {r.weight:.3f}" for r in show.itertuples()])
    if anchors:
        fig.add_scatter(x=[pos[a][0] for a in A], y=[pos[a][1] for a in A], mode="markers",
                        name="Bus, line or device", hoverinfo="text", hovertext=[f"{a} ({g.G.nodes[a]['node_type']})" for a in A],
                        marker=dict(size=8, color=th["mark"]))
    for layer in LAYERS:
        N = sorted(n for n in nodes if K.nodes[n]["layer"] == layer)
        if N:
            fig.add_scatter(x=[pos[n][0] for n in N], y=[pos[n][1] for n in N], mode="markers",
                            name=f"{layer.capitalize()} alert", hovertext=[_event_hover(K.nodes[n]) for n in N], hoverinfo="text",
                            marker=dict(size=12, symbol=SYMBOL[layer], color=th[layer], line=dict(color=th["surface"], width=2)))
    for n in pos:       # labels get a background so that links passing behind them do not strike them out
        alert = n in nodes
        fig.add_annotation(x=pos[n][0], y=pos[n][1], xshift=9, xanchor="left", showarrow=False, borderpad=1, bgcolor=th["page"],
                           text=f"{K.nodes[n]['event_type']}, {_where(K.nodes[n])}" if alert else n,
                           font=dict(size=11, color=th["ink"] if alert else th["ink2"]))
    for name, x in columns.items():
        fig.add_annotation(x=x, y=1.0, yref="paper", text=f"<b>{name}</b>", showarrow=False, xanchor="left", yanchor="bottom",
                           font=dict(color=th["ink2"], size=12))
    tallest = max(sum(0 <= x - x0 < 0.5 for x, _ in pos.values()) for x0 in columns.values())
    _base(fig, th, 110 + max(240, 24 * int(tallest)), hovermode="closest", margin=dict(l=8, r=8, t=70, b=8),
          legend=dict(orientation="h", y=1.0, yref="container", yanchor="top", x=0))
    fig.update_xaxes(visible=False, range=[-0.08, max(columns.values()) + (0.6 if "Devices" in columns else 1.4)])
    fig.update_yaxes(visible=False, range=[0, 1])
    return fig


def timeline(events: list, w, t: float, th: dict) -> go.Figure:
    """Alerts by kind over time, with the incident window shaded."""
    fig = go.Figure()
    order = [k for layer in reversed(LAYERS) for k in sorted({e.event_type for e in events if e.layer == layer}, reverse=True)]
    fig.add_vrect(x0=w.start, x1=w.end, fillcolor=th["band"], line_width=0, layer="below")
    for x, text in ((w.trigger, "First alert"), (w.end, "Verdict")):
        if x <= t:
            fig.add_vline(x=x, line=dict(color=th["ink2"], width=1), annotation_text=text, annotation_font_color=th["ink2"])
    for layer in LAYERS:
        ev = [e for e in events if e.layer == layer]
        if ev:
            fig.add_scatter(x=[e.event_time for e in ev], y=[e.event_type for e in ev], mode="markers",
                            name=f"{layer.capitalize()} alert", hovertext=[_event_hover(e.model_dump()) for e in ev], hoverinfo="text",
                            marker=dict(size=10, symbol=SYMBOL[layer], color=th[layer], line=dict(color=th["surface"], width=1)))
    _base(fig, th, 150 + 30 * max(len(order), 2), showlegend=True)
    fig.update_yaxes(categoryorder="array", categoryarray=order)
    fig.update_xaxes(title="Time in run (s)", range=[w.start - 2, w.end + 6])
    return fig


def series(received: pd.DataFrame, bus: str, measurement: str, unit: str, w, t: float, th: dict, limits: dict | None = None) -> go.Figure:
    """One bus's received readings around the incident. Gaps are samples that never arrived."""
    d = received[(received.bus_id == bus) & (received.measurement == measurement) & (received.arrival_time <= t)
                 & received.time.between(w.start - 15, w.end + 15)].sort_values("time")
    s = d.groupby("time").value.last()
    if len(s):
        s = s.reindex(np.arange(s.index.min(), s.index.max() + 1))
    fig = go.Figure(go.Scatter(x=s.index, y=s.values, mode="lines", line=dict(color=th["cyber"], width=2), name=bus,
                               hovertemplate="%{x:.0f} s: %{y:.4f} " + unit + "<extra></extra>"))
    fig.add_vrect(x0=w.start, x1=w.end, fillcolor=th["band"], line_width=0, layer="below")
    fig.add_vline(x=w.trigger, line=dict(color=th["ink2"], width=1), annotation_text="First alert", annotation_font_color=th["ink2"])
    for k, v in (limits or {}).items():
        if len(s.dropna()) and (s.min() < v + 0.02 if k == "min" else s.max() > v - 0.02):
            fig.add_hline(y=v, line=dict(color=th["mark"], width=1), annotation_text=f"{k} limit {v}", annotation_font_color=th["ink2"])
    _base(fig, th, 280, showlegend=False, hovermode="x")
    fig.update_xaxes(title="Time in run (s)")
    fig.update_yaxes(title=f"{bus} ({unit})")
    return fig


def signed_bars(names: list[str], values: list[float], xlabel: str, th: dict) -> go.Figure:
    """Contributions for (red) and against (blue) the verdict, strongest first."""
    n, v = names[::-1], values[::-1]
    pad = 0.18 * max((abs(x) for x in v), default=1) or 1
    fig = go.Figure(go.Bar(x=v, y=n, orientation="h", width=0.6,
                           marker=dict(color=[th["pos"] if x >= 0 else th["neg"] for x in v], cornerradius=4),
                           text=[f"{x:+.2f}" for x in v], textposition="outside", cliponaxis=False, textfont=dict(color=th["ink"]),
                           hovertemplate="%{y}: %{x:+.3f}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=th["ink2"], width=1))
    _base(fig, th, 80 + 32 * max(len(n), 1), showlegend=False)
    fig.update_xaxes(title=xlabel, range=[min(0, min(v, default=0)) - pad, max(0, max(v, default=0)) + pad])
    return fig
