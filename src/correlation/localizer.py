"""Bus localization: ranks the 33 buses of an incident window by how likely each is an affected location.

One row per bus, built from the window's events. Features describe the evidence at the bus and its
neighbourhood, never its name, so the ranker can be applied to buses it was not trained on (Experiment E6).
The target is the label's affected_bus_ids: the primary location, not every bus that loses supply.
"""
from collections import Counter, defaultdict

import lightgbm as lgb
import networkx as nx
import numpy as np
import pandas as pd

from src.topology.asset_mapping import all_bus_ids
from src.topology.ieee33 import feeder_graph

RESID = {"voltage_residual_high", "power_residual_high"}
GROUPS = {"resid": RESID, "drop": {"packet_drop_spike"}, "latency": {"latency_spike"},
          "replay": {"replay_suspected", "sequence_timestamp_anomaly"}, "step": {"voltage_step"},
          "unauth": {"unauth_command"}, "relay": {"protection_pickup", "protection_trip"},
          "noresp": {"command_without_response"}, "unexplained": {"state_change_without_command"},
          "command": {"command_issued"}, "dark": {"bus_deenergized"}, "lit": {"bus_reenergized"}}
BUSES = all_bus_ids()


class BusGeometry:
    def __init__(self, net):
        g = feeder_graph(net)
        self.hops = dict(nx.all_pairs_shortest_path_length(g))
        self.parent = {c: p for p, c in nx.bfs_edges(g, "BUS-1")}
        self.neighbours = {b: list(g.neighbors(b)) for b in g}


def bus_table(events, geo: BusGeometry) -> pd.DataFrame:
    """33 rows of location-free evidence for one window's events."""
    count, score = defaultdict(Counter), defaultdict(Counter)
    for e in events:
        if not e.bus_id:
            continue
        for name, types in GROUPS.items():
            if e.event_type in types:
                count[name][e.bus_id] += 1
                mag = (abs(e.observed_value - e.expected_value) if name == "step" else e.anomaly_score)
                score[name][e.bus_id] = max(score[name][e.bus_id], mag)
    dark = set(count["dark"])
    cols = {}
    for name in GROUPS:
        c = np.array([count[name][b] for b in BUSES], float)
        s = np.array([score[name][b] for b in BUSES], float)
        cols[f"{name}_count"], cols[f"{name}_score"] = c, s
        cols[f"{name}_share"] = c / c.sum() if c.sum() else c
        cols[f"{name}_rel_score"] = s / s.max() if s.max() else s
        cols[f"{name}_bus_total"] = np.full(len(BUSES), float((c > 0).sum()))
    for name in ("drop", "latency", "resid", "dark"):
        cols[f"{name}_neighbour_share"] = np.array([np.mean([count[name][n] > 0 for n in geo.neighbours[b]]) for b in BUSES])
    # First dark bus below the open breaker, and the live bus just above it.
    cols["dark_top"] = np.array([float(b in dark and geo.parent.get(b) not in dark) for b in BUSES])
    cols["above_dark"] = np.array([float(b not in dark and any(geo.parent.get(d) == b for d in dark)) for b in BUSES])
    return pd.DataFrame(cols, index=BUSES)


class BusLocalizer:
    def __init__(self, seed: int = 7):
        self.seed, self.model, self.threshold = seed, None, 0.5

    def fit(self, tables: list[pd.DataFrame], truths: list[set], val_tables, val_truths) -> "BusLocalizer":
        X = pd.concat(tables, ignore_index=True)
        y = np.concatenate([[b in t for b in BUSES] for t in truths]).astype(int)
        self.model = lgb.LGBMClassifier(n_estimators=200, num_leaves=15, learning_rate=0.05, min_child_samples=20,
                                        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=self.seed,
                                        deterministic=True, force_row_wise=True, n_jobs=4, verbose=-1).fit(X, y)
        P = self.scores(val_tables)
        grid = np.arange(0.1, 0.91, 0.05)
        self.threshold = float(grid[int(np.argmax([localization_metrics(P, val_truths, t)["f1"] for t in grid]))])
        return self

    def scores(self, tables: list[pd.DataFrame]) -> np.ndarray:
        if not tables:
            return np.zeros((0, len(BUSES)))
        return self.model.predict_proba(pd.concat(tables, ignore_index=True))[:, 1].reshape(len(tables), len(BUSES))


def localization_metrics(P: np.ndarray, truths: list[set], threshold: float, hops: dict | None = None,
                         missed: int = 0, missed_targets: int = 0) -> dict:
    """Micro F1 over buses, and hop distance from the top-ranked bus to the nearest true bus.

    The top bus always counts as predicted. Incidents without any alert (`missed`) add false negatives to the
    F1 but have no top bus, so the hop error covers alerted incidents only.
    """
    tp = fp = fn = 0
    errors = []
    for p, truth in zip(P, truths):
        top = int(np.argmax(p))
        pred = {BUSES[i] for i in np.flatnonzero(p >= threshold)} | {BUSES[top]}
        tp, fp, fn = tp + len(pred & truth), fp + len(pred - truth), fn + len(truth - pred)
        if hops:
            errors.append(min(hops[BUSES[top]][b] for b in truth))
    fn += missed_targets
    out = {"f1": 2 * tp / max(2 * tp + fp + fn, 1), "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
           "n": len(truths) + missed}
    if hops:
        e = np.array(errors, float)
        out.update(top1_exact=float((e == 0).mean()) if len(e) else float("nan"),
                   within_1_hop=float((e <= 1).mean()) if len(e) else float("nan"),
                   mean_hop_error=float(e.mean()) if len(e) else float("nan"))
    return out
