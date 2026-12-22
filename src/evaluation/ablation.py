"""M8 benchmark: baselines (spec 12.2), ablations A1-A7 (12.4) and experiments E1-E4, E6, E8 (12.1).

Every variant goes through the same pipeline (LightGBM -> stacker -> calibration), the same split and the
same seeds; only its inputs differ. Hyperparameters are tuned per variant on the training split.
"""
import copy
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.correlation.hybrid_fusion import HybridModel
from src.correlation.localizer import BUSES, BusGeometry, BusLocalizer, bus_table, localization_metrics
from src.correlation.rule_engine import CLASSES
from src.correlation.temporal_correlator import Window, window_events
from src.evaluation.metrics import add_misses, evaluate
from src.incident.incident_report import load_events
from src.training.feature_builder import feature_columns
from src.training.train_stacker import split_table

SEEDS = (0, 1, 2, 3, 4)
CYBER, CONTROL, PHYS, RULES, GRAPH, TS = "cyber_", "ctrl_", "phys_", ("rule_", "S_R"), "graph_", "tsg_"
GRAPH_DERIVED = {"ctrl_unexplained_bus_count"}       # counts no_command_issued nodes, which only the graph makes

# name -> (feature layers, uses rules, correlation input: "graph", "time" or None, description)
VARIANTS = {
    "A2": ((PHYS,), True, None, "Rules + physical"),
    "A3": ((CYBER,), True, None, "Rules + cyber"),
    "A4": ((), True, "graph", "Rules + event graph"),
    "A5": ((CYBER, CONTROL, PHYS), True, None, "Rules + LightGBM, no graph"),
    "A6": ((CYBER, CONTROL, PHYS), True, "graph", "Full, without fault/attack look-alikes in training"),
    "A7": ((CYBER, CONTROL, PHYS), True, "graph", "Full TEG-COR"),
    "B-cyber": ((CYBER,), False, None, "Cyber-only classifier"),
    "B-physical": ((PHYS,), False, None, "Physical-only classifier"),
    "B-time": ((CYBER, CONTROL, PHYS), True, "time", "Timestamp-only fusion"),
    "B-nograph": ((CYBER, CONTROL, PHYS), False, None, "LightGBM on layer features only"),
}


# ---------- inputs ----------

def timestamp_features(events, tau: float) -> dict:
    """Correlation from time proximity alone: every pair of events in the window is linked."""
    t = np.array([e.event_time for e in events], float)
    q = np.array([e.confidence for e in events], float)
    W = np.triu(np.exp(-np.abs(t[:, None] - t[None]) / tau) * q[:, None] * q[None], 1) if len(t) else np.zeros((1, 1))
    total = float(W.sum())
    return {"tsg_nodes": len(t), "tsg_edges": len(t) * (len(t) - 1) // 2, "tsg_weight_sum": total,
            "tsg_weight_max": float(W.max()), "tsg_layers": len({e.layer for e in events}), "tsg_S": 1 - np.exp(-total)}


def window_of(r) -> Window:
    return Window(r.window_start, r.trigger_time, r.window_end, bool(r.triggered))


def add_timestamp_features(inc: pd.DataFrame, events_dir: Path, tau: float) -> pd.DataFrame:
    rows, cache = [], (None, None)
    for r in inc.itertuples():
        if cache[0] != r.run_id:
            cache = (r.run_id, load_events(events_dir / f"{r.run_id}.jsonl"))
        rows.append(timestamp_features(window_events(cache[1], window_of(r)), tau))
    return pd.concat([inc.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def prepare(table: pd.DataFrame, variant: str) -> tuple[pd.DataFrame, list[str]]:
    """Features of the variant. Stacker inputs it may not use are set to 0.5, i.e. a logit of exactly 0."""
    layers, rules, corr, _ = VARIANTS[variant]
    prefixes = layers + (RULES if rules else ()) + ((GRAPH,) if corr == "graph" else (TS,) if corr == "time" else ())
    cols = [c for c in feature_columns(table) if c.startswith(prefixes) and (corr == "graph" or c not in GRAPH_DERIVED)]
    if corr == "graph" and CONTROL not in layers:
        cols += sorted(GRAPH_DERIVED)
    t = table.copy()
    if not rules:
        t[["S_R"] + [f"S_R_{c}" for c in CLASSES]] = 0.5
    if corr != "graph":
        t["graph_S_G"] = t.tsg_S if corr == "time" else 0.5
    return t, cols


def lookalike_runs(labels: pd.DataFrame) -> set:
    """Runs built so that faults and attacks resemble each other (what ablation A6 trains without): injected
    trips that pose as the relay, and genuine faults whose trip report never arrived."""
    out = set()
    for r in labels.itertuples():
        if any(a.get("forge_relay") or a.get("report_trip") is False for a in json.loads(r.actions)):
            out.add(r.run_id)
    return out


# ---------- model variants ----------

def _fit_variant(job: tuple) -> dict:
    """Tune once, then refit and score the test split for every seed. Runs in a worker process."""
    name, inc, cfg, drop = job
    table, cols = prepare(inc, name)
    tr, va = split_table(table, "train", True), split_table(table, "validation", True)
    if name == "A6":
        tr = tr[~tr.run_id.isin(drop)].reset_index(drop=True)
    te = split_table(table, "test", False)
    first = HybridModel.fit(tr, va, cols, cfg, fit_attack=False)
    best = first.report["lightgbm"]["params"]
    fixed = copy.deepcopy(cfg)
    fixed["lightgbm"]["grid"] = {k: [best[k]] for k in cfg["lightgbm"]["grid"]}
    preds = []
    for s in SEEDS:
        fixed["seed"] = s
        m = HybridModel.fit(tr, va, cols, fixed, fit_attack=(name == "A7"))
        preds.append(add_misses(te, m.predict(te)).assign(seed=s))
    return {"name": name, "features": len(cols), "params": {k: best[k] for k in cfg["lightgbm"]["grid"]},
            "pred": pd.concat(preds, ignore_index=True)}


def run_variants(inc: pd.DataFrame, labels: pd.DataFrame, cfg: dict, workers: int = 4, log=print) -> dict:
    drop = lookalike_runs(labels)
    os.environ["OMP_NUM_THREADS"] = "3"
    out = {}
    with ProcessPoolExecutor(workers) as pool:
        for r in pool.map(_fit_variant, [(n, inc, cfg, drop) for n in VARIANTS]):
            out[r["name"]] = r
            log(f"{r['name']:11s} features {r['features']:3d}  mean accuracy {(r['pred'].pred_class == r['pred'].y_class).mean():.3f}")
    return out


def rules_only(inc: pd.DataFrame) -> pd.DataFrame:
    """A1: the class with the highest fixed rule score. Not probabilistic, so it has no Brier score."""
    te = split_table(inc, "test", False)
    S = te[[f"S_R_{c}" for c in CLASSES]].to_numpy()
    pred = np.array(CLASSES)[S.argmax(1)]
    pred[(te.role == "missed").to_numpy()] = "BENIGN"
    return te.assign(pred_class=pred, P_incident=np.where(pred == "BENIGN", 0.0, 1.0), seed=0)


def graph_threshold(inc: pd.DataFrame) -> dict:
    """Graph-only baseline: incident if S_G exceeds the threshold with the best training F1 (binary only)."""
    tr, te = split_table(inc, "train", True), split_table(inc, "test", False)
    y = (tr.y_class != "BENIGN").to_numpy()
    grid = np.linspace(0.01, 0.999, 200)

    def f1(y, p):
        return 2 * (y & p).sum() / max(y.sum() + p.sum(), 1)
    thr = float(grid[int(np.argmax([f1(y, tr.graph_S_G.to_numpy() >= g) for g in grid]))])
    yt = (te.y_class != "BENIGN").to_numpy()
    p = (te.graph_S_G >= thr).to_numpy() & (te.role != "missed").to_numpy()
    return {"threshold": thr, "incident_f1": float(f1(yt, p)), "incident_recall": float(p[yt].mean()),
            "benign_false_alarm_rate": float(p[~yt].mean())}


# ---------- statistics ----------

def _codes(s) -> np.ndarray:
    return pd.Categorical(s, categories=CLASSES).codes.astype(int)


def macro_f1_weighted(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    C = np.bincount(y * 4 + p, weights=w, minlength=16).reshape(4, 4)
    tp = np.diag(C)
    return float(np.mean(2 * tp / np.maximum(C.sum(0) + C.sum(1), 1e-12)))


def bootstrap(preds: dict[str, pd.DataFrame], samples: int = 2000, seed: int = 0, ref: str = "A7") -> dict:
    """Seed-averaged macro-F1 with 95% intervals over runs, and each variant's paired difference to `ref`."""
    first = next(iter(preds.values()))
    base = first[first.seed == first.seed.iloc[0]]
    run_idx, runs = pd.factorize(base.run_id)
    y = _codes(base.y_class)
    P = {}
    for k, d in preds.items():
        P[k] = [_codes(g.pred_class) for _, g in d.groupby("seed")]
        assert all((g.run_id.to_numpy() == base.run_id.to_numpy()).all() for _, g in d.groupby("seed"))
    rng = np.random.default_rng(seed)
    point = {k: np.mean([macro_f1_weighted(y, p, np.ones(len(y))) for p in v]) for k, v in P.items()}
    boot = {k: np.zeros(samples) for k in P}
    for b in range(samples):
        w = np.bincount(rng.integers(0, len(runs), len(runs)), minlength=len(runs))[run_idx].astype(float)
        for k, v in P.items():
            boot[k][b] = np.mean([macro_f1_weighted(y, p, w) for p in v])
    q = lambda a: [float(x) for x in np.quantile(a, [0.025, 0.975])]
    return {k: {"macro_f1": float(point[k]), "ci95": q(boot[k]), "diff_to_ref": float(point[k] - point[ref]),
                "diff_ci95": q(boot[k] - boot[ref])} for k in P}


# ---------- E1-E4 ----------

def incident_experiments(pred: pd.DataFrame, labels: pd.DataFrame) -> dict:
    """E1 attacks, E2 (classification part), E3 fault vs attack, E4 false alarms; averaged over seeds."""
    d = pred.merge(labels[["run_id", "onset_time"]], on="run_id")
    d["hit"] = d.pred_class == d.y_class
    d["alarm"] = d.pred_class != "BENIGN"
    inc = d[d.role.isin(["incident", "missed"])].copy()
    inc["latency"] = np.where(inc.role == "missed", np.nan, np.maximum(inc.trigger_time - inc.onset_time, 0.0))
    inc["attack_hit"] = inc.pred_attack == inc.y_attack

    def table(x):
        g = x.groupby("subtype")
        one = x[x.seed == x.seed.iloc[0]].groupby("subtype")
        return pd.DataFrame({"n": one.size(), "detected": g.alarm.mean(), "class_correct": g.hit.mean(),
                             "attack_type_correct": g.attack_hit.mean(), "median_alert_delay_s": one.latency.median(),
                             "p90_alert_delay_s": one.latency.quantile(0.9)}).round(4)
    single = inc.subtype.isin(["FDI", "DOS", "REPLAY", "CONTROL_INJECTION"])
    multi = inc.subtype.isin(["CI_FDI", "CI_REPLAY", "FAULT_DOS", "MULTI_FDI"])
    f = inc[inc.y_class == "PHYSICAL_FAULT"]
    a = inc[inc.y_class.isin(["CYBER_ATTACK", "MIXED_CYBER_PHYSICAL"])]
    ben = d[d.family.isin(["normal", "benign_disturbance"])]
    n_seeds, hours = d.seed.nunique(), labels[labels.split == "test"].groupby("family").size() * 180 / 3600
    fa = ben[ben.alarm].groupby("subtype").size() / n_seeds
    bh = labels[(labels.split == "test") & labels.incident_class.eq("BENIGN")].groupby("subtype").size() * 180 / 3600
    return {"E1": table(inc[single]).to_dict("index"), "E2_classification": table(inc[multi]).to_dict("index"),
            "E3": {"faults": len(f) // n_seeds, "attacks": len(a) // n_seeds,
                   "fault_called_fault": float(f.hit.mean()),
                   "fault_called_attack": float(f.pred_class.isin(["CYBER_ATTACK", "MIXED_CYBER_PHYSICAL"]).mean()),
                   "attack_called_fault": float((a.pred_class == "PHYSICAL_FAULT").mean())},
            "E4": {"hours": float(hours.reindex(["normal", "benign_disturbance"]).sum()),
                   "false_alarms_per_hour": float(fa.sum() / bh.sum()),
                   "by_subtype": {k: {"hours": float(bh[k]), "false_alarms_per_hour": float(fa.get(k, 0) / bh[k])} for k in bh.index}}}


# ---------- E2 grouping ----------

def grouping(inc: pd.DataFrame, events_dir: Path, net, dmap, corr_cfg: dict) -> dict:
    """E2: do the graph's links collect the incident's events and leave unrelated ones out?

    Graph grouping = strongest connected component. Time-only grouping = every event in the window. Both are
    compared with the evaluation-only event_role labels. Voltage steps are left out: the role labels cannot say
    whether a step came from the incident or from a background load change.
    """
    from src.graph.graph_builder import build_graph
    from src.graph.graph_features import components, event_subgraph, s_g
    sel = inc[(inc.split == "test") & (inc.role == "incident") & (inc.family == "coordinated")]
    counts = {"graph": np.zeros(3), "time": np.zeros(3)}
    whole = layers = 0
    for r in sel.itertuples():
        path = events_dir / f"{r.run_id}.jsonl"
        role = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            role[d["event_id"]] = d["event_role"]
        ev = window_events(load_events(path), window_of(r))
        scored = {e.event_id for e in ev if e.event_type != "voltage_step"}
        truth = {i for i in scored if role[i] in ("PRIMARY_ATTACK_EVENT", "SECONDARY_SYMPTOM")}
        H = event_subgraph(build_graph(ev, net, dmap, corr_cfg), r.window_end, r.window_end - r.window_start)
        comps = components(H)
        comp = max(comps, key=lambda c: s_g(H, c)) if comps else set()
        for k, got in (("graph", comp & scored), ("time", scored)):
            counts[k] += [len(got & truth), len(got - truth), len(truth - got)]
        whole += truth <= comp
        layers += len({H.nodes[n]["layer"] for n in comp}) >= 2
    out = {"incidents": len(sel), "all_events_in_one_component": whole / max(len(sel), 1),
           "component_spans_layers": layers / max(len(sel), 1)}
    for k, (tp, fp, fn) in counts.items():
        out[k] = {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "f1": 2 * tp / max(2 * tp + fp + fn, 1)}
    return out


# ---------- localization and E6 ----------

def localization_data(inc: pd.DataFrame, labels: pd.DataFrame, events_dir: Path, geo: BusGeometry) -> pd.DataFrame:
    truth = {r.run_id: set(r.affected_bus_ids) for r in labels.itertuples()}
    sel = inc[inc.role.isin(["incident", "missed"])].reset_index(drop=True)
    tabs = [bus_table(window_events(load_events(events_dir / f"{r.run_id}.jsonl"), window_of(r)), geo)
            if r.role == "incident" else None for r in sel.itertuples()]
    return sel.assign(bus_table=tabs, truth=[truth[r] for r in sel.run_id])


def score_localizer(loc: BusLocalizer, d: pd.DataFrame, geo: BusGeometry) -> dict:
    a, m = d[d.role == "incident"], d[d.role == "missed"]
    return localization_metrics(loc.scores(list(a.bus_table)), list(a.truth), loc.threshold, geo.hops, len(m),
                                sum(map(len, m.truth)))


def fit_localizer(tr: pd.DataFrame, va: pd.DataFrame, seed: int) -> BusLocalizer:
    tr, va = tr[tr.role == "incident"], va[va.role == "incident"]
    return BusLocalizer(seed).fit(list(tr.bus_table), list(tr.truth), list(va.bus_table), list(va.truth))


def unseen_buses(inc: pd.DataFrame, loc_data: pd.DataFrame, cfg: dict, best: dict, geo, log=print) -> dict:
    """E6: score runs whose target buses never appear as a target in training.

    Buses are split into 5 groups, plus BUS-18 on its own. Each is held out in turn. The same runs are also
    scored by models trained with those buses included (ordinary 5-fold CV over runs) as the reference.
    """
    truth = dict(zip(loc_data.run_id, loc_data.truth))
    fixed = copy.deepcopy(cfg)
    fixed["lightgbm"]["grid"] = {k: [best[k]] for k in cfg["lightgbm"]["grid"]}
    table, cols = prepare(inc, "A7")
    table = table[table.role.isin(["incident", "benign", "missed"])].reset_index(drop=True)
    ids = np.array(sorted(table.run_id.unique()))
    rng = np.random.default_rng(0)
    order = rng.permutation([b for b in BUSES if b != "BUS-1"])
    folds = {f"group {i + 1}": set(g) for i, g in enumerate(np.array_split(order, 5))} | {"BUS-18": {"BUS-18"}}
    cv = dict(zip(rng.permutation(ids), np.arange(len(ids)) % 5))

    def score(test_runs: set, pool: set) -> tuple[pd.DataFrame, dict]:
        pool = np.array(sorted(pool))
        val = set(np.random.default_rng(1).choice(pool, len(pool) // 6, replace=False))
        fit = table[table.run_id.isin(pool) & (table.role != "missed")]
        m = HybridModel.fit(fit[~fit.run_id.isin(val)].reset_index(drop=True), fit[fit.run_id.isin(val)].reset_index(drop=True),
                            cols, fixed, fit_attack=False)
        te = table[table.run_id.isin(test_runs) & table.role.isin(["incident", "missed"])].reset_index(drop=True)
        ld = loc_data[loc_data.run_id.isin(pool)]
        loc = fit_localizer(ld[~ld.run_id.isin(val)], ld[ld.run_id.isin(val)], 0)
        return add_misses(te, m.predict(te)), score_localizer(loc, loc_data[loc_data.run_id.isin(test_runs)], geo)

    out = {}
    for name, held in folds.items():
        test_runs = {r for r, t in truth.items() if t & held}
        d, loc = score(test_runs, set(ids) - test_runs)
        seen_d, seen_l, n = [], [], []
        for k in range(5):
            part = {r for r in test_runs if cv[r] == k}
            if part:
                x, l = score(part, {r for r in ids if cv[r] != k})
                seen_d.append(x)
                seen_l.append(l)
                n.append(len(part))
        avg = {k: float(np.average([l[k] for l in seen_l], weights=n)) for k in ("f1", "top1_exact", "mean_hop_error")}
        s = pd.concat(seen_d)
        out[name] = {"runs": len(test_runs), "unseen": {"class_accuracy": float((d.pred_class == d.y_class).mean()),
                                                         **{k: loc[k] for k in avg}},
                     "seen": {"class_accuracy": float((s.pred_class == s.y_class).mean()), **avg}}
        log(f"E6 {name}: {out[name]}")
    return out


def summarize(preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Mean and standard deviation over seeds of the headline metrics."""
    rows = []
    for k, d in preds.items():
        m = pd.DataFrame([evaluate(g) for _, g in d.groupby("seed")])
        keep = ["accuracy", "macro_f1", "incident_recall", "benign_false_alarm_rate", "pr_auc", "brier_binary", "brier_multi", "ece"]
        rows.append({"variant": k, **{c: m[c].mean() for c in keep}, **{f"{c}_sd": m[c].std(ddof=1) for c in keep}})
    return pd.DataFrame(rows).set_index("variant")
