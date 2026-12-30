"""TEG-COR command line. Start with `python main.py demo`; `python main.py --help` lists every command."""
import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.simulation.scenario import load_config, run_scenario


def _v18(df, col="value"):
    s = df[(df.bus_id == "BUS-18") & (df.measurement == "vm_pu")].set_index("time")[col]
    return s.sort_index()


def simulate(config_path: str, out_dir: str, quiet: bool = False) -> None:
    cfg = load_config(config_path)
    res = run_scenario(cfg)
    run_dir = Path(out_dir) / cfg["experiment"]["name"] / f"seed_{cfg['experiment']['seed']}"
    (run_dir / "ground_truth").mkdir(parents=True, exist_ok=True)
    (run_dir / "observed").mkdir(parents=True, exist_ok=True)

    res.ground_truth.to_parquet(run_dir / "ground_truth" / "ground_truth.parquet", index=False)
    res.attack_truth.to_parquet(run_dir / "ground_truth" / "attack_truth.parquet", index=False)
    res.observed_telemetry.to_parquet(run_dir / "observed" / "observed_telemetry.parquet", index=False)
    res.packets.to_parquet(run_dir / "observed" / "packets.parquet", index=False)

    v_true, v_obs = _v18(res.ground_truth), _v18(res.observed_telemetry)
    a = cfg["attack"]
    t0, t1 = a["start_time_seconds"], a["start_time_seconds"] + a["duration_seconds"]
    in_win = (v_obs.index >= t0) & (v_obs.index < t1)
    i17 = res.ground_truth.query("branch_id == 'BRANCH-17' and measurement == 'i_ka' and time == 0").value.iloc[0]
    summary = {
        "baseline_V18_true_pu": round(float(v_true.iloc[0]), 4),
        "baseline_I_branch17_true_ka": round(float(i17), 5),
        "V18_obs_mean_outside_window": round(float(v_obs[~in_win].mean()), 4),
        "V18_obs_mean_inside_window": round(float(v_obs[in_win].mean()), 4),
        "attack_steps_active": int(res.attack_truth.attack_active.sum()),
        "observed_rows": len(res.observed_telemetry),
    }
    manifest = {
        "config": res.config,
        "summary": summary,
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("pandapower", "numpy", "pandas", "pyarrow")},
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    vmin = cfg["grid"]["voltage_limits_pu"]["min"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.axvspan(t0, t1, color="#d62728", alpha=0.08, label=f"FDI window [{t0:g}, {t1:g}) s")
    ax.plot(v_obs.index, v_obs.values, color="#d62728", lw=1, label="V18 observed (noise + FDI)")
    ax.plot(v_true.index, v_true.values, color="#1f77b4", lw=2, label="V18 true (pandapower)")
    ax.axhline(vmin, color="gray", ls="--", lw=1, label=f"undervoltage limit {vmin} p.u.")
    ax.set(xlabel="time (s)", ylabel="vm_pu", title=f"BUS-18 FDI, {a['intensity']} ({a['mode']}), seed {cfg['experiment']['seed']}")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(run_dir / "v18_true_vs_observed.png", dpi=130)
    plt.close(fig)

    if not quiet:
        print(json.dumps(summary, indent=2))
        print(f"Artifacts written to {run_dir.resolve()}")


def calibrate(config_path: str, det_path: str) -> None:
    from src.detection.pipeline import calibrate_physical, load_detector_config

    det = load_detector_config(det_path)
    result = calibrate_physical(load_config(config_path), det)
    out = Path(det["physical"]["threshold_file"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Threshold written to {out.resolve()}")


def detect(run_dir: str, det_path: str, out_root: str) -> None:
    """Run the detectors on a simulated run's observed/ folder only."""
    import pandas as pd
    from src.detection.pipeline import load_detector_config, load_threshold, run_detectors

    run = Path(run_dir)
    det = load_detector_config(det_path)
    tau = load_threshold(det)
    observed = pd.read_parquet(run / "observed" / "observed_telemetry.parquet")
    packets = pd.read_parquet(run / "observed" / "packets.parquet")
    res = run_detectors(observed, packets, det, tau, run_tag=f"{run.parent.name}/{run.name}")

    out = Path(out_root) / run.parent.name / run.name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "events.jsonl", "w", encoding="utf-8") as f:
        for e in res.events:
            f.write(e.model_dump_json() + "\n")
    res.residuals.to_parquet(out / "physical_residuals.parquet", index=False)
    res.cyber_features.to_parquet(out / "cyber_features.parquet", index=False)

    counts = pd.Series([f"{e.layer}:{e.event_type}:{e.bus_id or e.asset_id}" for e in res.events]).value_counts()
    phys = [e for e in res.events if e.layer == "physical"]
    summary = {
        "tau_r": round(tau, 3),
        "events_total": len(res.events),
        "events_by_layer_type_asset": counts.to_dict(),
        "first_physical_event_time": phys[0].event_time if phys else None,
        "last_physical_event_time": phys[-1].event_time if phys else None,
        "min_physical_confidence": round(min(e.confidence for e in phys), 6) if phys else None,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    s = res.residuals
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    a1.plot(s.time, s.max_abs_rn, lw=1, color="#1f77b4", label="max |r_N| (any measurement)")
    a1.axhline(tau, color="#d62728", ls="--", lw=1, label=f"tau_r = {tau:.2f}")
    for e in phys:
        a1.axvline(e.event_time, color="#d62728", alpha=0.15, lw=2)
    a1.set(ylabel="|r_N|", title="Physical detector: largest normalized residual per step")
    a1.legend(fontsize=8, loc="upper right")
    a2.plot(s.time, s.J, lw=1, color="#2ca02c", label="J_t")
    a2.axhline(float(s.dof.median()), color="gray", ls=":", lw=1, label=f"dof k = {int(s.dof.median())}")
    a2.set(xlabel="time (s)", ylabel="J_t", yscale="log")
    a2.legend(fontsize=8, loc="upper right")
    for a in (a1, a2):
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "physical_residuals.png", dpi=130)

    print(json.dumps(summary, indent=2))
    print(f"Events written to {out.resolve()}")


def graph(events_dir: str, corr_path: str, out_root: str) -> None:
    """Replay a run's events in arrival order into the temporal event graph."""
    import networkx as nx
    import pandas as pd
    from src.graph.event_schema import Event
    from src.graph.graph_builder import TemporalEventGraph, load_correlation_config
    from src.graph.graph_features import evidence_paths, graph_features, incident_subgraph
    from src.topology.asset_mapping import DeviceMap
    from src.topology.ieee33 import load_network

    src = Path(events_dir)
    events = [Event.model_validate_json(line) for line in
              (src / "events.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    events.sort(key=lambda e: (e.arrival_time, e.event_time))
    cfg = load_correlation_config(corr_path)
    net = load_network()
    g = TemporalEventGraph(net, DeviceMap(net), cfg)

    residuals = pd.read_parquet(src / "physical_residuals.parquet")
    times = residuals.time.to_numpy()
    step = float(times[1] - times[0]) if len(times) > 1 else 1.0
    timeline, i = [], 0
    for t in times:
        while i < len(events) and events[i].arrival_time <= t + step:
            g.add_event(events[i])
            i += 1
        g.prune(t)
        timeline.append(graph_features(g, float(t)))
    tl = pd.DataFrame(timeline)

    out = Path(out_root) / src.parent.name / src.name
    out.mkdir(parents=True, exist_ok=True)
    tl.to_parquet(out / "graph_timeline.parquet", index=False)
    summary = {"events_replayed": len(events), "unmapped_anchors": len(g.G.graph["unmapped"])}
    if tl.graph_lcc_size.max() > 0:
        best = tl.sort_values(["graph_lcc_size", "graph_S_G", "time"], ascending=False).iloc[0]
        t_best = float(best.time)
        paths = evidence_paths(g, t_best)
        sub = incident_subgraph(g, t_best)
        (out / "incident_subgraph.json").write_text(
            json.dumps(nx.node_link_data(sub, edges="edges"), indent=1, default=str), encoding="utf-8")
        (out / "evidence_paths.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
        summary.update({"snapshot_time": t_best,
                        "features_at_snapshot": {k: (int(v) if float(v).is_integer() else round(float(v), 4))
                                                 for k, v in best.items() if k != "time"},
                        "evidence_paths": paths})
        _draw_incident(sub, out / "incident_subgraph.png", f"Incident subgraph at t = {t_best:g} s")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(tl.time, tl.graph_S_G, color="#9467bd", lw=1.5, label="S_G (strongest component in window)")
    ax.plot(tl.time, tl.graph_lcc_size / max(tl.graph_lcc_size.max(), 1), color="gray", lw=1, ls=":",
            label="largest component size (scaled)")
    ax.set(xlabel="time (s)", ylabel="score", ylim=(-0.02, 1.05), title="Graph correlation score over time")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "graph_timeline.png", dpi=130)
    print(json.dumps(summary, indent=2))
    print(f"Graph artifacts written to {out.resolve()}")


def _draw_incident(sub, path: Path, title: str) -> None:
    import networkx as nx

    colors = {"PHYSICAL_EVENT": "#d62728", "CONTROL_EVENT": "#ff7f0e", "CYBER_EVENT": "#1f77b4",
              "BUS": "#2ca02c", "BRANCH": "#8c564b", "IED": "#7f7f7f", "RTU": "#bcbd22", "CONTROLLER": "#17becf"}
    events = [n for n, a in sub.nodes(data=True) if a["kind"] == "event"]
    pos = nx.spring_layout(sub.to_undirected(), seed=0, k=1.2 / max(len(sub), 1) ** 0.5)
    fig, ax = plt.subplots(figsize=(10, 7))
    for u, v, k in sub.edges(keys=True):
        style = "solid" if k in ("PRECEDES", "CONFLICTS_WITH", "CORRELATES_WITH") else "dotted"
        nx.draw_networkx_edges(sub, pos, edgelist=[(u, v)], ax=ax, style=style, alpha=0.5, arrows=True,
                               arrowsize=8, edge_color="#d62728" if k == "CONFLICTS_WITH" else "#555")
    for t, col in colors.items():
        ns = [n for n, a in sub.nodes(data=True) if a["node_type"] == t]
        if ns:
            nx.draw_networkx_nodes(sub, pos, nodelist=ns, node_color=col, ax=ax, label=t,
                                   node_size=60 if t == "PHYSICAL_EVENT" else 260)
    labels = {n: n for n, a in sub.nodes(data=True) if a["kind"] == "asset"}
    labels.update({n: sub.nodes[n]["event_type"] for n in events if sub.nodes[n]["layer"] != "physical"})
    nx.draw_networkx_labels(sub, pos, labels=labels, font_size=8, ax=ax)
    ax.set_title(title + f"  ({len(events)} event nodes; solid = event-event edges, dotted = anchors)")
    ax.legend(fontsize=8, loc="lower left", scatterpoints=1)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def train_cmd(batch: str, workers: int, rebuild: bool) -> None:
    """Features -> train -> calibrate. Prints validation results only; the test split stays untouched."""
    import pandas as pd
    from src.training.feature_builder import build_features, load_model_config
    from src.training.train_stacker import train

    cfg = load_model_config()
    path = Path("data/processed") / batch / "incidents.parquet"
    inc = pd.read_parquet(path) if path.exists() and not rebuild else build_features(batch, cfg, workers)
    print(inc.groupby(["split", "role"]).size().unstack(fill_value=0).to_string())
    model = train(inc, cfg, f"models/{batch}")
    keep = ("T_binary", "T_multi", "binary_coefficients", "validation")
    print(json.dumps({"params": model.report["lightgbm"]["params"], "oof_log_loss": model.report["lightgbm"]["oof_log_loss"],
                      **{k: model.report[k] for k in keep}}, indent=2))


def evaluate_cmd(batch: str) -> None:
    """Score the test split and write metrics, predictions, SHAP summary and incident reports."""
    import joblib
    import pandas as pd
    from src.correlation.hybrid_fusion import HybridModel
    from src.detection.pipeline import _static
    from src.graph.graph_builder import load_correlation_config
    from src.incident.incident_report import build_reports
    from src.training.train_stacker import shap_summary, test

    inc = pd.read_parquet(Path("data/processed") / batch / "incidents.parquet")
    model = HybridModel.load(f"models/{batch}/hybrid_model.joblib")
    d, rep = test(inc, model, model.cfg)
    out = Path("data/results") / batch
    out.mkdir(parents=True, exist_ok=True)
    d.to_parquet(out / "test_predictions.parquet", index=False)
    (out / "test_metrics.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    s = shap_summary(model, d[d.role != "missed"])
    s.to_csv(out / "shap_summary.csv")
    net, dmap = _static()
    alerts = d[(d.role != "missed") & (d.pred_class != "BENIGN")]
    loc_path = Path(f"models/{batch}/localizer.joblib")      # written by the benchmark command
    localizer = joblib.load(loc_path) if loc_path.exists() else None
    with open(out / "incident_reports.jsonl", "w", encoding="utf-8") as f:
        for r in build_reports(alerts, model, Path("data/events") / batch, net, dmap, load_correlation_config(), localizer):
            f.write(json.dumps(r) + "\n")
    print(json.dumps(rep, indent=2))
    print(s.head(12).round(3).to_string())
    print(f"Results written to {out.resolve()}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="teg-cor")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate", help="Run one scenario and write separated data streams")
    s.add_argument("--config", default="config/attack_config.yaml")
    s.add_argument("--out", default="data/simulated")
    c = sub.add_parser("calibrate", help="Calibrate the physical residual threshold on benign runs")
    c.add_argument("--config", default="config/attack_config.yaml")
    c.add_argument("--detector-config", default="config/detector_config.yaml")
    d = sub.add_parser("detect", help="Run the layer detectors on a simulated run's observed data")
    d.add_argument("--run", default="data/simulated/teg_cor_fdi_bus18_pilot/seed_42")
    d.add_argument("--detector-config", default="config/detector_config.yaml")
    d.add_argument("--out", default="data/events")
    gr = sub.add_parser("graph", help="Build the temporal event graph from a run's events")
    gr.add_argument("--events", default="data/events/teg_cor_fdi_bus18_pilot/seed_42")
    gr.add_argument("--correlation-config", default="config/correlation_config.yaml")
    gr.add_argument("--out", default="data/graphs")
    ge = sub.add_parser("generate", help="Generate a labeled batch across the five dataset families")
    ge.add_argument("--dataset-config", default="config/dataset_config.yaml")
    ge.add_argument("--name", default="pilot_small")
    ge.add_argument("--scale", type=float, default=0.02, help="fraction of the pilot quotas (1.0 = ~1,200 runs)")
    ge.add_argument("--workers", type=int, default=6)
    tr = sub.add_parser("train", help="Build features and train the calibrated hybrid model (validation results only)")
    tr.add_argument("--batch", default="pilot_full")
    tr.add_argument("--workers", type=int, default=6)
    tr.add_argument("--rebuild-features", action="store_true")
    ev = sub.add_parser("evaluate", help="Score the trained model on the held-out test split")
    ev.add_argument("--batch", default="pilot_full")
    be = sub.add_parser("benchmark", help="Run the M8 evaluation: baselines, ablations and experiments E1-E9")
    be.add_argument("--batch", default="challenge_full")
    be.add_argument("--workers", type=int, default=6)
    da = sub.add_parser("dashboard", help="Open the Streamlit dashboard on this computer")
    da.add_argument("--port", type=int, default=8501)
    de = sub.add_parser("demo", help="Simulate one run per incident type and classify it with the trained model")
    de.add_argument("--model", default="challenge_full")
    e10 = sub.add_parser("stealthy-fdi", help="Run experiment E10: stealthy FDI and the authenticated-meter defence")
    e10.add_argument("--workers", type=int, default=6)
    e10.add_argument("--buses", type=int, default=32, help="Number of load buses to attack in E10.1")
    e10.add_argument("--placements", type=int, default=8, help="Random authenticated-meter placements per fraction")
    ge = sub.add_parser("generalize", help="Classify IEEE 69-bus incidents with the frozen 33-bus model (no retraining)")
    ge.add_argument("--workers", type=int, default=6)
    ge.add_argument("--repeats", type=int, default=3, help="Random seeds per scenario")
    aw = sub.add_parser("aware-attacker", help="Run E10.3: an adaptive attacker that avoids the authenticated meters")
    aw.add_argument("--placements", type=int, default=8, help="Random authenticated-meter placements per fraction")
    nn = sub.add_parser("nn-baseline", help="Compare a neural network vs LightGBM on the same features")
    nn.add_argument("--batch", default="challenge_full")
    args = ap.parse_args()
    if args.cmd == "demo":
        from src.demo import run_demo
        run_demo(args.model)
        return
    if args.cmd == "stealthy-fdi":
        import json
        from src.evaluation.stealthy_fdi import run_e10
        print(json.dumps(run_e10(args.workers, args.buses, args.placements), indent=2))
        return
    if args.cmd == "generalize":
        import json
        from src.evaluation.generalization import run_generalization
        print(json.dumps(run_generalization(args.workers, args.repeats), indent=2))
        return
    if args.cmd == "aware-attacker":
        import json
        from src.evaluation.stealthy_fdi import run_aware_attacker
        print(json.dumps(run_aware_attacker(args.placements), indent=2))
        return
    if args.cmd == "nn-baseline":
        import json
        from src.evaluation.nn_baseline import run_nn_baseline
        print(json.dumps(run_nn_baseline(args.batch), indent=2))
        return
    if args.cmd == "dashboard":
        import subprocess
        import sys
        raise SystemExit(subprocess.call([sys.executable, "-m", "streamlit", "run", "src/dashboard/app.py",
                                          "--server.port", str(args.port)]))
    if args.cmd == "benchmark":
        from src.evaluation.benchmark import run_benchmark
        run_benchmark(args.batch, args.workers)
        return
    if args.cmd == "train":
        train_cmd(args.batch, args.workers, args.rebuild_features)
        return
    if args.cmd == "evaluate":
        evaluate_cmd(args.batch)
        return
    if args.cmd == "generate":
        from src.simulation.scenario import load_config as _load
        from src.training.dataset_builder import generate as _generate
        labels = _generate(_load(args.dataset_config), args.name, args.scale, workers=args.workers)
        print(labels.groupby(["family", "subtype", "incident_class"]).size().to_string())
        print(labels.groupby(["split", "incident_class"]).size().unstack(fill_value=0).to_string())
        return
    if args.cmd == "graph":
        graph(args.events, args.correlation_config, args.out)
        return
    if args.cmd == "simulate":
        simulate(args.config, args.out)
    elif args.cmd == "calibrate":
        calibrate(args.config, args.detector_config)
    elif args.cmd == "detect":
        detect(args.run, args.detector_config, args.out)


if __name__ == "__main__":
    main()
