"""Runs the whole M8 evaluation and writes its tables to data/results/<batch>/m8/."""
import json
from pathlib import Path

import pandas as pd

from src.correlation.hybrid_fusion import HybridModel
from src.correlation.localizer import BusGeometry
from src.detection.pipeline import _static
from src.evaluation import ablation as ab
from src.evaluation.robustness import profile, run_robustness
from src.graph.graph_builder import load_correlation_config


def run_benchmark(batch: str, workers: int = 6, log=print) -> dict:
    proc, events = Path("data/processed") / batch, Path("data/events") / batch
    out = Path("data/results") / batch / "m8"
    out.mkdir(parents=True, exist_ok=True)
    labels, inc = pd.read_parquet(proc / "labels.parquet"), pd.read_parquet(proc / "incidents.parquet")
    model = HybridModel.load(f"models/{batch}/hybrid_model.joblib")
    cfg, corr = model.cfg, load_correlation_config()
    net, dmap = _static()
    geo = BusGeometry(net)
    R: dict = {"batch": batch, "seeds": list(ab.SEEDS)}

    def save(name, value):
        R[name] = value
        (out / "results.json").write_text(json.dumps(R, indent=2, default=float), encoding="utf-8")
        log(f"--- {name} done")

    inc = ab.add_timestamp_features(inc, events, corr["temporal_decay_tau_seconds"])

    # E8, baselines and E1-E4
    res = ab.run_variants(inc, labels, cfg, log=log)
    preds = {"A1": ab.rules_only(inc), **{k: v["pred"] for k, v in res.items()}}
    ab.summarize({k: v for k, v in preds.items() if k != "A1"}).to_csv(out / "variants.csv")
    save("variants", {"params": {k: v["params"] for k, v in res.items()}, "n_features": {k: v["features"] for k, v in res.items()},
                      "summary": ab.summarize({k: v for k, v in preds.items() if k != "A1"}).to_dict("index"),
                      "vs_A7": ab.bootstrap(preds), "graph_only": ab.graph_threshold(inc)})
    pd.concat([d.assign(variant=k) for k, d in preds.items()])[
        ["variant", "seed", "run_id", "subtype", "role", "y_class", "pred_class", "P_incident"]].to_parquet(out / "predictions.parquet")
    save("incidents", ab.incident_experiments(preds["A7"], labels))
    save("E2_grouping", ab.grouping(inc, events, net, dmap, corr))

    # localization and E6
    ld = ab.localization_data(inc, labels, events, geo)
    tr, va, te = (ld[ld.split == s] for s in ("train", "validation", "test"))
    locs = [ab.fit_localizer(tr, va, s) for s in ab.SEEDS]
    scores = pd.DataFrame([ab.score_localizer(m, te, geo) for m in locs])
    save("localization", {"mean": scores.mean().to_dict(), "sd": scores.std(ddof=1).to_dict(), "threshold": locs[0].threshold,
                          "by_subtype": {s: ab.score_localizer(locs[0], g, geo) for s, g in te.groupby("subtype")}})
    import joblib
    joblib.dump(locs[0], f"models/{batch}/localizer.joblib")
    save("E6", ab.unseen_buses(inc, ld, cfg, res["A7"]["params"], geo, log))

    save("E9", profile(batch, inc, labels, model, locs[0]))
    rb = run_robustness(batch, labels, model, locs[0], cfg, workers, log)
    rb.to_csv(out / "robustness.csv")
    save("E5_E7", rb.to_dict("index"))
    return R
