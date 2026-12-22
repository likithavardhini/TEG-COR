"""M9: analysis of a recorded run, exports, figures and the dashboard app itself."""
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.correlation.localizer import BUSES
from src.dashboard import figures as F
from src.detection.pipeline import _static
from src.incident.analyzer import analyze_run, electrical_impact, load_models
from src.incident.export import CSV_COLUMNS, impact_lines, to_csv, to_json, to_pdf

BATCH = "challenge_full"
SIM = Path("data/simulated") / BATCH
LIMITS = {"min": 0.95, "max": 1.05}
needs_model = pytest.mark.skipif(not (Path("models") / BATCH / "localizer.joblib").exists() or not SIM.is_dir(),
                                 reason="needs the trained challenge_full model and its runs")


def subtype_run(subtype: str) -> str:
    lab = pd.read_parquet(Path("data/processed") / BATCH / "labels.parquet")
    return lab[(lab.split == "test") & (lab.subtype == subtype)].run_id.iloc[0]


@pytest.fixture(scope="module")
def fault(tmp_path_factory):
    """A fault run analysed from a copy that has no ground_truth folder at all."""
    run = subtype_run("BRANCH_FAULT")
    d = tmp_path_factory.mktemp("run")
    shutil.copytree(SIM / run / "observed", d / "observed")
    return analyze_run(d, run, *load_models(BATCH), LIMITS)


# ---------- analysis ----------

@needs_model
def test_analysis_needs_only_observed_data(fault):
    assert fault.incidents and fault.incidents[0].record["detection"]["incident_class"] == "PHYSICAL_FAULT"


@needs_model
def test_verdicts_match_the_stored_test_predictions():
    pred = pd.read_parquet(Path("data/results") / BATCH / "test_predictions.parquet")
    for sub in ("FDI", "CI_REPLAY"):
        run = subtype_run(sub)
        got = {x.window.trigger: x.record["detection"] for x in analyze_run(SIM / run, run, *load_models(BATCH), LIMITS).incidents}
        want = pred[(pred.run_id == run) & (pred.role != "missed")]
        assert len(want)
        for r in want.itertuples():
            if r.triggered:
                assert got[r.trigger_time]["incident_class"] == r.pred_class
                assert got[r.trigger_time]["incident_probability"] == pytest.approx(r.P_incident, abs=1e-3)


def test_impact_compares_before_and_during():
    net, _ = _static()
    from src.correlation.temporal_correlator import Window
    rows = []
    for t in range(0, 60):
        for b, v0, v1 in (("BUS-2", 1.0, 0.94), ("BUS-3", 1.0, 0.0), ("BUS-4", 0.94, 0.94)):
            rows.append((float(t), b, None, "vm_pu", v0 if t < 30 else v1))
            rows.append((float(t), b, None, "p_mw", 0.1 if t < 30 or b != "BUS-3" else 0.0))
            rows.append((float(t), b, None, "q_mvar", 0.05))
        rows.append((float(t), None, "BRANCH-1", "i_ka", 0.2 if t < 30 else 0.1))
    rec = pd.DataFrame(rows, columns=["time", "bus_id", "branch_id", "measurement", "value"])
    imp = electrical_impact(rec, [], Window(15.0, 30.0, 60.0), net, LIMITS)
    assert imp["buses_without_supply"] == ["BUS-3"]
    assert imp["peak_voltage_deviation"]["bus_id"] == "BUS-2" and imp["peak_voltage_deviation"]["delta_pu"] == -0.06
    assert imp["buses_outside_limits_before"] == ["BUS-4"] and imp["buses_outside_limits_during"] == ["BUS-2", "BUS-4"]
    assert imp["active_load_mw"] == {"before": 0.3, "during": 0.2, "buses_reporting": 3}
    r = net.line.r_ohm_per_km.iloc[0] * net.line.length_km.iloc[0]
    assert imp["feeder_losses_mw"]["before"] == pytest.approx(3 * 0.2 ** 2 * r, abs=1e-4)
    assert imp["branch_thermal_loading"] is None                        # the network has placeholder ratings only
    assert any("not available" in x for x in impact_lines(imp))


# ---------- exports ----------

@needs_model
def test_exports(fault):
    x = fault.incidents[0]
    rec = json.loads(to_json(x.record))
    assert {"incident_id", "window", "detection", "localization", "fusion_breakdown", "evidence_path", "top_shap_features"} <= set(rec)
    tab = pd.read_csv(io.BytesIO(to_csv(x.record, x.events)))
    assert list(tab.columns) == CSV_COLUMNS and len(tab) == len(x.events) and tab.event_time.is_monotonic_increasing
    pdf = to_pdf(x.record, x.events)
    assert pdf.startswith(b"%PDF") and pdf.rstrip().endswith(b"%%EOF")


# ---------- figures ----------

def test_bus_positions_are_distinct():
    pos = F.bus_positions()
    assert set(pos) == set(BUSES) and len(set(pos.values())) == 33


@needs_model
def test_replay_shows_nothing_from_the_future(fault):
    x = fault.incidents[0]
    t = x.window.trigger + 1
    K, _, _ = F.graph_links(x.graph, x.window, t)
    assert all(a["arrival_time"] <= t for _, a in K.nodes(data=True))
    s = F.series(fault.received, "BUS-18", "vm_pu", "p.u.", x.window, t, F.THEMES["light"])
    assert np.max(s.data[0].x) <= t
    early = F.latest(fault.received, "vm_pu", "bus_id", x.window.trigger - 5)
    assert (early > F.NO_SUPPLY_PU).all()                                # the outage is not visible before it happens


# ---------- the app ----------

@needs_model
@pytest.mark.parametrize("subtype", ["FDI", "FAULT_DOS", "DOS", "NONE"])
def test_app_runs_at_every_stage_of_a_replay(subtype):
    from streamlit.testing.v1 import AppTest
    run = subtype_run(subtype)
    app = AppTest.from_file(Path("src/dashboard/app.py").resolve(), default_timeout=120).run()
    assert not app.exception
    next(s for s in app.sidebar.selectbox if s.label == "Run").select(run).run()
    assert not app.exception
    page = " ".join(str(e.value) for e in [*app.markdown, *app.info, *app.caption])
    assert "True answer" not in page and "true onset" not in page        # hidden until asked for
    slider = lambda: next(s for s in app.slider if s.label.startswith("Time in run"))
    for t in (0.0, 70.0):
        slider().set_value(t).run()
        assert not app.exception
    next(s for s in app.sidebar.toggle if "true answer" in s.label).set_value(True).run()
    assert not app.exception and any("True answer" in i.value for i in app.info)


@pytest.mark.skipif(not (Path("models") / BATCH / "localizer.joblib").exists(), reason="needs the trained challenge_full model")
def test_fresh_clone_runs_demo_and_dashboard(tmp_path):
    """A copy without the 1.3 GB of generated datasets: `main.py demo` and the dashboard still work."""
    import subprocess
    import sys
    from streamlit.testing.v1 import AppTest
    for d in ("src", "config", "models", ".streamlit"):
        shutil.copytree(d, tmp_path / d, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy("main.py", tmp_path)
    code = "import sys; sys.argv = ['main.py', 'demo']; import main; main.main()"
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "6/6 verdicts as expected" in out.stdout
    app = AppTest.from_file(str(tmp_path / "src/dashboard/app.py"), default_timeout=120).run()
    assert not app.exception
    assert next(s for s in app.sidebar.selectbox if s.label == "Dataset").options == ["My own runs"]
    assert any(o.startswith("demo_2_fault") for o in next(s for s in app.sidebar.selectbox if s.label == "Run").options)
