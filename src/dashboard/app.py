"""TEG-COR dashboard (spec Section 15). Start with: python main.py dashboard

It replays a recorded run through the trained pipeline. Only the run's observed/ data is analysed; the true
answer is read solely when the "evaluation only" switch is on.
"""
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dashboard import figures as F  # noqa: E402
from src.detection.pipeline import _static  # noqa: E402
from src.incident.analyzer import analyze_run, load_models  # noqa: E402
from src.incident.export import events_table, impact_lines, to_csv, to_json, to_pdf  # noqa: E402
from src.incident.incident_report import EVENT_TEXT, percent  # noqa: E402
from src.simulation.scenario import load_config  # noqa: E402

NAMES = {"BENIGN": "No incident", "PHYSICAL_FAULT": "Physical fault", "CYBER_ATTACK": "Cyberattack",
         "MIXED_CYBER_PHYSICAL": "Cyber-physical incident"}
STATUS = {"CONFIRMED_ALERT": "Confirmed", "UNCERTAIN": "Uncertain", "NO_INCIDENT": "Clear"}
PLOT = {"displayModeBar": False}

st.set_page_config(page_title="TEG-COR", layout="wide")


def trained_models() -> list[str]:
    return sorted(p.parent.name for p in Path("models").glob("*/localizer.joblib") if (p.parent / "hybrid_model.joblib").exists())


def available_batches() -> list[str]:
    """Datasets whose runs are on this computer (a fresh clone has none until `main.py generate`)."""
    return [b for b in trained_models() if (Path("data/simulated") / b).is_dir() and (Path("data/processed") / b / "labels.parquet").exists()]


@st.cache_resource(show_spinner="Loading the trained model...")
def models(batch):
    return load_models(batch)


CUSTOM = Path("data/simulated/custom")      # where `main.py simulate --out data/simulated/custom` writes your own runs
MY_RUNS = "My own runs"


def custom_runs() -> list[str]:
    """Your simulated runs, as name/seed_N folders that hold observed data."""
    return sorted(str(p.parent.parent.relative_to(CUSTOM).as_posix()) for p in CUSTOM.glob("*/*/observed/observed_telemetry.parquet"))


def run_dir(batch, run_id) -> Path:
    return CUSTOM / run_id if batch == MY_RUNS else Path("data/simulated") / batch / run_id


@st.cache_resource(show_spinner="Running the detectors and the model on this run...", max_entries=12)
def analysis(batch, run_id, model_batch, stamp):
    """`stamp` is the data file's modification time, so a re-simulated run is analysed again."""
    limits = load_config("config/attack_config.yaml")["grid"]["voltage_limits_pu"]
    return analyze_run(run_dir(batch, run_id), run_id.replace("/", "_"), *models(model_batch), limits)


@st.cache_data
def labels(batch) -> pd.DataFrame:
    return pd.read_parquet(Path("data/processed") / batch / "labels.parquet").set_index("run_id")


@st.cache_data
def runs(batch) -> tuple[list[str], list[str]]:
    """(test runs, all runs). The split only says whether the model was trained on a run."""
    split = pd.read_parquet(Path("data/processed") / batch / "labels.parquet", columns=["run_id", "split"])
    return sorted(split[split.split == "test"].run_id), sorted(split.run_id)


@st.cache_data
def first_alert(batch) -> str | None:
    """The test run with the strongest alert, so that the page does not open on a quiet run."""
    p = Path("data/results") / batch / "test_predictions.parquet"
    if not p.exists():
        return None
    d = pd.read_parquet(p, columns=["run_id", "role", "P_incident"])
    d = d[d.role != "missed"].sort_values(["P_incident", "run_id"], ascending=[False, True])
    return d.run_id.iloc[0] if len(d) else None


trained, batches = trained_models(), available_batches()
if not trained:
    st.error("No trained model with a localizer was found. Run `python main.py train --batch <name>` and then "
             "`python main.py benchmark --batch <name>`.")
    st.stop()

# ---------- run and replay controls ----------
with st.sidebar:
    st.title("TEG-COR")
    st.caption("Cyber-physical event correlation on a simulated IEEE 33-bus feeder")
    batch = st.selectbox("Dataset", batches + [MY_RUNS])
    truth_on = False
    if batch == MY_RUNS:
        model_batch = st.selectbox("Model to use", trained, index=trained.index("challenge_full") if "challenge_full" in trained else 0)
        options = custom_runs()
        if not options:
            st.info("No runs of your own yet. Create six example runs with `python main.py demo`, or simulate "
                    "your own with `python main.py simulate --config config/my_fault.yaml --out data/simulated/custom`")
            st.stop()
        run_id = st.selectbox("Run", options)
    else:
        model_batch = batch
        test_runs, all_runs = runs(batch)
        only_test = st.toggle("Only runs the model never trained on", value=True)
        truth_on = st.toggle("Show the true answer (evaluation only)", value=False,
                             help="Reads the simulation's ground truth, which the system itself never sees.")
        options = test_runs if only_test else all_runs
        if truth_on:
            kinds = labels(batch).loc[options].subtype
            kind = st.selectbox("Scenario", ["All"] + sorted(kinds.unique()))
            options = options if kind == "All" else list(kinds[kinds == kind].index)
        start = first_alert(batch)
        run_id = st.selectbox("Run", options, index=options.index(start) if start in options else 0)

A = analysis(batch, run_id, model_batch, (run_dir(batch, run_id) / "observed" / "observed_telemetry.parquet").stat().st_mtime)
net, dmap = _static()
th = F.THEMES["dark" if st.context.theme.type == "dark" else "light"]
end, state = float(int(A.t_max)), st.session_state
if state.get("current") != (batch, run_id):
    state["current"], state["now"], state["playing"] = (batch, run_id), end, False
if state["playing"]:
    state["now"] = min(end, state["now"] + 3.0)
    state["playing"] = state["now"] < end


def play():
    if state["now"] >= end:
        state["now"] = 0.0
    state["playing"] = not state["playing"]


left, right = st.columns([1, 8], vertical_alignment="bottom")
left.button("Pause" if state["playing"] else "Replay", on_click=play, width="stretch")
now = right.slider("Time in run (s)", 0.0, end, step=1.0, key="now")

# ---------- what is known at this moment ----------
seen = [x for x in A.incidents if x.window.trigger <= now]
truth = labels(batch).loc[run_id] if truth_on else None
onset = truth is not None and pd.notna(truth.onset_time) and truth.incident_class != "BENIGN"
note, head, map_box, detail = (st.container() for _ in range(4))      # fixed places, so the map survives each replay step
if truth is not None:
    where = ", ".join(truth.affected_bus_ids) or "no bus"
    note.info(f"**True answer (evaluation only):** {NAMES[truth.incident_class]}, scenario {truth.subtype}, {where}"
            + (f", starting at {truth.onset_time:.0f} s." if onset else "."))

if not seen:
    head.subheader("No alerts so far" if now < end else "No alerts in this run")
    map_box.plotly_chart(F.feeder_map(A.received, dmap, now, None, [], th), config=PLOT, key="map")
else:
    def title(i):
        x = seen[i]
        return f"{x.window.trigger:.0f} s: " + (NAMES[x.record["detection"]["incident_class"]] if x.window.end <= now else "collecting evidence")

    closed = [i for i, x in enumerate(seen) if x.window.end <= now]
    pick = max(closed, key=lambda i: seen[i].record["detection"]["incident_probability"], default=0)
    if len(seen) > 1:
        chosen = head.segmented_control("Alert windows", range(len(seen)), format_func=title,
                                    default=pick, key=f"win_{run_id}_{len(seen)}")
        pick = pick if chosen is None else chosen
    x = seen[pick]
    rec, w, d, loc = x.record, x.window, x.record["detection"], x.record["localization"]
    done = w.end <= now
    incident = done and d["incident_class"] != "BENIGN"
    events = [e for e in x.events if e.arrival_time <= now]
    suspected = [q["bus_id"] for q in loc["affected_buses"]] if incident else []

    with head:
        if done:
            cyber = d["incident_class"] in ("CYBER_ATTACK", "MIXED_CYBER_PHYSICAL") and d["attack_type"] != "NONE"
            st.subheader(NAMES[d["incident_class"]] + (f": {d['attack_type'].replace('_', ' ')}" if cyber else ""))
            st.write(rec["narrative"])
        else:
            st.subheader("Collecting evidence")
            st.write(f"The first alert came at {w.trigger:.1f} s. The system decides at {w.end:.0f} s.")
        m = st.columns(5)
        m[0].metric("Status", STATUS[d["status"]] if done else "Pending")
        m[1].metric("Confidence in verdict", percent(d["calibrated_confidence"]) if done else "Pending")
        m[2].metric("Incident probability", percent(d["incident_probability"]) if done else "Pending")
        m[3].metric("Most likely location", suspected[0] if suspected else ("None" if done else "Pending"))
        m[4].metric("Alerts collected", len(events))
        if onset:
            st.caption(f"Evaluation only: this window's first alert came {w.trigger - truth.onset_time:+.1f} s from the true onset.")

    map_box.plotly_chart(F.feeder_map(A.received, dmap, now, loc["scores"] if incident else None, suspected, th), config=PLOT, key="map")
    place, graph, line, impact, why, export = detail.tabs(["Location", "Event graph", "Timeline", "Electrical impact", "Explanation", "Export"])

    with place:
        if not incident:
            st.write("No location: the system decided there is no incident." if done
                     else "A location is given once the system has decided there is an incident.")
        else:
            c = st.columns(2)
            as_percent = {"Confidence": st.column_config.NumberColumn(format="percent")}
            c[0].dataframe(pd.DataFrame([{"Bus": q["bus_id"], "Confidence": q["confidence"], "Device": dmap.device_for_bus(q["bus_id"]),
                                          "RTU": dmap.bus_rtu[q["bus_id"]]} for q in loc["affected_buses"]]),
                           hide_index=True, column_config=as_percent)
            if loc["affected_branches"]:
                c[1].dataframe(pd.DataFrame([{"Line": q["branch_id"], "Between": " and ".join(dmap.branch_buses[q["branch_id"]]),
                                              "Confidence": q["confidence"]} for q in loc["affected_branches"]]),
                               hide_index=True, column_config=as_percent)
            else:
                c[1].write("No switching evidence on any line at these buses.")

    with graph:
        K, links, score = F.graph_links(x.graph, w, now)
        if not len(links):
            st.write("No linked alerts yet.")
        else:
            c = st.columns([3, 2], vertical_alignment="bottom")
            top = c[0].slider("Strongest links shown", 1, min(len(links), 150), min(len(links), 25),
                              key=f"top_{rec['incident_id']}_{len(links)}") if len(links) > 1 else 1
            assets = c[1].toggle("Show buses, lines and devices", value=True)
            st.plotly_chart(F.event_graph(x.graph, K, links, top, assets, th), config=PLOT, key="graph")
            st.caption(f"Strongest group: {len(K)} alerts, {len(links)} links, correlation score {score:.2f}. Thicker lines are stronger links.")
            st.dataframe(links, hide_index=True, height=240, column_config={
                "weight": st.column_config.NumberColumn(format="%.3f"), "time gap (s)": st.column_config.NumberColumn(format="%.2f"),
                "from_id": "from (event id)", "to_id": "to (event id)"})

    with line:
        st.plotly_chart(F.timeline(events, w, now, th), config=PLOT, key="time")
        tab = events_table(rec, events)
        tab.insert(7, "meaning", tab.event_type.map(lambda k: EVENT_TEXT.get(k, k)))
        st.dataframe(tab.drop(columns=["incident_id", "event_id"]), hide_index=True, height=300)

    with impact:
        if not done:
            st.write("The impact is summed up when the window closes.")
        else:
            imp = rec["electrical_impact"]
            st.caption("From the readings the control centre received. Falsified readings are included as reported.")
            st.markdown("\n".join(f"- {q}" for q in impact_lines(imp)))
            peak = [imp["peak_voltage_deviation"]["bus_id"]] if imp["peak_voltage_deviation"] else []
            c = st.columns(2)
            bus = c[0].selectbox("Bus", list(dict.fromkeys(suspected + peak + F.BUSES)), key=f"bus_{rec['incident_id']}")
            meas = c[1].selectbox("Reading", ["Voltage", "Active power", "Reactive power"])
            col, unit = {"Voltage": ("vm_pu", "p.u."), "Active power": ("p_mw", "MW"), "Reactive power": ("q_mvar", "MVAr")}[meas]
            st.plotly_chart(F.series(A.received, bus, col, unit, w, now, th, imp["voltage_limits_pu"] if col == "vm_pu" else None),
                            config=PLOT, key="series")

    with why:
        if not done:
            st.write("The explanation is available once the system has decided.")
        else:
            fb, shap = rec["fusion_breakdown"], rec["top_shap_features"]
            c = st.columns(2)
            c[0].markdown(f"**What drove the machine-learning score for \"{NAMES[d['incident_class']]}\"**")
            c[0].plotly_chart(F.signed_bars([q["feature"] for q in shap], [q["shap_value"] for q in shap],
                                            "SHAP value: red supports, blue opposes", th), config=PLOT, key="shap")
            c[1].markdown("**How the three parts combine into \"is this an incident?\"**")
            odds = {{"p_M": "Machine learning", "S_R": "Rules", "S_G": "Event graph"}[k]: v for k, v in fb["binary_log_odds"].items()}
            c[1].plotly_chart(F.signed_bars(list(odds), list(odds.values()), "Log-odds: red raises the probability, blue lowers it", th),
                              config=PLOT, key="odds")
            c[1].caption(f"Raw scores, 0 to 1: machine learning {fb['lightgbm_prob']:.2f}, rules {fb['rule_score_SR']:.2f}, "
                         f"event graph {fb['graph_score_SG']:.2f}.")
            st.markdown("**Strongest evidence links**")
            st.code("\n".join(rec["evidence_path"]) or "None", language=None)

    with export:
        if not done:
            st.write("The report can be downloaded once the system has decided.")
        else:
            c, name = st.columns(3), rec["incident_id"]
            c[0].download_button("Incident record (JSON)", to_json(rec), f"{name}.json", "application/json", width="stretch")
            c[1].download_button("Alerts (CSV)", to_csv(rec, x.events), f"{name}.csv", "text/csv", width="stretch")
            c[2].download_button("Report (PDF)", to_pdf(rec, x.events), f"{name}.pdf", "application/pdf", width="stretch")
            st.json(rec, expanded=1)


@st.fragment(run_every=0.7)
def replay_clock():
    """Advances the replay. A timer rather than a pause in the script: the page script has to finish, or the
    browser keeps showing results from the previous moment."""
    if state["armed"]:
        state["armed"] = False
        st.rerun()
    state["armed"] = True


if state["playing"]:
    state["armed"] = False
    replay_clock()
