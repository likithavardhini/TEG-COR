"""Downloadable incident reports: JSON record, CSV evidence list and a printable PDF."""
import io
import json
import textwrap

import pandas as pd

from src.correlation.rule_engine import CLASSES

CSV_COLUMNS = ["incident_id", "event_id", "event_time", "arrival_time", "clock_uncertainty", "layer", "event_type", "asset_id",
               "bus_id", "branch_id", "observed_value", "expected_value", "anomaly_score", "confidence", "detector"]


def to_json(record: dict) -> bytes:
    return json.dumps(record, indent=2, default=float).encode("utf-8")


def events_table(record: dict, events: list) -> pd.DataFrame:
    rows = [{**e.model_dump(exclude={"provenance"}), "incident_id": record["incident_id"], "detector": e.provenance["module"]}
            for e in sorted(events, key=lambda e: (e.event_time, e.arrival_time))]
    return pd.DataFrame(rows, columns=CSV_COLUMNS)


def to_csv(record: dict, events: list) -> bytes:
    return events_table(record, events).to_csv(index=False).encode("utf-8")


def impact_lines(imp: dict) -> list[str]:
    """The electrical impact section as sentences."""
    out = []
    pk = imp["peak_voltage_deviation"]
    if pk:
        out.append(f"Largest voltage change: {pk['delta_pu']:+.3f} p.u. at {pk['bus_id']} "
                   f"({pk['before_pu']:.3f} to {pk['value_pu']:.3f} p.u.) at {pk['time']:.0f} s.")
    dark = imp["buses_without_supply"]
    out.append(f"Buses reported without supply: {len(dark)}" + (f" ({', '.join(dark)})." if dark else "."))
    lim = imp["voltage_limits_pu"]
    out.append(f"Buses outside {lim['min']}-{lim['max']} p.u.: {len(imp['buses_outside_limits_before'])} before the alert, "
               f"{len(imp['buses_outside_limits_during'])} during (buses without supply not counted).")
    for k, name, unit in (("active_load_mw", "Active load", "MW"), ("reactive_load_mvar", "Reactive load", "MVAr")):
        x = imp[k]
        out.append(f"{name}: {x['before']:.2f} to {x['during']:.2f} {unit} ({x['during'] - x['before']:+.2f}), "
                   f"from {x['buses_reporting']} reporting buses.")
    x = imp["feeder_losses_mw"]
    out.append(f"Estimated line losses: {x['before']:.3f} to {x['during']:.3f} MW, from {x['branches_reporting']} reporting lines.")
    if "largest_power_mismatch" in imp:
        x = imp["largest_power_mismatch"]
        out.append(f"Largest power mismatch: {x['bus_id']} {x['measurement']} reported {x['observed']:.4f}, "
                   f"grid model expects {x['expected']:.4f}.")
    if imp["branch_thermal_loading"] is None:
        out.append("Line thermal loading: not available. The IEEE 33-bus model has no real line ratings.")
    return out


def to_pdf(record: dict, events: list, max_events: int = 60) -> bytes:
    """A4 report; text only, drawn with matplotlib so no extra PDF library is needed."""
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure

    d, fb, loc = record["detection"], record["fusion_breakdown"], record.get("localization")
    L: list[tuple[str, str]] = [("title", "TEG-COR incident report"),
                                ("small", f"{record['incident_id']}  |  simulated IEEE 33-bus feeder, research prototype")]

    def section(name, lines, style="body"):
        L.append(("head", name))
        L.extend((style, x) for x in lines)
    section("Summary", [record["narrative"]])
    section("Classification", [
        f"Class: {d['incident_class']}    Attack type: {d['attack_type']}    Status: {d['status']}",
        f"Confidence: {d['calibrated_confidence']:.1%}    Incident probability: {d['incident_probability']:.1%}",
        "Class probabilities: " + ", ".join(f"{c} {d['class_probabilities'][c]:.1%}" for c in CLASSES),
        f"First alert: {record['window']['alert_time']:.1f} s    Verdict: {record['window']['end_time']:.1f} s"])
    if loc and d["incident_class"] != "BENIGN":
        section("Location", ["Buses: " + ", ".join(f"{b['bus_id']} ({b['confidence']:.0%})" for b in loc["affected_buses"]),
                             "Lines: " + (", ".join(b["branch_id"] for b in loc["affected_branches"]) or "none"),
                             "Devices: " + ", ".join(loc["mapped_devices"])])
    if "electrical_impact" in record:
        section("Electrical impact, as reported by the sensors", impact_lines(record["electrical_impact"]))
    section("Why the system decided this", [
        f"Machine learning {fb['lightgbm_prob']:.2f}, rules {fb['rule_score_SR']:.2f}, event graph {fb['graph_score_SG']:.2f} "
        "(incident scores, 0 to 1).",
        "Strongest features (SHAP): " + ", ".join(f"{x['feature']} {x['shap_value']:+.2f}" for x in record["top_shap_features"])])
    section("Strongest evidence links", record["evidence_path"] or ["None."], "mono")
    tab = events_table(record, events)
    section(f"Alerts ({len(tab)})", [
        f"{'time':>7} {'arrival':>8}  {'layer':<9}{'alert':<30}{'device':<14}{'location':<11}{'score':>7}"] + [
        f"{e.event_time:7.2f} {e.arrival_time:8.2f}  {e.layer:<9}{e.event_type:<30}{e.asset_id:<14}"
        f"{(e.bus_id or e.branch_id or ''):<11}{e.anomaly_score:7.2f}" for e in tab.head(max_events).itertuples()], "mono")
    if len(tab) > max_events:
        L.append(("small", f"{len(tab) - max_events} more alerts are in the CSV export."))

    # kind: (font size, characters per line, family, weight, space taken by the first line)
    style = {"title": (17, 44, "sans-serif", "bold", 26), "head": (11.5, 80, "sans-serif", "bold", 24),
             "body": (9.5, 88, "sans-serif", "normal", 14), "small": (8, 120, "sans-serif", "normal", 13),
             "mono": (7, 112, "monospace", "normal", 10.5)}
    W, H, M = 595.0, 842.0, 48.0      # A4 in points
    buf = io.BytesIO()
    with PdfPages(buf, metadata={"Title": f"TEG-COR incident {record['incident_id']}"}) as pdf:
        page, fig, y = 0, None, 0.0

        def flush():
            fig.text(M / W, 24 / H, f"Page {page}", fontsize=7.5, color="#666666")
            pdf.savefig(fig)
        for kind, text in L:
            size, wrap, family, weight, step = style[kind]
            # Table rows keep their column spacing, so only overlong monospace lines are wrapped.
            lines = [text] if len(text) <= wrap else textwrap.wrap(text, wrap, subsequent_indent="    " if kind == "mono" else "")
            for n, line in enumerate(lines):
                need = step + (30 if kind == "head" else 0)      # keep a heading with its first lines
                if fig is None or y - need < M:
                    if fig is not None:
                        flush()
                    fig, page, y = Figure(figsize=(W / 72, H / 72)), page + 1, H - M
                y -= step if n == 0 or kind == "mono" else size * 1.35
                fig.text(M / W, y / H, line, fontsize=size, family=family, weight=weight, color="#191919", parse_math=False)
        flush()
    return buf.getvalue()
