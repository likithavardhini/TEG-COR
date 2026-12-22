"""Control-layer validator: command authorization and command-to-breaker-response consistency.

Inputs are the collector packet log (SCADA commands and protection-relay messages) and the received
breaker-status telemetry. Protection trips are legitimate local actions, not SCADA commands.
"""
import pandas as pd

from src.topology.asset_mapping import DeviceMap

SWITCHING_ACTIONS = {"open": 0.0, "trip": 0.0, "close": 1.0}


def breaker_states(received: pd.DataFrame) -> pd.DataFrame:
    """time x BRANCH matrix of reported line_closed values (1 closed, 0 open)."""
    s = received[received.measurement == "line_closed"]
    return s.pivot_table(index="time", columns="branch_id", values="value", aggfunc="last").sort_index()


def _control_msgs(packets: pd.DataFrame) -> pd.DataFrame:
    return packets[packets.msg_type.isin(("command", "protection"))].sort_values("sample_time")


def command_events(packets: pd.DataFrame, dmap: DeviceMap) -> list[dict]:
    """Authenticated SCADA commands and protection messages as context CONTROL_EVENTs (log facts).

    The graph needs these so a legitimate action can PRECEDE its physical response. Unauthenticated
    commands are reported by validate_control as unauth_command instead.
    """
    out = []
    for c in _control_msgs(packets).itertuples():
        if c.msg_type == "command" and not c.authenticated:
            continue
        etype = "command_issued" if c.msg_type == "command" else f"protection_{c.action}"
        out.append({"event_time": float(c.sample_time), "arrival_time": float(c.arrival_time), "event_type": etype,
                    "asset_id": dmap.branch_device[c.target], "branch_id": c.target,
                    "bus_id": dmap.branch_buses[c.target][1], "observed_value": None, "expected_value": None,
                    "anomaly_score": 0.0, "confidence": 1.0, "detail": {"action": c.action, "source": c.src}})
    return out


def validate_control(packets: pd.DataFrame, received: pd.DataFrame, dmap: DeviceMap, cfg: dict) -> list[dict]:
    dt_act = cfg["response_window_seconds"]
    states = breaker_states(received)
    msgs = _control_msgs(packets)
    out = []

    def ev(t, arrival, etype, branch, observed, expected, detail):
        return {"event_time": float(t), "arrival_time": float(arrival), "event_type": etype,
                "asset_id": dmap.branch_device[branch], "branch_id": branch,
                "bus_id": dmap.branch_buses[branch][1], "observed_value": observed,
                "expected_value": expected, "anomaly_score": 1.0, "confidence": 1.0, "detail": detail}

    for c in msgs.itertuples():
        if c.msg_type == "command" and not c.authenticated:
            out.append(ev(c.sample_time, c.arrival_time, "unauth_command", c.target, None, None,
                          {"action": c.action, "source": c.src}))
        want = SWITCHING_ACTIONS.get(c.action)
        if want is None or c.target not in states:
            continue
        after = states[c.target].loc[(states.index > c.sample_time) & (states.index <= c.sample_time + dt_act)]
        if len(after) and not (after == want).any():
            out.append(ev(c.sample_time + dt_act, max(after.index[-1], c.sample_time + dt_act),
                          "command_without_response", c.target, float(after.iloc[-1]), want,
                          {"action": c.action, "authenticated": bool(c.authenticated), "msg_type": c.msg_type}))

    # Breaker transitions that no command or protection action (authorized or not) explains.
    switching = msgs[msgs.action.isin(list(SWITCHING_ACTIONS))]
    for br in states.columns:
        col = states[br].dropna()
        changed = col[col.diff().fillna(0) != 0]
        for t, v in changed.items():
            explained = switching[(switching.target == br) & (switching.sample_time <= t)
                                  & (switching.sample_time >= t - dt_act)]
            if explained.empty:
                out.append(ev(t, t, "state_change_without_command", br, float(v), float(1 - v),
                              {"new_state": "closed" if v else "open"}))
    return out
