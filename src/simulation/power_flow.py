"""Time-stepped AC power flow producing the ground-truth trajectory (long format)."""
from typing import Callable

import numpy as np
import pandas as pd
import pandapower as pp

from src.simulation.disturbance import GridState
from src.topology.asset_mapping import pp_to_bus, pp_to_branch

TRUTH_COLUMNS = ["time", "asset_id", "bus_id", "branch_id", "measurement", "value"]


def _snapshot(net) -> pd.DataFrame:
    """Results of the last power flow. De-energized (islanded) buses read 0 V and carry no load."""
    vm = net.res_bus.vm_pu.fillna(0.0)
    va = net.res_bus.va_degree.fillna(0.0)
    rows = []
    for i in net.bus.index:
        b = pp_to_bus(i)
        rows += [(b, b, None, "vm_pu", vm[i]), (b, b, None, "va_degree", va[i])]
    live = vm.to_numpy() > 0
    for i, r in net.load.iterrows():
        b = pp_to_bus(r.bus)
        on = live[r.bus]
        rows += [(b, b, None, "p_mw", r.p_mw if on else 0.0), (b, b, None, "q_mvar", r.q_mvar if on else 0.0)]
    for i, r in net.res_line.fillna(0.0).iterrows():
        br = pp_to_branch(i)
        rows += [(br, None, br, "i_ka", r.i_ka), (br, None, br, "loading_percent", r.loading_percent),
                 (br, None, br, "line_closed", float(net.line.in_service.at[i]))]
    return pd.DataFrame(rows, columns=TRUTH_COLUMNS[1:])


def run_trajectory(net, times: np.ndarray, state_fn: Callable[[float], GridState | float]) -> pd.DataFrame:
    """state_fn(t) gives the grid state at t (a bare float is a uniform load multiplier)."""
    p0, q0, closed0 = net.load.p_mw.copy(), net.load.q_mvar.copy(), net.line.in_service.copy()
    n_sh = len(net.shunt)
    cache: dict = {}
    frames = []
    try:
        for t in times:
            s = state_fn(float(t))
            if not isinstance(s, GridState):
                s = GridState(tuple([float(s)] * len(net.load)), tuple(bool(x) for x in closed0), ())
            if s not in cache:
                scale = np.asarray(s.load_scale)
                net.load.p_mw, net.load.q_mvar = p0 * scale, q0 * scale
                net.line.in_service = list(s.line_closed)
                net.shunt.drop(net.shunt.index[n_sh:], inplace=True)
                for bus, p, q in s.shunts:
                    pp.create_shunt(net, bus, q_mvar=q, p_mw=p)
                pp.runpp(net, algorithm="nr", numba=False)
                if not net.converged:
                    raise RuntimeError(f"Power flow did not converge at t={t}")
                cache[s] = _snapshot(net)
            frames.append(cache[s].assign(time=float(t)))
    finally:
        net.load.p_mw, net.load.q_mvar, net.line.in_service = p0, q0, closed0
        net.shunt.drop(net.shunt.index[n_sh:], inplace=True)
    return pd.concat(frames, ignore_index=True)[TRUTH_COLUMNS]
