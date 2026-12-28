"""Canonical asset IDs <-> pandapower indices.

This is the only module allowed to convert between 1-based IEEE IDs
(BUS-1..BUS-33, BRANCH-1..BRANCH-37) and 0-based pandapower indices.
"""
import re

# The IEEE 33-bus feeder is the default. load_network() calls use_network() to switch these to the loaded
# feeder's sizes, so the canonical-id converters below accept exactly that feeder's buses and branches. A test
# fixture resets them to the 33-bus defaults before every test (tests/conftest.py).
N_BUSES = 33
N_BRANCHES = 37          # 32 radial branches + 5 normally open tie-lines
N_RADIAL_BRANCHES = 32
SLACK_BUS = "BUS-1"

_DEFAULTS = (N_BUSES, N_BRANCHES, N_RADIAL_BRANCHES)
_active = {"n_bus": N_BUSES, "n_branch": N_BRANCHES, "n_radial": N_RADIAL_BRANCHES}


def use_network(n_bus: int, n_branch: int, n_radial: int | None = None) -> None:
    """Set the active feeder's sizes so the id converters validate against it. Called by load_network()."""
    _active.update(n_bus=int(n_bus), n_branch=int(n_branch), n_radial=int(n_radial if n_radial is not None else n_branch))


def reset_network() -> None:
    """Restore the IEEE 33-bus defaults (used by the test fixture)."""
    use_network(*_DEFAULTS)


def use_network_from(net) -> None:
    """Set the active sizes from a loaded net. Call this whenever operating on a net that may be cached, so the
    id converters match it even when load_network() was not re-run."""
    use_network(len(net.bus), len(net.line), int(net.line.in_service.sum()))


def active_sizes() -> dict:
    return dict(_active)


ASSET_CONFIGS = {"ieee33": "config/asset_mapping.yaml", "ieee69": "config/asset_mapping_ieee69.yaml"}


def asset_config(network: str = "ieee33") -> str:
    return ASSET_CONFIGS[network]


_BUS_RE = re.compile(r"^BUS-(\d+)$")
_BRANCH_RE = re.compile(r"^BRANCH-(\d+)$")


def _parse(asset_id: str, pattern: re.Pattern, upper: int, kind: str) -> int:
    m = pattern.match(asset_id) if isinstance(asset_id, str) else None
    if not m or not 1 <= int(m.group(1)) <= upper:
        raise ValueError(f"Invalid {kind} id: {asset_id!r} (expected {kind}-1..{kind}-{upper})")
    return int(m.group(1))


def bus_to_pp(bus_id: str) -> int:
    return _parse(bus_id, _BUS_RE, _active["n_bus"], "BUS") - 1


def pp_to_bus(pp_idx: int) -> str:
    if not 0 <= int(pp_idx) < _active["n_bus"]:
        raise ValueError(f"pandapower bus index out of range: {pp_idx}")
    return f"BUS-{int(pp_idx) + 1}"


def branch_to_pp(branch_id: str) -> int:
    return _parse(branch_id, _BRANCH_RE, _active["n_branch"], "BRANCH") - 1


def pp_to_branch(line_idx: int) -> str:
    if not 0 <= int(line_idx) < _active["n_branch"]:
        raise ValueError(f"pandapower line index out of range: {line_idx}")
    return f"BRANCH-{int(line_idx) + 1}"


def all_bus_ids() -> list[str]:
    return [f"BUS-{n}" for n in range(1, _active["n_bus"] + 1)]


def branch_endpoints(net, branch_id: str) -> tuple[str, str]:
    row = net.line.loc[branch_to_pp(branch_id)]
    return pp_to_bus(row.from_bus), pp_to_bus(row.to_bus)


class DeviceMap:
    """IED/RTU <-> BUS/BRANCH resolution from config/asset_mapping.yaml."""

    def __init__(self, net, path: str = "config/asset_mapping.yaml"):
        import yaml
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        lo, hi = cfg["ied"]["buses"]
        self.controller = cfg["controller"]
        self.ied_bus = {cfg["ied"]["pattern"].format(n=n): f"BUS-{n}" for n in range(lo, hi + 1)}
        self.bus_ied = {b: i for i, b in self.ied_bus.items()}
        self.bus_rtu = {f"BUS-{n}": rtu for rtu, buses in cfg["rtu"].items() for n in buses}
        missing = set(all_bus_ids()) - set(self.bus_rtu)
        if missing:
            raise ValueError(f"Buses without an RTU: {sorted(missing)}")
        # Radial branch (in service) feeding a bus -> that bus's IED; tie-lines (open) -> RTU of their from-bus.
        self.branch_device = {}
        for idx, row in net.line.iterrows():
            br, to_bus = pp_to_branch(idx), pp_to_bus(row.to_bus)
            if row.in_service:
                self.branch_device[br] = self.bus_ied[to_bus]
            else:
                self.branch_device[br] = self.bus_rtu[pp_to_bus(row.from_bus)]
        self.branch_buses = {pp_to_branch(i): (pp_to_bus(r.from_bus), pp_to_bus(r.to_bus))
                             for i, r in net.line.iterrows()}

    def device_for_bus(self, bus_id: str) -> str:
        return self.bus_ied.get(bus_id) or self.bus_rtu[bus_id]

    def bus_for_device(self, device_id: str) -> str | None:
        return self.ied_bus.get(device_id)

    def rtu_for_device(self, device_id: str) -> str:
        bus = self.ied_bus.get(device_id)
        return self.bus_rtu[bus] if bus else device_id


def validate_against_net(net) -> None:
    """Check the feeder meets the mapping assumptions: contiguous bus indices, a single slack at BUS-1, and the
    in-service lines forming a connected radial tree (out-of-service lines are tie-lines). Works for any such
    feeder, not only the IEEE 33-bus case."""
    n_bus = len(net.bus)
    if list(net.bus.index) != list(range(n_bus)):
        raise AssertionError(f"pandapower bus indices are not 0..{n_bus - 1}")
    if len(net.ext_grid) != 1 or int(net.ext_grid.bus.iloc[0]) != 0:
        raise AssertionError("Expected a single slack (ext_grid) at BUS-1")
    radial = net.line[net.line.in_service]
    if len(radial) != n_bus - 1:
        raise AssertionError(f"Expected {n_bus - 1} in-service branches for a radial feeder, got {len(radial)}")
    seen, stack, adj = {0}, [0], {}
    for f, t in zip(radial.from_bus, radial.to_bus):
        adj.setdefault(int(f), []).append(int(t))
        adj.setdefault(int(t), []).append(int(f))
    while stack:
        for nb in adj.get(stack.pop(), []):
            if nb not in seen:
                seen.add(nb)
                stack.append(nb)
    if len(seen) != n_bus:
        raise AssertionError("In-service branches do not form a connected tree over all buses")
