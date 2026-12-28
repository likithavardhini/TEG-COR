"""Feeder network loaders (IEEE 33-bus by default) and the feeder topology graph."""
import networkx as nx
import pandapower.networks as pn

from src.topology.asset_mapping import pp_to_bus, pp_to_branch, use_network_from, validate_against_net

NETWORKS = ("ieee33", "ieee69")


def load_network(name: str = "ieee33"):
    """Load a feeder by name and set it as the active network for the id converters. Default: IEEE 33-bus."""
    if name == "ieee33":
        net = pn.case33bw()
    elif name == "ieee69":
        from src.topology.ieee69 import build_ieee69
        net = build_ieee69()
    else:
        raise ValueError(f"Unknown network {name!r}; choose from {NETWORKS}")
    use_network_from(net)
    validate_against_net(net)
    return net


def feeder_graph(net) -> nx.Graph:
    """Undirected graph of closed branches, nodes/edges labelled with canonical IDs."""
    g = nx.Graph()
    g.add_nodes_from(pp_to_bus(i) for i in net.bus.index)
    for idx, row in net.line[net.line.in_service].iterrows():
        g.add_edge(pp_to_bus(row.from_bus), pp_to_bus(row.to_bus), branch_id=pp_to_branch(idx))
    return g
