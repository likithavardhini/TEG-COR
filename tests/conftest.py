"""Shared test fixtures."""
import pytest

from src.topology.asset_mapping import reset_network


@pytest.fixture(autouse=True)
def _default_network():
    """Every test starts with the IEEE 33-bus feeder active, so a test that loads another feeder cannot leak
    its sizes into the next one through the id converters' global state."""
    reset_network()
    yield
    reset_network()
