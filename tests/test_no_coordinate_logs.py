"""A station's precise latitude and longitude never reach a log line.

The receiver position goes into these classes so they can compute paths.
Their start-up and summary lines name the 6-character Maidenhead grid
instead.  The test position is a grid centre (FN31pr), never a real
station's position.
"""
import logging

import pytest

from hamsci_dsp.geometry import grid_to_latlon

GRID = "FN31pr"
LAT, LON = grid_to_latlon(GRID)


def _coordinate_texts():
    """Each coordinate rounded and truncated to 2 decimals, signed and not."""
    out = []
    for v in (LAT, LON):
        for a in (v, abs(v)):
            out += [f"{a:.2f}", f"{int(a * 100) / 100:.2f}"]
    return out


def _assert_grid_only(text):
    assert GRID in text
    for c in _coordinate_texts():
        assert c not in text, c


def test_propagation_model_logs_the_grid(caplog):
    from hamsci_dsp.propagation.model import HFPropagationModel
    with caplog.at_level(logging.DEBUG):
        HFPropagationModel(receiver_lat=LAT, receiver_lon=LON, enable_realtime=False)
    _assert_grid_only(caplog.text)


def test_arrival_matrix_logs_the_grid(caplog):
    from hamsci_dsp.propagation.arrival_matrix import ArrivalPatternMatrix
    with caplog.at_level(logging.DEBUG):
        apm = ArrivalPatternMatrix(receiver_lat=LAT, receiver_lon=LON,
                                   sample_rate=24000, enable_iri=False)
        apm.log_matrix_summary()
    _assert_grid_only(caplog.text)


@pytest.mark.parametrize("precise", [True, False])
def test_create_solver_from_grid_logs_the_grid(caplog, precise):
    from hamsci_dsp.propagation.transmission_time import create_solver_from_grid
    kw = {"precise_lat": LAT + 0.001, "precise_lon": LON + 0.001} if precise else {}
    with caplog.at_level(logging.DEBUG):
        create_solver_from_grid(GRID, **kw)
    _assert_grid_only(caplog.text)
