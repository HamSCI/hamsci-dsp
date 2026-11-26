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


# ── Transmitter distances: logged to the nearest 10 km ──────────────────
# Three distances to 1 km from WWV, WWVH and BPM place the receiver to a
# km or two, finer than the grid.  The log rounds them; the objects keep
# the exact distances for every calculation.

import re  # noqa: E402

# A distance names its station; other km values (the F-layer height) do not.
_KM = re.compile(r"\b(?:WWVB?|WWVH|CHU|BPM)\b\D{0,20}?(\d+(?:\.\d+)?)\s*km")


def _assert_distances_rounded(text, exact):
    logged = _KM.findall(text)
    assert len(logged) >= 3, text
    for v in logged:
        assert re.fullmatch(r"\d*0", v), (v, text)
    for d in exact:
        for form in (f"{d:.0f} km", f"{d:.1f} km"):
            if not re.fullmatch(r"\d*0 km", form):
                assert form not in text, form
    assert any(round(d) % 10 for d in exact)        # not rounded inside


def test_arrival_matrix_logs_distances_to_ten_km(caplog):
    from hamsci_dsp.propagation.arrival_matrix import ArrivalPatternMatrix
    with caplog.at_level(logging.DEBUG):
        apm = ArrivalPatternMatrix(receiver_lat=LAT, receiver_lon=LON,
                                   sample_rate=24000, enable_iri=False)
    _assert_distances_rounded(caplog.text, apm.great_circle_distances.values())


def test_transmission_time_solver_logs_distances_to_ten_km(caplog):
    from hamsci_dsp.propagation.transmission_time import TransmissionTimeSolver
    with caplog.at_level(logging.DEBUG):
        s = TransmissionTimeSolver(receiver_lat=LAT, receiver_lon=LON,
                                   enable_dynamic_ionosphere=False)
    _assert_distances_rounded(caplog.text, s.station_distances.values())


def test_km_for_log_rounds_to_ten():
    from hamsci_dsp.geometry import km_for_log
    assert km_for_log(2134.6) == 2130
    assert km_for_log(2135.2) == 2140
    assert isinstance(km_for_log(11510.4), int)
