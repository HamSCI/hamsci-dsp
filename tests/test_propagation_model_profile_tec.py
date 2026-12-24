"""The model reports the Ne profile it integrated; its delays stay identical.

On the machine that recorded the baseline the delays match to the bit.  On
another numpy build (the publish workflow's) the last bit of a float can
differ, so the check allows 1e-12 relative, a femtosecond on a delay of ms.

The baseline ``tests/golden/profile_tec_baseline.json`` came from the model
as it stood before this change, on the network-free fixtures in
``tests/profile_tec_fixtures.py``:

    PYTHONPATH=src python tests/profile_tec_fixtures.py

Regenerating it after a model change would defeat the test; don't.
"""
import json
import math

import numpy as np
import pytest

import profile_tec_fixtures as fx


@pytest.fixture
def cache_dir(tmp_path):
    return tmp_path / "iono_cache"


@pytest.fixture
def baseline_arrivals():
    return json.loads(fx.BASELINE_PATH.read_text())


def _trapezoid_tecu(alts_km, ne_m3):
    """Explicit trapezoid sum, independent of the code under test."""
    s = 0.0
    for i in range(len(alts_km) - 1):
        s += 0.5 * (ne_m3[i] + ne_m3[i + 1]) * (alts_km[i + 1] - alts_km[i]) * 1e3
    return s / 1e16


# --- identity -------------------------------------------------------------

REL = 1e-12


def test_delays_identical(cache_dir, baseline_arrivals):
    current = fx.run_cases(cache_dir)
    assert set(current) == set(baseline_arrivals)
    for key, b in baseline_arrivals.items():
        a = current[key]
        assert a["is_feasible"] == b["is_feasible"], key
        for field in ("delay_ms", "iono_delay_ms", "geometric_delay_ms"):
            x, y = a[field], b[field]
            if x is None or y is None:
                assert x is y, (key, field)
            else:
                assert math.isclose(x, y, rel_tol=REL, abs_tol=REL), (key, field, x, y)


def test_baseline_covers_both_stations_and_frequencies(baseline_arrivals):
    for scenario in fx.SCENARIOS:
        for station in ("WWV", "CHU"):
            for freq in fx.FREQS_MHZ:
                key = fx.case_key(scenario, station, freq, "1F")
                assert key in baseline_arrivals


# --- profile fields --------------------------------------------------------

def test_profile_fields_fill_from_grid(cache_dir):
    svc = fx.make_service("grid", cache_dir)
    model = fx.make_model(svc)
    pred = model.predict("WWV", 10.0, fx.T)
    feasible = [a for a in pred.arrivals if a.is_feasible]
    assert feasible
    st_lat, st_lon = model.station_locations["WWV"]
    for a in feasible:
        assert a.profile_source == "wamipe3d"
        assert a.profile_top_km == 1000.0
        exp_lat, exp_lon = model._intermediate_point(
            fx.RECEIVER[0], fx.RECEIVER[1], st_lat, st_lon,
            1.0 / (2.0 * a.mode.n_hops))
        assert (a.ref_lat, a.ref_lon) == (exp_lat, exp_lon)
        alts, ne = svc._current_grid.get_electron_density_profile(
            a.ref_lat, a.ref_lon)
        assert a.profile_vtec_tecu == pytest.approx(
            _trapezoid_tecu(alts, ne), rel=1e-9)


def test_profile_vtec_value_is_physical(cache_dir):
    # The base fixture profile is a Chapman layer with NmF2 1e12 and H 60 km;
    # its integral is near sqrt(2*pi*e) * NmF2 * H, ~24.8 TECU before the
    # small per-cell scale the grid applies.
    a = fx.make_model(fx.make_service("grid", cache_dir)).predict(
        "WWV", 10.0, fx.T).arrivals[0]
    assert 20.0 < a.profile_vtec_tecu < 35.0


def test_profile_fields_fill_from_chapman(cache_dir):
    svc = fx.make_service("chapman", cache_dir)
    a = fx.make_model(svc).predict("CHU", 5.0, fx.T).arrivals[0]
    assert a.profile_source == "chapman:giro"
    assert a.profile_top_km == 1000.0
    alts, ne = svc.get_electron_density_profile(a.ref_lat, a.ref_lon, fx.T)
    assert a.profile_vtec_tecu == pytest.approx(
        _trapezoid_tecu(alts, ne), rel=1e-9)


def test_tec_fallback_leaves_profile_none_but_fills_reflection_point(cache_dir):
    pred = fx.make_model(fx.make_service("tec_fallback", cache_dir)).predict(
        "WWV", 10.0, fx.T)
    for a in pred.arrivals:
        assert a.is_feasible
        assert a.profile_vtec_tecu is None
        assert a.profile_top_km is None
        assert a.profile_source is None
        assert a.ref_lat is not None and a.ref_lon is not None


def test_infeasible_mode_leaves_all_new_fields_none(cache_dir):
    pred = fx.make_model(fx.make_service("grid", cache_dir)).predict(
        "WWV", 40.0, fx.T)
    infeasible = [a for a in pred.arrivals if not a.is_feasible]
    assert infeasible
    for a in infeasible:
        assert (a.profile_vtec_tecu, a.profile_top_km, a.profile_source,
                a.ref_lat, a.ref_lon) == (None, None, None, None, None)


def test_mode_arrival_new_fields_default_none():
    from hamsci_dsp.propagation.model import ModeArrival, PROPAGATION_MODES

    a = ModeArrival(
        mode=PROPAGATION_MODES[0], delay_ms=1.0, geometric_delay_ms=1.0,
        iono_delay_ms=0.0, path_length_km=1.0, reflection_height_km=300.0,
        elevation_angle_deg=10.0, is_feasible=True, uncertainty_1sigma_ms=0.1)
    assert (a.profile_vtec_tecu, a.profile_top_km, a.profile_source,
            a.ref_lat, a.ref_lon) == (None, None, None, None, None)


def test_profile_path_queries_service_once_per_mode(cache_dir):
    svc = fx.make_service("grid", cache_dir)
    calls = []
    orig = svc.get_electron_density_profile_with_source

    def counting(*args, **kw):
        calls.append(args)
        return orig(*args, **kw)

    svc.get_electron_density_profile_with_source = counting
    pred = fx.make_model(svc).predict("WWV", 10.0, fx.T)
    assert len(calls) == sum(1 for a in pred.arrivals if a.is_feasible)


# --- data service source label ------------------------------------------

@pytest.mark.parametrize("point_source,expected", [
    ("giro", "chapman:giro"),
    ("iri+giro", "chapman:giro"),
    ("wamipe+giro", "chapman:giro"),
    ("wamipe", "chapman:wamipe"),
    ("iri", "chapman:iri"),
    ("fallback", "chapman:climatology"),
    ("climatological_fallback", "chapman:climatology"),
    ("default", "chapman:climatology"),
])
def test_chapman_source_label(cache_dir, point_source, expected):
    svc = fx.make_service("chapman", cache_dir, point_source=point_source)
    alts, ne, src = svc.get_electron_density_profile_with_source(40, -90, fx.T)
    assert src == expected
    a2, n2 = svc.get_electron_density_profile(40, -90, fx.T)
    assert np.array_equal(alts, a2) and np.array_equal(ne, n2)


def test_grid_source_label(cache_dir):
    svc = fx.make_service("grid", cache_dir)
    alts, ne, src = svc.get_electron_density_profile_with_source(40, -90, fx.T)
    assert src == "wamipe3d"
    a2, n2 = svc.get_electron_density_profile(40, -90, fx.T)
    assert np.array_equal(alts, a2) and np.array_equal(ne, n2)
    assert math.isclose(float(alts[-1]), 1000.0)


def test_service_without_source_call_keeps_profile_delay(cache_dir,
                                                         baseline_arrivals):
    """A duck-typed service offering only the old call must not drop to the
    TEC fallback (that would move the delay); only the label goes missing."""
    real = fx.make_service("grid", cache_dir)

    class OldService:
        def get_iono_params(self, lat, lon, utc_time=None):
            return real.get_iono_params(lat, lon, utc_time)

        def get_electron_density_profile(self, lat, lon, utc_time=None):
            return real.get_electron_density_profile(lat, lon, utc_time)

    pred = fx.make_model(OldService()).predict("WWV", 10.0, fx.T)
    for a in pred.arrivals:
        b = baseline_arrivals[fx.case_key("grid", "WWV", 10.0, a.mode.label)]
        assert a.delay_ms == b["delay_ms"]
        assert a.profile_source is None
        assert a.profile_vtec_tecu is not None and a.profile_top_km == 1000.0
