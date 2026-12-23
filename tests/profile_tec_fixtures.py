"""Deterministic propagation-model fixtures for the profile-TEC tests (Task 5).

A real ``IonoDataService`` with every network path closed off: no background
thread, no GIRO, no WAM-IPE fetch, no IRI.  ``get_iono_params`` returns one
fixed point, and the grid (when present) carries a fixed 3D Ne profile that
varies a little with latitude and longitude, so a lookup at the wrong
reflection point would change the delay.

Three scenarios:

* ``grid``         -- the WAM-IPE grid answers the profile lookup;
* ``chapman``      -- no grid; the service builds a Chapman profile from the
                      fixed point (source ``iri+giro``);
* ``tec_fallback`` -- the grid's profile lookup raises, so the model falls
                      back to its TEC approximation.

Run as a script, this module writes ``tests/golden/profile_tec_baseline.json``
from whatever ``hamsci_dsp`` it imports.  The committed baseline came from
the model as it stood before Task 5 touched ``propagation/model.py``
(commit a860ae1, identical to origin/main for that file):

    PYTHONPATH=src python tests/profile_tec_fixtures.py

Never regenerate it after changing the model: the bit-identity test exists to
catch exactly that change.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

T = datetime(2026, 12, 23, 18, 0, 0, tzinfo=timezone.utc)
RECEIVER = (38.92, -92.13)
STATIONS = ("WWV", "CHU")
FREQS_MHZ = (5.0, 10.0)
SCENARIOS = ("grid", "chapman", "tec_fallback")
BASELINE_PATH = Path(__file__).parent / "golden" / "profile_tec_baseline.json"

GRID_LATS = np.arange(-90.0, 90.0 + 2.5, 2.5)
GRID_LONS = np.arange(0.0, 360.0, 5.0)
GRID_ALTS = np.arange(80.0, 1000.0 + 5.0, 5.0)


def _base_profile() -> np.ndarray:
    """Chapman F2 layer, NmF2 1e12 m^-3 at 300 km, H 60 km."""
    z = (GRID_ALTS - 300.0) / 60.0
    return 1e12 * np.exp(0.5 * (1.0 - z - np.exp(-z)))


def make_grid():
    from hamsci_dsp.ionosphere.data_service import IonoGrid

    nlat, nlon = len(GRID_LATS), len(GRID_LONS)
    ii, jj = np.meshgrid(np.arange(nlat), np.arange(nlon), indexing="ij")
    scale = 1.0 + 0.002 * ii + 0.001 * jj
    ne3d = scale[:, :, None] * _base_profile()[None, None, :]
    return IonoGrid(
        timestamp=T,
        source="wamipe",
        lats=GRID_LATS.copy(),
        lons=GRID_LONS.copy(),
        hmF2=np.full((nlat, nlon), 300.0),
        NmF2=np.full((nlat, nlon), 1e12),
        TEC=np.full((nlat, nlon), 20.0),
        altitudes=GRID_ALTS.copy(),
        Ne_3d=ne3d,
    )


class _RaisingGrid:
    """A grid whose profile lookup fails, forcing the TEC fallback."""

    def get_electron_density_profile(self, lat, lon):
        raise RuntimeError("profile lookup failed (fixture)")


def fixed_point(lat, lon, source="iri+giro"):
    from hamsci_dsp.ionosphere.data_service import IonoGridPoint

    return IonoGridPoint(
        latitude=lat, longitude=lon, timestamp=T,
        hmF2_km=300.0, NmF2_m3=1e12, foF2_MHz=float(np.sqrt(1e12 / 1.24e10)),
        TEC_TECU=20.0, hmE_km=110.0, source=source,
    )


def make_service(scenario: str, cache_dir, point_source: str = "iri+giro"):
    """A network-free IonoDataService for ``scenario``."""
    from hamsci_dsp.ionosphere.data_service import IonoDataService

    svc = IonoDataService(
        cache_dir=str(cache_dir), enable_wamipe=False, enable_giro=False,
        enable_iri_fallback=False,
    )
    svc.get_iono_params = lambda lat, lon, utc_time=None: fixed_point(
        lat, lon, point_source)
    if scenario == "grid":
        svc._current_grid = make_grid()
    elif scenario == "chapman":
        svc._current_grid = None
    elif scenario == "tec_fallback":
        svc._current_grid = _RaisingGrid()
    else:
        raise ValueError(scenario)
    return svc


def make_model(service):
    from hamsci_dsp.propagation.model import HFPropagationModel

    model = HFPropagationModel(
        receiver_lat=RECEIVER[0], receiver_lon=RECEIVER[1],
        enable_realtime=True, enable_cache=False,
    )
    model._iono_service = service
    return model


def case_key(scenario, station, freq, label):
    return f"{scenario}/{station}/{freq!r}/{label}"


def run_cases(cache_dir) -> dict:
    """Every arrival (feasible or not) of every scenario/station/frequency."""
    out = {}
    for scenario in SCENARIOS:
        model = make_model(make_service(scenario, cache_dir))
        for station in STATIONS:
            for freq in FREQS_MHZ:
                pred = model.predict(station, freq, T)
                for a in pred.arrivals:
                    out[case_key(scenario, station, freq, a.mode.label)] = {
                        "delay_ms": a.delay_ms,
                        "iono_delay_ms": a.iono_delay_ms,
                        "geometric_delay_ms": a.geometric_delay_ms,
                        "is_feasible": a.is_feasible,
                    }
    return out


def main(argv):
    import tempfile

    with tempfile.TemporaryDirectory(dir=argv[1] if len(argv) > 1 else None) as d:
        cases = run_cases(d)
    # json writes floats with repr(), which round-trips exactly.
    BASELINE_PATH.write_text(json.dumps(cases, indent=1, sort_keys=True) + "\n")
    print(f"wrote {len(cases)} arrivals to {BASELINE_PATH}")


if __name__ == "__main__":
    main(sys.argv)
