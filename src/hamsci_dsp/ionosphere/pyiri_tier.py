"""PyIRI tier: foF2 and hmF2 on many points at once, for whole UTC days.

PyIRI (NASA, PyPI ``PyIRI``) re-implements IRI in pure Python.  It needs only
the day's F10.7 as a solar input, reads no ``apf107.dat`` and needs no Fortran,
and it evaluates a whole global grid for a whole day in one call.  The
point-by-point tiers in ``model.IonosphericModel`` (IRI-2020, IRI-2016, IONEX,
parametric, static) answer one (time, place) at a time; this tier answers a
grid.  wd30's hourly ``iono_model_hourly`` job and the maps consume it.

Install with the optional extra ``hamsci-dsp[iri]``.  Nothing here imports
PyIRI until a function needs it, so ``hamsci_dsp.ionosphere`` imports without
the extra; a call then raises ``PyIRIUnavailable`` naming the extra.

The method follows the one-day teaser (hamsci tasks/iono-teaser/build.py):
``PyIRI.main_library.IRI_density_1day`` with that day's observed F10.7, CCIR
foF2 coefficients unless asked for URSI.
"""
from __future__ import annotations

from datetime import date
from typing import Sequence, Tuple

import numpy as np

# PyIRI's ccir_or_ursi switch, by name.
FOF2_COEFFICIENTS = {"CCIR": 0, "URSI": 1}
# IRI_density_1day wants at least one altitude; foF2 and hmF2 do not depend on it.
_ALT_KM = np.array([300.0])


class PyIRIUnavailable(ImportError):
    """PyIRI is not installed: install hamsci-dsp[iri]."""


def _pyiri():
    try:
        import PyIRI  # type: ignore
        import PyIRI.main_library as ml  # type: ignore
    except ImportError as e:
        raise PyIRIUnavailable(
            "PyIRI is not installed; install the optional extra: "
            "pip install 'hamsci-dsp[iri]' (%s)" % e) from e
    return PyIRI, ml


def pyiri_version() -> str:
    """The installed PyIRI's version string.  Raises PyIRIUnavailable."""
    PyIRI, _ = _pyiri()
    return str(getattr(PyIRI, "__version__", "unknown"))


def pyiri_model_label(coefficients: str = "CCIR") -> str:
    """What a consumer records as the model, e.g. 'PyIRI 0.1.7 CCIR'."""
    if coefficients not in FOF2_COEFFICIENTS:
        raise ValueError("coefficients must be one of %s" % sorted(FOF2_COEFFICIENTS))
    return "PyIRI %s %s" % (pyiri_version(), coefficients)


def pyiri_grid(day: date, f107: float, lats: Sequence[float], lons: Sequence[float],
               hours_ut: Sequence[float], coefficients: str = "CCIR",
               ) -> Tuple[np.ndarray, np.ndarray]:
    """foF2 (MHz) and hmF2 (km) from PyIRI at each point and UT hour of one day.

    day       the UTC day.
    f107      the F10.7 index PyIRI runs on, in sfu (the caller picks it: the
              teaser and wd30's job use GFZ's observed F10.7 for that day).
    lats,
    lons      one entry per point, degrees, equal length (a flattened grid).
    hours_ut  UT hours of `day`, each in [0, 24).

    Returns (fof2_mhz, hmf2_km), float64 arrays of shape [len(hours_ut), n_points],
    rows in the order of hours_ut and columns in the order of the points.  PyIRI's
    values pass through unchanged; a caller that publishes them checks them first.
    Raises PyIRIUnavailable without the extra, ValueError on bad input.
    """
    lat = np.asarray(lats, dtype=float).ravel()
    lon = np.asarray(lons, dtype=float).ravel()
    ut = np.asarray(hours_ut, dtype=float).ravel()
    if lat.shape != lon.shape or lat.size == 0:
        raise ValueError("lats and lons need the same, non-zero length (got %d and %d)"
                         % (lat.size, lon.size))
    if not (np.isfinite(lat).all() and np.isfinite(lon).all()):
        raise ValueError("lats and lons must be finite")
    if np.abs(lat).max() > 90.0:
        raise ValueError("a latitude lies outside [-90, 90]")
    if ut.size == 0 or not np.isfinite(ut).all() or ut.min() < 0.0 or ut.max() >= 24.0:
        raise ValueError("hours_ut needs at least one hour, each in [0, 24)")
    f107 = float(f107)
    if not (np.isfinite(f107) and f107 > 0.0):
        raise ValueError("f107 must be a positive number of sfu (got %r)" % (f107,))
    if coefficients not in FOF2_COEFFICIENTS:
        raise ValueError("coefficients must be one of %s" % sorted(FOF2_COEFFICIENTS))
    PyIRI, ml = _pyiri()
    F2 = ml.IRI_density_1day(day.year, day.month, day.day, ut, lon, lat, _ALT_KM,
                             f107, PyIRI.coeff_dir,
                             ccir_or_ursi=FOF2_COEFFICIENTS[coefficients])[0]
    shape = (ut.size, lat.size)
    fof2 = np.asarray(F2["fo"], dtype=float).reshape(shape)
    hmf2 = np.asarray(F2["hm"], dtype=float).reshape(shape)
    return fof2, hmf2
