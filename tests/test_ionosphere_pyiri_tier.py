"""The PyIRI tier: pyiri_grid's contract with a stand-in PyIRI, and one real run when the
`iri` extra is installed (skips otherwise)."""
import sys
import types
from datetime import date

import numpy as np
import pytest

from hamsci_dsp import ionosphere
from hamsci_dsp.ionosphere import pyiri_tier
from hamsci_dsp.ionosphere.pyiri_tier import PyIRIUnavailable, pyiri_grid, pyiri_model_label

DAY = date(2026, 11, 29)


def _fake_pyiri(monkeypatch, calls):
    """Install a stand-in PyIRI whose IRI_density_1day records its arguments and returns
    fo = lat/10 + UT and hm = 300 + lon/10, shape [N_T, N_G] as PyIRI's."""
    pkg = types.ModuleType("PyIRI")
    pkg.__version__ = "9.9.9"
    pkg.coeff_dir = "/coeff"
    ml = types.ModuleType("PyIRI.main_library")

    def IRI_density_1day(year, mth, day, aUT, alon, alat, aalt, F107, coeff_dir,
                         ccir_or_ursi=0):
        calls.append(dict(ymd=(year, mth, day), ut=np.array(aUT), lon=np.array(alon),
                          lat=np.array(alat), alt=np.array(aalt), f107=F107,
                          coeff_dir=coeff_dir, ccir_or_ursi=ccir_or_ursi))
        fo = alat[None, :] / 10.0 + aUT[:, None]
        hm = 300.0 + alon[None, :] / 10.0 + 0.0 * aUT[:, None]
        return {"fo": fo, "hm": hm}, {}, {}, {}, {}, {}, {}

    ml.IRI_density_1day = IRI_density_1day
    pkg.main_library = ml
    monkeypatch.setitem(sys.modules, "PyIRI", pkg)
    monkeypatch.setitem(sys.modules, "PyIRI.main_library", ml)


def test_the_package_exports_the_tier():
    assert ionosphere.pyiri_grid is pyiri_grid
    assert ionosphere.PyIRIUnavailable is PyIRIUnavailable


def test_without_the_extra_the_error_names_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "PyIRI", None)
    monkeypatch.setitem(sys.modules, "PyIRI.main_library", None)
    with pytest.raises(PyIRIUnavailable, match=r"hamsci-dsp\[iri\]"):
        pyiri_grid(DAY, 100.0, [0.0], [0.0], [0.0])
    with pytest.raises(ImportError):   # a subclass: `except ImportError` still catches it
        pyiri_model_label()


def test_arguments_reach_pyiri_and_the_result_is_hour_by_point(monkeypatch):
    calls = []
    _fake_pyiri(monkeypatch, calls)
    lats, lons = [-87.5, 0.0, 42.5], [-177.5, 10.0, 177.5]
    fo, hm = pyiri_grid(DAY, 101.9, lats, lons, [0, 1, 23])
    assert fo.shape == hm.shape == (3, 3)
    c = calls[0]
    assert c["ymd"] == (2026, 11, 29) and c["f107"] == 101.9 and c["coeff_dir"] == "/coeff"
    assert c["ccir_or_ursi"] == 0
    assert list(c["lat"]) == lats and list(c["lon"]) == lons   # not swapped
    assert c["alt"].size == 1
    assert fo[2, 2] == pytest.approx(4.25 + 23) and hm[0, 0] == pytest.approx(282.25)
    pyiri_grid(DAY, 101.9, lats, lons, [0], coefficients="URSI")
    assert calls[-1]["ccir_or_ursi"] == 1
    assert pyiri_model_label() == "PyIRI 9.9.9 CCIR"
    assert pyiri_model_label("URSI") == "PyIRI 9.9.9 URSI"


@pytest.mark.parametrize("kw, msg", [
    (dict(lats=[0.0, 1.0], lons=[0.0]), "same"),
    (dict(lats=[], lons=[]), "same"),
    (dict(lats=[91.0], lons=[0.0]), "outside"),
    (dict(lats=[float("nan")], lons=[0.0]), "finite"),
    (dict(hours=[24.0]), "hours_ut"),
    (dict(hours=[]), "hours_ut"),
    (dict(f107=-1.0), "f107"),
    (dict(f107=float("nan")), "f107"),
    (dict(coefficients="IRI"), "coefficients"),
])
def test_bad_input_is_refused_before_pyiri_runs(monkeypatch, kw, msg):
    calls = []
    _fake_pyiri(monkeypatch, calls)
    args = dict(lats=[0.0], lons=[0.0], hours=[0.0], f107=100.0, coefficients="CCIR")
    args.update(kw)
    with pytest.raises(ValueError, match=msg):
        pyiri_grid(DAY, args["f107"], args["lats"], args["lons"], args["hours"],
                   coefficients=args["coefficients"])
    assert calls == []


def test_real_pyiri_global_grid_is_finite_and_plausible():
    pytest.importorskip("PyIRI")
    pyiri_tier._pyiri()   # importorskip passed; the extra must load whole
    la, lo = np.meshgrid(np.arange(-87.5, 88.0, 15.0), np.arange(-177.5, 178.0, 30.0),
                         indexing="ij")
    hours = [0.0, 6.0, 12.0, 18.0]
    fo, hm = pyiri_grid(DAY, 101.9, la.ravel(), lo.ravel(), hours)
    assert fo.shape == hm.shape == (4, la.size)
    assert np.isfinite(fo).all() and np.isfinite(hm).all()
    assert 0.5 < fo.min() and fo.max() < 20.0
    assert 150.0 < hm.min() and hm.max() < 600.0
    # more solar flux, more ionisation: the global mean foF2 rises with F10.7
    fo_hi, _ = pyiri_grid(DAY, 180.0, la.ravel(), lo.ravel(), hours)
    assert fo_hi.mean() > fo.mean()
    # one hour alone gives what the same hour gives inside a day's run
    fo_one, hm_one = pyiri_grid(DAY, 101.9, la.ravel(), lo.ravel(), [12.0])
    np.testing.assert_allclose(fo_one[0], fo[2], rtol=1e-6)
    np.testing.assert_allclose(hm_one[0], hm[2], rtol=1e-6)
    assert pyiri_model_label().startswith("PyIRI 0.") and pyiri_model_label().endswith(" CCIR")
