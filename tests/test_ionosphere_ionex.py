"""hamsci_dsp.ionosphere.ionex — IONEX GIM parser (moved from hf-timestd).

Split design §5.2: `ionex_parser` moves to hamsci-dsp verbatim (stdlib +
numpy only).  The synthetic-file test here is new coverage — the parser
previously had only ownership/caching tests in its consumer.
"""
from datetime import datetime, timedelta, timezone

import pytest

from hamsci_dsp.ionosphere.ionex import IONEXParser
from ionex_fixtures import make_ionex

# A minimal, well-formed IONEX file: 2.5°-lat / 5°-lon grid over a tiny
# span, two epochs two hours apart, constant TEC per map (10.0 and 20.0
# TECU — IONEX stores 0.1-TECU integers).
_HEADER = """\
     1.0            IONOSPHERE MAPS     GPS                 IONEX VERSION / TYPE
    87.5 -87.5  -2.5                                        LAT1 / LAT2 / DLAT
  -180.0 180.0   5.0                                        LON1 / LON2 / DLON
                                                            END OF HEADER
"""


def _tec_map(epoch: str, tec_units: int) -> str:
    lines = [f"     1                                                      START OF TEC MAP\n",
             f"  {epoch}                        EPOCH OF CURRENT MAP\n"]
    lat = 87.5
    while lat >= -87.5:
        lines.append(
            f"  {lat:6.1f}-180.0 180.0   5.0 450.0                        LAT/LON1/LON2/DLON/H\n")
        row = ("%5d" % tec_units) * 16
        for _ in range(5):   # 73 lon points → 5 lines of 16 (last partial ok)
            lines.append(row + "\n")
        lat -= 2.5
    lines.append("     1                                                      END OF TEC MAP\n")
    return "".join(lines)


@pytest.fixture()
def ionex_file(tmp_path):
    p = tmp_path / "IGS0OPSFIN_20260740000_01D_02H_GIM.INX"
    p.write_text(
        _HEADER
        + _tec_map("2026     3    15    12     0     0", 100)   # 10.0 TECU
        + _tec_map("2026     3    15    14     0     0", 200))  # 20.0 TECU
    return p


class TestParse:
    def test_two_maps_parsed(self, ionex_file):
        p = IONEXParser(ionex_file)
        assert len(p.maps) == 2

    def test_interpolates_constant_map(self, ionex_file):
        p = IONEXParser(ionex_file)
        v = p.interpolate(40.0, -95.0, datetime(2026, 3, 15, 12, 0, 0))
        assert v == pytest.approx(10.0, abs=0.2)

    def test_time_interpolation_between_epochs(self, ionex_file):
        p = IONEXParser(ionex_file)
        v = p.interpolate(40.0, -95.0, datetime(2026, 3, 15, 13, 0, 0))
        assert v == pytest.approx(15.0, abs=0.4)  # halfway 10 → 20 TECU

    def test_no_maps_returns_none(self, tmp_path):
        p = object.__new__(IONEXParser)
        p.maps = []
        assert p.interpolate(0.0, 0.0, datetime(2026, 1, 1)) is None


class TestFileSemantics:
    def test_exponent_respected(self, tmp_path):
        a = IONEXParser(make_ionex(tmp_path / "a", exponent=-1, value=200))
        b = IONEXParser(make_ionex(tmp_path / "b", exponent=0, value=20))
        t = a.epochs[1]
        assert a.interpolate(40, -90, t) == pytest.approx(20.0)
        assert b.interpolate(40, -90, t) == pytest.approx(20.0)

    def test_9999_is_no_value(self, tmp_path):
        p = IONEXParser(make_ionex(tmp_path / "c", exponent=-1, value=9999))
        assert p.interpolate(40, -90, p.epochs[1]) is None

    def test_outside_span_is_none_not_clamped(self, tmp_path):
        p = IONEXParser(make_ionex(tmp_path / "d", exponent=-1, value=200))
        assert p.interpolate(40, -90, p.epochs[-1] + timedelta(minutes=1)) is None
        assert p.interpolate(40, -90, p.epochs[0] - timedelta(minutes=1)) is None
        assert p.covers(p.epochs[0]) and p.covers(p.epochs[-1])

    def test_header_fields(self, tmp_path):
        p = IONEXParser(make_ionex(tmp_path / "e", exponent=-1, value=200))
        assert p.interval_s == 3600 and p.exponent == -1
        assert p.issued == datetime(2026, 12, 23, 7, 23, tzinfo=timezone.utc)
        assert p.epochs[0] == datetime(2026, 12, 23, 0, 0, tzinfo=timezone.utc)
        assert p.epochs == sorted(p.epochs) and len(p.epochs) == 3

    def test_dateline_longitudes(self, tmp_path):
        p = IONEXParser(make_ionex(tmp_path / "f", exponent=-1, value=200))
        for lon in (-179.9, 179.9, 180.0, 180.1, -180.0):
            assert p.interpolate(0, lon, p.epochs[1]) == pytest.approx(20.0)

    def test_value_at_dateline_blends_across_seam(self, tmp_path):
        p = IONEXParser(make_ionex(tmp_path / "g", exponent=-1, value=200))
        for lon in (-179.9, 180.0, 180.1, -180.0, 540.0):
            assert p.value_at(1, 10.0, lon) == pytest.approx(20.0)

    def test_value_at_nan_corner_is_none(self, tmp_path):
        p = IONEXParser(make_ionex(tmp_path / "h", exponent=-1, value=200))
        lat_grid, lon_grid, tec = p.map_at(1)
        assert not (tec != tec).any()
        i = int(abs(lat_grid - 40).argmin())
        j = int(abs(lon_grid - -90).argmin())
        p.maps[1][3][i, j] = float("nan")
        assert p.value_at(1, 41.0, -89.0) is None
        assert p.value_at(1, -40.0, 100.0) == pytest.approx(20.0)

    def test_map_at_marks_9999_nan(self, tmp_path):
        p = IONEXParser(make_ionex(tmp_path / "i", exponent=-1, value=9999))
        _, _, tec = p.map_at(0)
        assert (tec != tec).all()

    def test_time_blend_between_maps(self, tmp_path):
        p = IONEXParser(make_ionex(tmp_path / "j", values=[100, 200, 300]))
        t = p.epochs[0] + timedelta(minutes=30)
        assert p.interpolate(20, 20, t) == pytest.approx(15.0)
        assert p.interpolate(20, 20, t.replace(tzinfo=None)) == pytest.approx(15.0)


def test_latitude_varying_map_keeps_north_north_and_south_south(tmp_path):
    """The file lists latitudes north to south; the parser flips the axis.

    TEC rises with latitude (10 + lat/10 TECU: 18 at +80, 2 at -80), so a
    flipped latitude axis returns 2 at +80 and 18 at -80.  The mirrored
    values fail both assertions.
    """
    path = make_ionex(tmp_path, exponent=-1, n_maps=1,
                      grid_fn=lambda k, lat, lon: round((10.0 + lat / 10.0) * 10))
    p = IONEXParser(path)
    t = datetime(2026, 12, 23, 0, 0, tzinfo=timezone.utc)
    assert p.interpolate(80.0, 0.0, t) == pytest.approx(18.0, abs=1e-6)
    assert p.interpolate(-80.0, 0.0, t) == pytest.approx(2.0, abs=1e-6)
    assert p.interpolate(80.0, 0.0, t) > p.interpolate(-80.0, 0.0, t)
