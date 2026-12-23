"""GimStore: ranked, covering, rotated GIM lookup (Task 3)."""
import logging
from datetime import datetime, timezone

import pytest

from hamsci_dsp.ionosphere.gim import RANK, GimStore
from tests.ionex_fixtures import BULGE_PEAK, write_bulge_day, write_day

UTC = timezone.utc
T357_12Z = datetime(2026, 12, 23, 12, 0, tzinfo=UTC)


def test_rank_prefers_final_then_rapid_then_cod(tmp_path):
    for prefix in ("COD0OPSP0D", "COD0OPSRAP", "IGS0OPSRAP"):
        write_day(tmp_path, prefix, day=357, value=10 * RANK.index(prefix))
    v = GimStore(tmp_path).vtec(40, -90, T357_12Z)
    assert v.product == "IGS0OPSRAP" and v.kind == "rapid" and v.age_h is None and v.sigma_tecu == 3.0


def test_gap_returns_none(tmp_path):
    write_day(tmp_path, "COD0OPSRAP", day=355, value=200)
    assert GimStore(tmp_path).vtec(40, -90, T357_12Z) is None


def test_midnight_is_covered(tmp_path):
    write_day(tmp_path, "COD0OPSP0D", day=357, value=200)
    assert GimStore(tmp_path).vtec(40, -90, datetime(2026, 12, 23, 0, 0, tzinfo=UTC)) is not None
    assert GimStore(tmp_path).vtec(40, -90, datetime(2026, 12, 24, 0, 0, tzinfo=UTC)) is not None


def test_forecast_age_and_sigma(tmp_path):
    write_day(tmp_path, "COD0OPSP1D", day=357, value=200, issued="22-DEC-26 07:23")
    v = GimStore(tmp_path).vtec(40, -90, datetime(2026, 12, 23, 6, 0, tzinfo=UTC))
    assert v.kind == "forecast" and v.age_h == pytest.approx(22.6167, abs=1e-3)
    assert v.sigma_tecu == pytest.approx(5.0 + 0.1 * 22.6167, abs=1e-3)


def test_stale_forecast_refused(tmp_path):
    write_day(tmp_path, "COD0OPSP1D", day=357, value=200, issued="21-DEC-26 07:23")
    assert GimStore(tmp_path).vtec(40, -90, datetime(2026, 12, 23, 12, 0, tzinfo=UTC)) is None   # 52.6 h > 48


def test_stale_forecast_falls_to_next_ranked(tmp_path):
    write_day(tmp_path, "COD0OPSP0D", day=357, value=100, issued="21-DEC-26 07:23")
    write_day(tmp_path, "COD0OPSP1D", day=357, value=200, issued="23-DEC-26 07:23")
    v = GimStore(tmp_path).vtec(40, -90, T357_12Z)
    assert v.product == "COD0OPSP1D"


def test_rotated_interpolation_keeps_bulge_under_sun(tmp_path):
    # Gaussian bulge peaked at lon = 15*(12 - UT_hour) (moves 15 deg/h westward); maps hourly.
    # A plain time blend of the two maps gives exp(-0.25) = 0.78 x peak at 12:30.
    write_bulge_day(tmp_path, "COD0OPSRAP", day=357)
    t = datetime(2026, 12, 23, 12, 30, tzinfo=UTC)
    peak_lon = 15 * (12 - 12.5)
    v = GimStore(tmp_path).vtec(0, peak_lon, t)
    assert v.vtec_tecu == pytest.approx(BULGE_PEAK, rel=0.03)
    assert v.map_epoch == datetime(2026, 12, 23, 12, 0, tzinfo=UTC)


def test_exact_epoch_uses_that_map_alone(tmp_path):
    write_bulge_day(tmp_path, "COD0OPSRAP", day=357)
    v = GimStore(tmp_path).vtec(0, 0.0, T357_12Z)
    assert v.vtec_tecu == pytest.approx(BULGE_PEAK, rel=0.01)


def test_nan_corner_falls_to_next_file(tmp_path):
    write_day(tmp_path, "IGS0OPSFIN", day=357, value=9999)
    write_day(tmp_path, "COD0OPSRAP", day=357, value=200)
    v = GimStore(tmp_path).vtec(40, -90, T357_12Z)
    assert v.product == "COD0OPSRAP"


def test_unrelated_files_ignored(tmp_path):
    write_day(tmp_path, "COD0OPSRAP", day=357, value=200)
    (tmp_path / "notes.txt").write_text("hi")
    (tmp_path / "IGS0OPSFIN_bad_name.INX.gz").write_bytes(b"x")
    assert GimStore(tmp_path).vtec(40, -90, T357_12Z).product == "COD0OPSRAP"


def test_bad_file_skipped_once(tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    (tmp_path / "IGS0OPSFIN_20263570000_01D_02H_GIM.INX.gz").write_bytes(b"<!DOCTYPE html>")
    write_day(tmp_path, "COD0OPSRAP", day=357, value=200)
    s = GimStore(tmp_path)
    assert s.vtec(40, -90, T357_12Z).product == "COD0OPSRAP"
    s.vtec(40, -90, T357_12Z)
    assert sum("IGS0OPSFIN" in r.message for r in caplog.records) == 1


def test_none_dir_returns_none():
    assert GimStore(None).vtec(40, -90, T357_12Z) is None


def test_new_file_seen_after_dir_change(tmp_path):
    s = GimStore(tmp_path)
    assert s.vtec(40, -90, T357_12Z) is None
    write_day(tmp_path, "COD0OPSRAP", day=357, value=200)
    assert s.vtec(40, -90, T357_12Z) is not None
