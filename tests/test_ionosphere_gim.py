"""GimStore: ranked, covering, rotated GIM lookup (Task 3)."""
import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from hamsci_dsp.ionosphere import gim as gim_mod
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


# -- thread safety and caching contract -----------------------------------
DAYS = list(range(348, 358))   # 10 day files, more than the cache holds


def _t(day):
    return datetime(2026, 12, 23 - (357 - day), 12, 0, tzinfo=UTC)


@pytest.fixture
def slow_parser(monkeypatch):
    """Real parser, but construction sleeps 50 ms and is counted per path."""
    counts = {}
    real = gim_mod.IONEXParser

    def wrapper(path):
        counts[Path(path)] = counts.get(Path(path), 0) + 1
        time.sleep(0.05)
        return real(path)

    monkeypatch.setattr(gim_mod, "IONEXParser", wrapper)
    return counts


def _run_threads(n, fn):
    barrier, errors, out = threading.Barrier(n), [], []

    def work(k):
        try:
            barrier.wait()
            out.append(fn(k))
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    ths = [threading.Thread(target=work, args=(k,)) for k in range(n)]
    [th.start() for th in ths]
    [th.join() for th in ths]
    return out, errors


def test_concurrent_calls_parse_once(tmp_path, slow_parser):
    write_day(tmp_path, "COD0OPSRAP", day=357, value=200)
    s = GimStore(tmp_path)
    out, errors = _run_threads(8, lambda k: s.vtec(40, -90, T357_12Z))
    assert not errors and len(out) == 8
    assert all(v == out[0] and v.vtec_tecu == pytest.approx(20.0) for v in out)
    assert list(slow_parser.values()) == [1]


def test_concurrent_calls_keep_cache_capped(tmp_path, slow_parser):
    for d in DAYS[:9]:
        write_day(tmp_path, "COD0OPSRAP", day=d, value=10 * (d - 347))
    s = GimStore(tmp_path)
    out, errors = _run_threads(
        9, lambda k: (DAYS[k], s.vtec(40, -90, _t(DAYS[k])).vtec_tecu))
    assert not errors
    assert all(v == pytest.approx(float(d - 347)) for d, v in out)
    assert len(s._cache) <= 8


def test_lru_caps_at_eight_and_evicts_least_recent(tmp_path):
    for d in DAYS:
        write_day(tmp_path, "COD0OPSRAP", day=d, value=10)
    s = GimStore(tmp_path)
    for d in DAYS[:8]:
        s.vtec(40, -90, _t(d))
    assert len(s._cache) == 8
    s.vtec(40, -90, _t(DAYS[0]))          # touch the oldest: day 348 is now most recent
    s.vtec(40, -90, _t(DAYS[8]))          # ninth file evicts the least recent: day 349
    names = {k[0].name for k in s._cache}
    assert len(s._cache) == 8
    assert any("2026348" in n for n in names) and not any("2026349" in n for n in names)


def test_unchanged_dir_is_not_relisted(tmp_path, monkeypatch):
    write_day(tmp_path, "COD0OPSRAP", day=357, value=200)
    calls = []
    real = Path.iterdir
    monkeypatch.setattr(Path, "iterdir", lambda self: (calls.append(1), real(self))[1])
    s = GimStore(tmp_path)
    for _ in range(3):
        s.vtec(40, -90, T357_12Z)
    assert len(calls) == 1


def test_file_replaced_in_place_is_reparsed(tmp_path):
    p = write_day(tmp_path, "COD0OPSRAP", day=357, value=200)
    s = GimStore(tmp_path)
    assert s.vtec(40, -90, T357_12Z).vtec_tecu == pytest.approx(20.0)
    write_day(tmp_path, "COD0OPSRAP", day=357, value=300)
    st = os.stat(p)
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert s.vtec(40, -90, T357_12Z).vtec_tecu == pytest.approx(30.0)
