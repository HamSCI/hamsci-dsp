"""The A0 coast seen from the client side (Michael's decisions of 2026-12-15).

hf-timestd publishes an A0 coast when a station with no GPSDO loses its last
time source: no tier, the last offset held, clock_state "holdover", time_method
"hamsci:internal-oscillator-coast" and a U that grows.

- I3: a client USES the coasted labels.  offset_usable is True for a coast, and
  the client's timing blocks carry the coast's U, clock_state and coast block.
  A stale or absent authority still reads as unusable.
- M1: one growth convention.  A drift rate is a standard uncertainty (1 sigma);
  U (k = 2) grows at k x rate.  T1 and the A0 coast share holdover_growth_ns.
- M3: the snapshot history gains the coast fields, with migration.
"""
import json
import math
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from hamsci_dsp.timing import (
    A0_COAST_METHOD,
    STANDARD_TIMING_KEYS,
    TIME_COVERAGE_FACTOR,
    AuthorityReader,
    acquire_anchor_utc,
    coast_uncertainty_ns,
    holdover_growth_ns,
    standalone_timing_authority,
    standard_timing,
    sysclock_timing_authority,
)

_NOW = datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc)

_COAST_BLOCK = {
    "from_tier": "T3", "since_utc": "2026-12-15T11:00:00.000000Z",
    "elapsed_s": 3600.0, "rate_ppm": 2.0, "rate_source": "unmeasured",
    "rate_learned_utc": None, "rate_age_s": None, "u_at_loss_ns": 2_000_000,
}


def _coast_payload(**overrides):
    base = {
        "schema": "v1",
        "utc_published": _NOW.isoformat(),
        "a_level": "A0",
        "t_level_active": None,
        "t_level_available": [],
        "t_level_witnesses": [],
        "rtp_to_utc_offset_ns": 1_234_567,
        "sigma_ns": None,
        "stations_contributing": [],
        "last_transition_utc": _NOW.isoformat(),
        "disagreement_flags": [],
        "governor_radiod": "AC0G-ND-status.local",
        "time_uncertainty_ns": 2_000_000 + 14_400_000,
        "time_coverage_factor": 2,
        "time_source": "TERRESTRIAL_RADIO",
        "clock_state": "holdover",
        "time_method": A0_COAST_METHOD,
        "frequency_source": "INTERNAL_OSCILLATOR",
        "frequency_provenance": "assumed",
        "time_floor_source": "method",
        "traceability_ref": None,
        "coast": dict(_COAST_BLOCK),
    }
    base.update(overrides)
    return base


def _read(tmp_path, payload, now=_NOW):
    p = tmp_path / "authority.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    return AuthorityReader(path=p, now_fn=lambda: now).read()


# ── I3: a coast published by hf-timestd is usable ──────────────────────────

def test_a_coast_is_usable_and_says_so(tmp_path):
    snap = _read(tmp_path, _coast_payload())
    assert snap is not None
    assert snap.t_level_active is None
    assert snap.coasting
    assert snap.offset_usable
    assert snap.coast == _COAST_BLOCK


def test_a_stale_coast_is_refused_as_before(tmp_path):
    later = _NOW + timedelta(seconds=61)
    assert _read(tmp_path, _coast_payload(), now=later) is None


def test_no_tier_without_the_coast_markers_stays_unusable(tmp_path):
    """An offset with no tier and no coast declaration is not a coast: an older
    producer, or a T0 station, publishes nothing a client may apply."""
    for drop in ("coast", "clock_state", "time_method"):
        payload = _coast_payload()
        del payload[drop]
        snap = _read(tmp_path, payload)
        assert not snap.coasting, drop
        assert not snap.offset_usable, drop
    snap = _read(tmp_path, _coast_payload(clock_state="free-run"))
    assert not snap.offset_usable
    snap = _read(tmp_path, _coast_payload(time_method="hamsci:none"))
    assert not snap.offset_usable


def test_a_coast_with_no_offset_is_unusable(tmp_path):
    snap = _read(tmp_path, _coast_payload(rtp_to_utc_offset_ns=None))
    assert not snap.offset_usable


def test_a_malformed_coast_block_is_no_coast(tmp_path):
    snap = _read(tmp_path, _coast_payload(coast="yes"))
    assert snap is not None and snap.coast is None and not snap.offset_usable


def test_the_anchor_applies_the_coasted_offset(tmp_path):
    snap = _read(tmp_path, _coast_payload())
    a = acquire_anchor_utc(first_rtp=1, channel_info=object(),
                           rtp_to_utc=lambda r, c, wallclock_hint_sec=None: 1_700_000_000.0,
                           snapshot=snap)
    assert a.source == "rtp_to_utc+authority"
    assert a.offset_ns == 1_234_567
    assert abs(a.utc - (1_700_000_000.0 + 0.001234567)) < 1e-9


def test_the_record_block_carries_the_coast(tmp_path):
    block = _read(tmp_path, _coast_payload()).to_timing_authority(client_radiod="x")
    assert block["source"] == "hf-timestd-authority"
    assert block["t_level_active"] is None
    assert block["rtp_to_utc_offset_ns"] == 1_234_567
    assert block["clock_state"] == "holdover"
    assert block["time_method"] == A0_COAST_METHOD
    assert block["time_uncertainty_ns"] == 16_400_000
    assert block["frequency_source"] == "INTERNAL_OSCILLATOR"
    assert block["coast"] == _COAST_BLOCK


def test_the_applied_block_carries_the_coast(tmp_path):
    snap = _read(tmp_path, _coast_payload())
    a = acquire_anchor_utc(first_rtp=1, channel_info=object(),
                           rtp_to_utc=lambda r, c, wallclock_hint_sec=None: 1_700_000_000.0,
                           snapshot=snap)
    block = a.timing_authority_applied(client_radiod="x",
                                       now_fn=lambda: _NOW.timestamp())
    assert block is not None
    assert block["tier"] is None
    assert block["clock_state"] == "holdover"
    assert block["time_method"] == A0_COAST_METHOD
    assert block["time_uncertainty_ns"] == 16_400_000
    assert block["coast"] == _COAST_BLOCK


def test_the_block_shapes_stay_uniform(tmp_path):
    """Every client writes one key set whether or not hf-timestd is there."""
    live = _read(tmp_path, _coast_payload()).to_timing_authority()
    alone = standalone_timing_authority()
    assert set(live) == set(alone)
    for k in (*STANDARD_TIMING_KEYS, "coast"):
        assert alone[k] is None, k
    assert set(alone) <= set(sysclock_timing_authority(tracking_csv="garbage"))


def test_a_locked_snapshot_block_carries_its_standard_fields(tmp_path):
    payload = _coast_payload(t_level_active="T3", clock_state="locked",
                             time_method="hamsci:broadcast-time-signal",
                             time_uncertainty_ns=2_000_000)
    del payload["coast"]
    snap = _read(tmp_path, payload)
    assert snap.offset_usable and not snap.coasting
    block = snap.to_timing_authority()
    assert (block["clock_state"], block["time_uncertainty_ns"], block["coast"]) == (
        "locked", 2_000_000, None)


# ── M1: one growth convention, k x rate ─────────────────────────────────────

def test_the_coverage_factor_is_two():
    assert TIME_COVERAGE_FACTOR == 2
    assert standard_timing(t_level="T2", a_level="A0", a_level_provenance=None,
                           sigma_ns=0)["time_coverage_factor"] == TIME_COVERAGE_FACTOR


def test_growth_is_the_standard_rate_times_the_coast():
    # 2 ppm for an hour is 7.2 ms of standard uncertainty ...
    assert holdover_growth_ns(2.0, 3600.0) == pytest.approx(7_200_000.0)
    # ... and an expanded U that grows 14.4 ms an hour.
    assert coast_uncertainty_ns(0, (2.0, 3600.0)) == 14_400_000


def test_coast_u_starts_from_u_last_and_adds_k_times_each_segment():
    # a measured 0.1 ppm for a day, then the 2 ppm stand-in for an hour
    u = coast_uncertainty_ns(1_000_000, (0.1, 86_400.0), (2.0, 3600.0))
    assert u == 1_000_000 + round(2 * (0.1e-6 * 86_400.0 + 2.0e-6 * 3600.0) * 1e9)


def test_growth_refuses_what_measures_nothing():
    for rate, s in ((math.nan, 1.0), (1.0, math.nan), (math.inf, 1.0), (1.0, math.inf)):
        assert math.isnan(holdover_growth_ns(rate, s)), (rate, s)
        assert coast_uncertainty_ns(0, (rate, s)) is None
    assert holdover_growth_ns(2.0, -5.0) == 0.0     # a coast never shrinks U
    assert coast_uncertainty_ns(None, (2.0, 1.0)) is None
    assert coast_uncertainty_ns(math.nan, (2.0, 1.0)) is None
    assert coast_uncertainty_ns(5, ) == 5


def test_t1_grows_at_k_times_the_rate_through_the_shared_function():
    """T1 adds the standard growth to its floor (u_B) and doubles u_c, so after
    a long coast its U rises at 2 x rate, the same slope as the A0 coast."""
    def u(coast_s):
        return standard_timing(t_level="T1", a_level="A1", a_level_provenance=None,
                               sigma_ns=0, coasting_from="T3", coast_s=coast_s,
                               holdover_rate_ppm=2.0)["time_uncertainty_ns"]
    assert u(3600.0) == round(2 * (1_000_000 + holdover_growth_ns(2.0, 3600.0)))
    assert u(7200.0) - u(3600.0) == coast_uncertainty_ns(0, (2.0, 3600.0))


# ── M3: the snapshot history keeps the coast ────────────────────────────────

_COAST_COLUMNS = {
    "time_uncertainty_ns": 16_400_000,
    "clock_state": "holdover",
    "time_method": A0_COAST_METHOD,
    "coast_from_tier": "T3",
    "coast_since_utc": "2026-12-15T11:00:00.000000Z",
    "coast_elapsed_s": 3600.0,
    "coast_rate_ppm": 2.0,
    "coast_rate_source": "unmeasured",
    "coast_rate_learned_utc": None,
    "coast_rate_age_s": None,
    "coast_u_at_loss_ns": 2_000_000,
}


def test_the_coast_columns_round_trip(tmp_path):
    from hamsci_dsp.io.authority_snapshot_store import AuthoritySnapshotStore, COLUMNS
    assert set(_COAST_COLUMNS) <= set(COLUMNS)
    db = tmp_path / "authority_history.db"
    with AuthoritySnapshotStore(db) as store:
        store.insert({"utc_published": "2026-12-15T12:00:00Z", **_COAST_COLUMNS})
    conn = sqlite3.connect(db)
    names = list(_COAST_COLUMNS)
    row = conn.execute(f"SELECT {','.join(names)} FROM authority_snapshot").fetchone()
    assert dict(zip(names, row)) == _COAST_COLUMNS
    decl = {r[1]: r[2] for r in conn.execute("PRAGMA table_info(authority_snapshot)")}
    assert (decl["time_uncertainty_ns"], decl["coast_u_at_loss_ns"]) == ("INTEGER", "INTEGER")
    assert (decl["coast_elapsed_s"], decl["coast_rate_ppm"], decl["coast_rate_age_s"]) == (
        "REAL", "REAL", "REAL")
    assert (decl["clock_state"], decl["coast_rate_source"]) == ("TEXT", "TEXT")


def test_a_db_from_before_the_coast_gains_its_columns_and_keeps_its_rows(tmp_path):
    from hamsci_dsp.io.authority_snapshot_store import (
        AuthoritySnapshotStore, COLUMNS, _column_sql)
    db = tmp_path / "authority_history.db"
    old_cols = [c for c in COLUMNS if c not in _COAST_COLUMNS]
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE authority_snapshot (" +
                 ", ".join(_column_sql(c) for c in old_cols) + ")")
    conn.execute("INSERT INTO authority_snapshot (utc_published, a_level, t3_offset_ms) "
                 "VALUES ('2026-12-14T00:00:00Z', 'A0', 1.5)")
    conn.commit()
    conn.close()
    with AuthoritySnapshotStore(db) as store:
        store.insert({"utc_published": "2026-12-15T00:00:00Z", "a_level": "A0",
                      **_COAST_COLUMNS})
    conn = sqlite3.connect(db)
    assert conn.execute(
        "SELECT utc_published, clock_state, coast_rate_ppm, t3_offset_ms "
        "FROM authority_snapshot ORDER BY utc_published").fetchall() == [
            ("2026-12-14T00:00:00Z", None, None, 1.5),
            ("2026-12-15T00:00:00Z", "holdover", 2.0, None)]
