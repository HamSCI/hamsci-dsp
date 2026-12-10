import json

import pytest
from datetime import datetime, timezone

from hamsci_dsp.t6_anchor import read_t6_anchor, STALE_S

UPD_S = 1_795_000_000                                  # updated_at, whole seconds
UPD = datetime.fromtimestamp(UPD_S, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
NOW = (UPD_S + 30) * 10**9
DOC = {"schema": 1, "radiod_status": "b4-status.local", "radiod_address": "239.1.2.3",
       "anchor_input_index": 1000.5,
       "anchor_utc_ns": UPD_S * 10**9 - 10**9, "input_samprate": 129_600_000,
       "input_epoch_gps_s": 1477111949.31, "counter_epoch_id": "pair-1",
       "u_epoch_ns": 180.0, "k": 2.0, "p": None, "a_level_provenance": "measured",
       "t6_authority_state": "AUTHORITATIVE", "updated_at": UPD}


def _write(tmp_path, **over):
    p = tmp_path / "t6-anchor.json"
    p.write_text(json.dumps({**DOC, **over}))
    return p


def test_reads_and_projects_integer_ns(tmp_path):
    a = read_t6_anchor(_write(tmp_path), now_ns=NOW)
    assert a is not None
    t = a.utc_ns_at(1000.5 + 129_600_000)          # one second of input samples later
    assert isinstance(t, int) and t == a.anchor_utc_ns + 10**9


def test_stale_after_120_s(tmp_path):
    p = _write(tmp_path)
    assert read_t6_anchor(p, now_ns=(UPD_S + STALE_S - 1) * 10**9) is not None
    assert read_t6_anchor(p, now_ns=(UPD_S + STALE_S + 1) * 10**9) is None


def test_null_index_and_garbage_read_none(tmp_path):
    assert read_t6_anchor(_write(tmp_path, anchor_input_index=None), now_ns=NOW) is None
    (tmp_path / "bad.json").write_text("{")
    assert read_t6_anchor(tmp_path / "bad.json", now_ns=NOW) is None
    assert read_t6_anchor(tmp_path / "absent.json", now_ns=NOW) is None


def test_fields_and_same_run(tmp_path):
    a = read_t6_anchor(_write(tmp_path), now_ns=NOW)
    assert a.radiod_status == "b4-status.local"
    assert (a.u_epoch_ns, a.k, a.p, a.a_level_provenance) == (180.0, 2.0, None, "measured")
    assert a.counter_epoch_id == "pair-1"
    assert a.updated_at_ns == UPD_S * 10**9
    assert a.same_run(1477111949.31) and a.same_run(1477111949.7)
    assert not a.same_run(1477111950.0)            # a radiod restart moves the epoch
    assert a.same_run(1477111950.0, tol_s=1.0)


def test_projection_keeps_ns_precision_at_a_large_index(tmp_path):
    big = 87_848_356_896_000.0
    a = read_t6_anchor(_write(tmp_path, anchor_input_index=big), now_ns=NOW)
    assert a.utc_ns_at(big) == a.anchor_utc_ns
    assert a.utc_ns_at(big + 129_600) == a.anchor_utc_ns + 10**6
    assert a.utc_ns_at(big - 129_600) == a.anchor_utc_ns - 10**6


def test_bad_types_read_none(tmp_path):
    assert read_t6_anchor(_write(tmp_path, anchor_utc_ns="x"), now_ns=NOW) is None
    assert read_t6_anchor(_write(tmp_path, updated_at="yesterday"), now_ns=NOW) is None
    p = tmp_path / "list.json"
    p.write_text("[1]")
    assert read_t6_anchor(p, now_ns=NOW) is None


def test_future_stamp_is_a_clock_fault(tmp_path):
    p = _write(tmp_path)
    assert read_t6_anchor(p, now_ns=(UPD_S - 4) * 10**9) is not None
    assert read_t6_anchor(p, now_ns=(UPD_S - 6) * 10**9) is None


@pytest.mark.parametrize("over", [
    dict(u_epoch_ns=float("nan")), dict(u_epoch_ns=float("inf")), dict(u_epoch_ns=-1.0),
    dict(k=float("nan")), dict(k=float("inf")), dict(p=float("nan")), dict(p=float("inf")),
    dict(anchor_input_index=float("nan")), dict(anchor_input_index=float("inf")),
    dict(anchor_input_index=-1.0)])
def test_non_finite_or_negative_values_read_none(tmp_path, over):
    assert read_t6_anchor(_write(tmp_path, **over), now_ns=NOW) is None


def test_verified_through_and_generation_read_when_present(tmp_path):
    # hf-timestd publishes both since the CODAR diagnosis of 2026-12-10.
    p = _write(tmp_path, verified_through_utc_ns=1_800_000_123_000_000_000, anchor_generation=7)
    a = read_t6_anchor(p, now_ns=NOW)
    assert (a.verified_through_utc_ns, a.anchor_generation) == (1_800_000_123_000_000_000, 7)


def test_files_without_them_read_none_for_both(tmp_path):
    a = read_t6_anchor(_write(tmp_path), now_ns=NOW)
    assert (a.verified_through_utc_ns, a.anchor_generation) == (None, None)


@pytest.mark.parametrize("over", [{"verified_through_utc_ns": "soon"},
                                  {"anchor_generation": 1.5},
                                  {"verified_through_utc_ns": -1}])
def test_bad_verification_fields_read_none(tmp_path, over):
    assert read_t6_anchor(_write(tmp_path, **over), now_ns=NOW) is None
