"""An offset computed across a radiod restart is never applied.

2026-12-28: AC0G-B2 published -20,721 s and AI6VN +197 s after radiod
restarted, tier T6, and wspr-recorder and meteor-scatter labelled by it."""
import logging
from datetime import datetime, timezone

import pytest

from hamsci_dsp.timing import (
    MAX_APPLICABLE_OFFSET_NS, AuthoritySnapshot, acquire_anchor_utc)

NOW = 1_798_428_621.0


def _snap(offset_ns, tier="T6"):
    return AuthoritySnapshot(
        utc_published=datetime.fromtimestamp(NOW, tz=timezone.utc), a_level="A1",
        t_level_active=tier, t_level_available=[], t_level_witnesses=[],
        rtp_to_utc_offset_ns=offset_ns, sigma_ns=1000, stations_contributing=[],
        last_transition_utc=None, disagreement_flags=[])


def _anchor(offset_ns, **kw):
    return acquire_anchor_utc(
        1000, object(), lambda rtp, ci, wallclock_hint_sec=None: NOW,
        snapshot=_snap(offset_ns), now_fn=lambda: NOW, **kw)


@pytest.mark.parametrize("bad", [-20_721_061_239_602, 196_984_000_000,
                                 MAX_APPLICABLE_OFFSET_NS + 1])
def test_refused_and_reported_as_uncorrected(bad, caplog):
    with caplog.at_level(logging.WARNING):
        a = _anchor(bad)
    assert a.utc == NOW
    assert a.source == "rtp_to_utc"
    assert a.offset_ns is None and a.offset_seconds == 0.0
    assert a.timing_authority_applied() is None
    assert "REFUSED" in caplog.text


@pytest.mark.parametrize("good", [0, -22_900_000, 11_000_000,
                                  MAX_APPLICABLE_OFFSET_NS,
                                  -MAX_APPLICABLE_OFFSET_NS])
def test_ordinary_offsets_apply(good, caplog):
    a = _anchor(good)
    assert a.source == "rtp_to_utc+authority"
    assert a.offset_ns == good
    assert a.utc == pytest.approx(NOW + good / 1e9)
    assert "REFUSED" not in caplog.text


def test_wall_clock_fallback_refuses_it_too():
    a = acquire_anchor_utc(None, None, None, snapshot=_snap(-20_721_061_239_602),
                           now_fn=lambda: NOW)
    assert (a.utc, a.source) == (NOW, "wallclock_fallback")


def test_a_re_pin_refuses_it_without_logging_every_tick(caplog):
    with caplog.at_level(logging.WARNING):
        a = _anchor(-20_721_061_239_602, anchor_hint_utc=NOW)
    assert a.offset_ns is None
    assert "REFUSED" not in caplog.text


def test_no_offset_is_not_implausible():
    assert _snap(None).offset_implausible is False
