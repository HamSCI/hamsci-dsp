"""The chirp scout's four screens and its signature match.

A streak found on the waterfall must pass four spectrum-only tests before the
scout reports it: it persists (``persistent``), it is no carrier or alias
(``artefact_reason``), it is not a published chirp (``match_key``), and it is
not one the station already rejected (``reject_match``).

The match follows wsprdaemon-server ``sigmondb.chirp.matches`` rule for rule,
with one difference: a streak or a published row without a period skips the
period test, where the server requires one.

Pure functions.  No clock reads, no I/O.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from .streaks import Streak

CARRIER_RATE_HZ_S = 200.0
ALIAS_MIN_DB = 20.0
ALIAS_PERIOD_FRAC = 0.01
ALIAS_CENTRE_TOL_HZ = 3000.0

# chirp-rules-1 [match]
MATCH = dict(centre_tol_hz=3000.0, rate_tol_frac=0.005, rate_tol_min_hz_s=500.0,
             period_tol_frac=0.01, span_overlap_min=0.5, wide_span_hz=100000.0)


@dataclass(frozen=True)
class Signature:
    """What a receiver can measure of a chirp; ``key`` names a published
    ``group_key`` or a local ``chirp_id``."""
    centre_hz: float
    rate_hz_per_s: float
    period_s: Optional[float]
    span_hz: Optional[float]
    key: str


def persistent(s: Streak, *, min_sweeps: int = 5, min_fit: float = 0.8) -> bool:
    """Enough sweeps on a good line, with a period found.  The coarse view
    passes ``min_sweeps=2``: an ionosonde sweeping every 15 minutes repeats
    only four times an hour."""
    return (s.n_sweeps >= min_sweeps and s.fit_score >= min_fit
            and s.period_s is not None)


def _sign(x: float) -> int:
    return (x > 0) - (x < 0)


def artefact_reason(s: Streak, others: Sequence[Streak], *,
                    nyquist_hz: Optional[float] = None) -> str:
    """"carrier" for a near-flat line, "alias" for the mirror image of a much
    stronger twin about the Nyquist edge, else ""."""
    if abs(s.rate_hz_per_s) < CARRIER_RATE_HZ_S:
        return "carrier"
    if nyquist_hz is None or s.period_s is None:
        return ""
    mirror = 2.0 * nyquist_hz - s.centre_hz
    for o in others:
        if o is s or o.period_s is None:
            continue
        if (o.snr_db - s.snr_db >= ALIAS_MIN_DB
                and _sign(o.rate_hz_per_s) * _sign(s.rate_hz_per_s) < 0
                and abs(o.period_s - s.period_s)
                <= ALIAS_PERIOD_FRAC * max(o.period_s, s.period_s)
                and abs(o.centre_hz - mirror) <= ALIAS_CENTRE_TOL_HZ):
            return "alias"
    return ""


def _agree(s: Streak, p: Signature, m: dict) -> bool:
    """The server's ``matches``, except that a missing period skips its test."""
    if _sign(s.rate_hz_per_s) * _sign(p.rate_hz_per_s) < 0:
        return False
    tol = max(m["rate_tol_min_hz_s"],
              m["rate_tol_frac"] * max(abs(s.rate_hz_per_s), abs(p.rate_hz_per_s)))
    if abs(s.rate_hz_per_s - p.rate_hz_per_s) > tol:
        return False
    if s.period_s is not None and p.period_s is not None:
        if abs(s.period_s - p.period_s) > m["period_tol_frac"] * max(s.period_s, p.period_s):
            return False
    wide = m["wide_span_hz"]
    if (s.span_hz is not None and p.span_hz is not None
            and s.span_hz > wide and p.span_hz > wide):
        lo = max(s.centre_hz - s.span_hz / 2, p.centre_hz - p.span_hz / 2)
        hi = min(s.centre_hz + s.span_hz / 2, p.centre_hz + p.span_hz / 2)
        return max(0.0, hi - lo) >= m["span_overlap_min"] * min(s.span_hz, p.span_hz)
    return abs(s.centre_hz - p.centre_hz) <= m["centre_tol_hz"]


def _closest(s: Streak, sigs: Sequence[Signature], m: dict) -> str:
    """Key of the matching signature nearest in centre, then in rate, then key."""
    hits = [(abs(s.centre_hz - p.centre_hz), abs(s.rate_hz_per_s - p.rate_hz_per_s), p.key)
            for p in sigs if _agree(s, p, m)]
    return min(hits)[2] if hits else ""


def match_key(s: Streak, published: Sequence[Signature], match: dict = MATCH) -> str:
    """Key of the closest published chirp the streak matches, else ""."""
    return _closest(s, published, match)


def reject_match(s: Streak, rejects: Sequence[Signature], match: dict = MATCH) -> str:
    """``chirp_id`` of the closest local reject the streak matches, else ""."""
    return _closest(s, rejects, match)
