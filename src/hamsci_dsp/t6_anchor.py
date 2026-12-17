"""The T6 anchor file: where a client reads the station's UTC time from.

hf-timestd writes ``/run/hf-timestd/t6-anchor.json`` while T6 holds the
station's timing.  The file ties one radiod input-sample index to a UTC
instant, and it carries the error of that tie.  A client projects sample
indices to UTC nanoseconds from it and never reads the host clock for a
timing field.  The host clock only judges the file's age.

The reader returns None whenever it cannot vouch for the file: absent,
unreadable, unparsable, older than STALE_S by ``updated_at``, stamped more than
FUTURE_TOL_S ahead (a clock fault), carrying a non-finite or negative
value, or without an anchor index.  The caller then writes no T6 time.

``radiod_status`` holds the radiod's status name as configured, so a client
can refuse an anchor that belongs to another radiod.  ``radiod_address`` is
for people to read; the reader ignores it.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Optional

ANCHOR_PATH = Path("/run/hf-timestd/t6-anchor.json")
STALE_S = 120
FUTURE_TOL_S = 5      # a later stamp means a writer or reader clock fault


@dataclass(frozen=True)
class T6Anchor:
    radiod_status: str
    anchor_input_index: float
    anchor_utc_ns: int
    input_samprate: int
    input_epoch_gps_s: float
    counter_epoch_id: str
    u_epoch_ns: float
    k: float
    p: Optional[float]
    a_level_provenance: str
    updated_at_ns: int
    # Since 2026-12-10 (CODAR diagnosis): the UTC second of the pilot edge that last
    # confirmed the anchor, and an id that changes on every break in continuity.  A
    # label is good only up to verified_through, and only while the generation holds.
    # None in a file from an older hf-timestd.
    verified_through_utc_ns: Optional[int] = None
    anchor_generation: Optional[int] = None

    def utc_ns_at(self, input_index: float) -> int:
        """UTC nanoseconds at ``input_index``.  The index difference comes
        first, so float64 keeps sub-nanosecond precision at today's sizes."""
        delta = input_index - self.anchor_input_index
        return self.anchor_utc_ns + round(delta * 1e9 / self.input_samprate)

    def utc_ns_at_adc(self, adc_sample: float, adc_offset: float) -> int:
        """UTC nanoseconds at an A/D sample, such as radiod's SWEEP_EPOCH_SAMPLE.
        ``adc_offset`` comes from CounterMap.adc_offset."""
        return self.utc_ns_at(adc_sample - adc_offset)

    def sweep_start_s(self, period_s: float, adc_offset: float) -> float:
        """The SWEEP_START that makes radiod's sweep time equal UTC modulo
        ``period_s``, so a sweep begins on the UTC second.

        radiod runs sweep time t = fmod(n / f_in + start, period) on its A/D
        count n, so ``start`` is the UTC of A/D sample 0, folded into one
        period.  Exact arithmetic: the count passes 10**14.  The period must
        be a whole number of nanoseconds, the fold split_arrival uses."""
        if not (math.isfinite(period_s) and period_s > 0):
            raise ValueError(f"period_s must be positive and finite, got {period_s!r}")
        period_ns = round(period_s * 1e9)
        if period_ns == 0 or abs(period_s * 1e9 - period_ns) > 1e-6 * max(1.0, period_s):
            raise ValueError(f"period_s must be a whole number of nanoseconds, got {period_s!r}")
        at_zero = self.anchor_utc_ns - (Fraction(self.anchor_input_index) + Fraction(adc_offset)) \
            * 10**9 / self.input_samprate
        start = float(at_zero % period_ns / 10**9)
        return start if start < period_s else 0.0

    def same_run(self, input_epoch_gps_s: float, tol_s: float = 0.5) -> bool:
        """True when ``input_epoch_gps_s`` names the run this anchor belongs
        to.  A radiod restart moves the epoch; never project across it."""
        return abs(input_epoch_gps_s - self.input_epoch_gps_s) <= tol_s


def _iso_to_ns(text: str) -> int:
    t = datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    return int(t.timestamp()) * 1_000_000_000


def _opt_count(v) -> Optional[int]:
    """None stays None; otherwise a non-negative integer, or ValueError."""
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise ValueError("not a non-negative integer: %r" % (v,))
    return v


def read_t6_anchor(path: Path = ANCHOR_PATH, *, now_ns: int) -> Optional[T6Anchor]:
    """The current anchor, or None when absent, unreadable, unparsable,
    stale (older than STALE_S by ``updated_at``) or lacking an index."""
    try:
        doc = json.loads(Path(path).read_text())
        if doc.get("anchor_input_index") is None:
            return None
        p = doc.get("p")
        anchor = T6Anchor(
            radiod_status=str(doc["radiod_status"]),
            anchor_input_index=float(doc["anchor_input_index"]),
            anchor_utc_ns=int(doc["anchor_utc_ns"]),
            input_samprate=int(doc["input_samprate"]),
            input_epoch_gps_s=float(doc["input_epoch_gps_s"]),
            counter_epoch_id=str(doc["counter_epoch_id"]),
            u_epoch_ns=float(doc["u_epoch_ns"]),
            k=float(doc["k"]),
            p=None if p is None else float(p),
            a_level_provenance=str(doc["a_level_provenance"]),
            updated_at_ns=_iso_to_ns(doc["updated_at"]),
            verified_through_utc_ns=_opt_count(doc.get("verified_through_utc_ns")),
            anchor_generation=_opt_count(doc.get("anchor_generation")),
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    if anchor.input_samprate <= 0:
        return None
    age_ns = now_ns - anchor.updated_at_ns
    if age_ns > STALE_S * 10**9 or age_ns < -FUTURE_TOL_S * 10**9:
        return None
    if not (math.isfinite(anchor.u_epoch_ns) and anchor.u_epoch_ns >= 0
            and math.isfinite(anchor.k) and (anchor.p is None or math.isfinite(anchor.p))
            and math.isfinite(anchor.anchor_input_index) and anchor.anchor_input_index >= 0
            and math.isfinite(anchor.input_epoch_gps_s)):
        return None
    return anchor
