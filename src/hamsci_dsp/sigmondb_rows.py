"""The sigmondb chirp row: one definition for every program that writes one.

sigmondb (wsprdaemon-server, package ``sigmondb``) keeps chirp receptions in two
tables, ``arrival`` and ``capture``.  "Chirp" means any swept or keyed source:
CODAR and other HF radars, ionosondes and chirpsounders sweeping MHz, HFDL's
keyed frames, chirps nobody has identified yet.  Nothing here assumes CODAR;
codar-sounder's own detection lives in codar-sounder.  Its ingest never asks which program wrote
a row, so the row forms the contract between a station and sigmondb.
codar-sounder writes these rows now; chirp-recorder writes the same rows once
radiod's de-chirp channel lands.  Both take the definition from here, so a
transmitter's history runs on unbroken across the change
(tasks/chirp-registry/2026-11-12-codar-sigmondb-design.md).

Three conventions carry that history, and the back-fill already fixed them
(wsprdaemon-server sigmondb/backfill_codar.py):

- ``group_key`` names a sweep group by centre frequency and sweep rate.
  sigmondb matches arrivals to transmitters centrally, by group.
- ``time`` holds the UTC second of the arrival and ``delay_ns`` its phase
  within the sweep period, on the station's own timing ruler.  A station
  never subtracts an offset it assumes for the transmitter; the offsets come
  out of the central analysis.
- the provenance block says what timed the arrival.  Only a T6 arrival gets
  the block sigmondb's solver counts (u_epoch_ns set and at most 1000 ns).

ARRIVAL_COLUMNS and CAPTURE_COLUMNS copy sigmondb's ddl.COLUMNS, less
``received_at``, which the server stamps.  ``freq_hz`` names the frequency at
which an arrival's delay was measured: the centre for a narrow sweep, the
instantaneous frequency of the reflection for a wideband one, whose delay
changes along the sweep (an ionogram trace).  A server older than the column
drops it with one warning and keeps the row.  hfdl-recorder keeps its own copy
(hfdl_recorder.timing.sigmondb_rows) for now; the two agree column for column.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Optional, Tuple

SCHEMA_VERSION = 1

# The T6 block: u_epoch_ns from T6's stated scatter (50-230 ns, the top of the
# range), k = 2, provenance "assumed" -- as the back-fill and HFDL write it.
U_EPOCH_NS = 230.0
K = 2.0
T6_ORIGIN = "t6_anchor"

ARRIVAL_COLUMNS = (
    "time", "reporter_id", "tx_id", "group_key", "centre_hz", "rate_hz_per_s", "delay_ns",
    "delay_sigma_ns", "freq_hz", "level_db", "margin_db", "half_band_db", "clean_tag", "doppler_hz",
    "phase_rate", "carrier_phase_rad", "s4", "sigma_phi_rad", "detector_version",
    "schema_version", "u_epoch_ns", "k", "p", "a_level", "a_level_provenance",
    "counter_epoch_id", "origin", "engineering")
CAPTURE_COLUMNS = (
    "time", "reporter_id", "centre_hz", "rate_hz_per_s", "duration_s", "n_sweeps", "expected",
    "null_max_db", "null_median_db", "n_expected", "n_found", "detector_version", "ring_ref",
    "schema_version", "u_epoch_ns", "k", "p", "a_level", "a_level_provenance",
    "counter_epoch_id", "origin", "engineering")

_ARRIVAL_DEFAULTS = dict(
    time=None, reporter_id="", tx_id="", group_key="", centre_hz=0.0, rate_hz_per_s=0.0,
    delay_ns=0, delay_sigma_ns=None, freq_hz=None, level_db=0.0, margin_db=None, half_band_db=None,
    clean_tag="A", doppler_hz=None, phase_rate=None, carrier_phase_rad=None, s4=None,
    sigma_phi_rad=None, detector_version="", schema_version=SCHEMA_VERSION, engineering=None)
_CAPTURE_DEFAULTS = dict(
    time=None, reporter_id="", centre_hz=0.0, rate_hz_per_s=0.0, duration_s=0.0,
    n_sweeps=None, expected=None, null_max_db=None, null_median_db=None, n_expected=None,
    n_found=None, detector_version="", ring_ref="", schema_version=SCHEMA_VERSION,
    engineering=None)


def group_key(centre_hz: float, rate_hz_per_s: float, period_s: float = 1.0,
              sweep_s: Optional[float] = None) -> str:
    """A sweep group's name, from what a receiver can measure of any chirp:
    the sweep's centre (the middle of its span), its rate, its repetition
    period unless 1 s, and its sweep duration when shorter than the period.

    The rate alone does not separate sources: 49.63 kHz swept 4 times a
    second and 99.26 kHz swept twice give the same Hz/s but fold delays into
    0.25 s and 0.5 s periods (Troyer et al. 2025, Table 1).  A gated sweep,
    such as an ionosonde sweeping 2-30 MHz for 280 s every 300 s, needs its
    duration too.  A continuous 1 s sweep keeps the back-fill's form, so the
    4.46 MHz history runs on unchanged."""
    key = f"{centre_hz / 1e6:.4f} {rate_hz_per_s / 1e3:+.2f}"
    if abs(period_s - 1.0) > 1e-9:
        key += f" {period_s:g}s"
    if sweep_s is not None and sweep_s < period_s - 1e-9:
        key += f" sweep{sweep_s:g}s"
    return key


def split_arrival(epoch_ns: int, period_s: float) -> Tuple[str, int]:
    """(UTC second as ISO text, delay_ns) for an arrival at ``epoch_ns``.

    Integer nanoseconds on purpose: a float epoch in seconds resolves only
    about 240 ns today, which would spoil a T6 delay.  The delay folds the
    arrival's phase into one sweep period, counted from the UTC epoch, so a
    1 s or 0.5 s sweep measures from the UTC second."""
    if not isinstance(epoch_ns, int):
        raise TypeError(f"epoch_ns must be an int, got {type(epoch_ns).__name__}")
    if not period_s > 0:
        raise ValueError(f"period_s must be positive, got {period_s!r}")
    second = epoch_ns // 1_000_000_000
    stamp = datetime.fromtimestamp(second, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return stamp, epoch_ns % round(period_s * 1e9)


def utc_iso_ms(epoch_s: float) -> str:
    """Millisecond ISO-8601 UTC text, for a capture's start."""
    t = datetime.fromtimestamp(round(epoch_s * 1000) / 1000, tz=timezone.utc)
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03d}Z"


def provenance(t_level: Optional[str], counter_epoch_id: str = "", *,
               u_epoch_ns: Optional[float] = None, k: Optional[float] = None,
               p: Optional[float] = None,
               a_level_provenance: Optional[str] = None) -> dict:
    """The provenance block for an arrival timed by ``t_level``.

    T6 gets the assumed block the solver counts, unless the caller passes a
    measured ``u_epoch_ns`` (from the T6 anchor file); then ``u_epoch_ns``,
    ``k``, ``p`` and ``a_level_provenance`` replace the assumed values.
    ``a_level_provenance`` is then required; k, p or the label without
    ``u_epoch_ns`` raise ValueError rather than pass unnoticed.
    Anything else gets the null block (and passing any measured keyword
    raises ValueError), so the row counts for hearing and
    physics but never for offsets."""
    is_t6 = (t_level or "").upper() == "T6"
    if not is_t6 and any(v is not None for v in (u_epoch_ns, k, p, a_level_provenance)):
        raise ValueError("a non-T6 row never carries a measured block")
    if is_t6:
        block = dict(u_epoch_ns=U_EPOCH_NS, k=K, p=None, a_level="",
                     a_level_provenance="assumed", counter_epoch_id=counter_epoch_id or "",
                     origin=T6_ORIGIN)
        if u_epoch_ns is not None:
            if not a_level_provenance:
                raise ValueError("u_epoch_ns given without a_level_provenance")
            block.update(u_epoch_ns=u_epoch_ns, k=K if k is None else k, p=p,
                         a_level_provenance=a_level_provenance)
        elif k is not None or p is not None or a_level_provenance is not None:
            raise ValueError("k, p and a_level_provenance need u_epoch_ns")
        return block
    return dict(u_epoch_ns=None, k=None, p=None, a_level="", a_level_provenance="",
                counter_epoch_id="", origin="")


def _row(columns, defaults, kw) -> dict:
    unknown = set(kw) - set(columns)
    if unknown:
        raise TypeError(f"not a column: {sorted(unknown)}")
    row = dict(defaults)
    row.update(provenance(None))
    row.update(kw)
    for key in ("engineering", "expected"):
        if key in columns and row.get(key) is None:
            row[key] = {}
    return {c: row[c] for c in columns}


def arrival_row(**kw) -> dict:
    """An arrival row: exactly ARRIVAL_COLUMNS, in order, defaults filled."""
    return _row(ARRIVAL_COLUMNS, _ARRIVAL_DEFAULTS, kw)


def capture_row(**kw) -> dict:
    """A capture row: exactly CAPTURE_COLUMNS, in order, defaults filled."""
    return _row(CAPTURE_COLUMNS, _CAPTURE_DEFAULTS, kw)
