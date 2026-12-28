"""AuthorityReader — reads /run/hf-timestd/authority.json published by
hf-timestd's authority manager. Consumer side of the schema v1 contract
documented in hf-timestd/docs/METROLOGY.md §4.5.2.

This is the **canonical shared home** for the reader.  It was extracted
verbatim from the byte-identical copies that hf-tec, codar-sounder,
psk-recorder, and wspr-recorder each carried; new clients (superdarn-sounder)
import it from here.  The existing clients are rewired onto this module as a
follow-up (their local copies remain wire-compatible in the meantime — the
JSON schema is unchanged).

Under the RTP-reference labeling invariant, a client labels each frame's start
time from the RTP sample counter (rtp_to_wallclock) plus this published offset.

Standalone fallback. sigmond clients must work without hf-timestd. In that case
``read()`` returns None and callers fall back to the system clock (ONCE, at
stream start) with a clear warning. The operator is responsible for ensuring
radiod's host has timing accurate enough that the frame label lands on a useful
UTC bin.
"""
from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, List, Optional

logger = logging.getLogger(__name__)

_SUPPORTED_SCHEMAS = {"v1"}

DEFAULT_PATH = Path("/run/hf-timestd/authority.json")
DEFAULT_FRESHNESS_SEC = 60.0

#: No label takes an offset larger than this.  The offset is the error of
#: radiod's clock, 0 to 25 ms across the fleet, while an offset computed
#: across a radiod restart is the age of the old RTP counter: AI6VN +197 s
#: and AC0G-B2 -20,721 s, 2026-12-28, where two recorders applied it and
#: labelled their slots 5 h 45 min early.
MAX_APPLICABLE_OFFSET_NS = 30_000_000_000


@dataclass
class AuthoritySnapshot:
    """One reading of authority.json. All fields map 1:1 to the published
    schema; see hf-timestd/docs/METROLOGY.md §4.5.2."""
    utc_published: datetime
    a_level: str
    t_level_active: Optional[str]
    t_level_available: List[str]
    t_level_witnesses: List[str]
    rtp_to_utc_offset_ns: Optional[int]
    sigma_ns: Optional[int]
    stations_contributing: List[str]
    last_transition_utc: Optional[str]
    disagreement_flags: List[str]
    governor_radiod: Optional[str] = None
    #: hf-timestd's host-clock verdict (additive v1 key, 2026-09-04):
    #: {"verdict": ok|suspect|fault|unwitnessed, "reason", "witnesses", "since_utc"}.
    #: None on producers older than that.  A sysclock-origin TimeMap bounds
    #: its u_epoch_ns by it (hamsci_dsp.timing_map.sysclock_map).
    host_clock: Optional[dict] = None
    #: The nine standard timing fields (additive v1 keys, 2026-12-13), keyed
    #: as STANDARD_TIMING_KEYS.  None on producers older than that, which
    #: publish no ``time_coverage_factor``.
    standard: Optional[dict] = None
    #: The A0 coast block (additive v1 key, 2026-12-14): from_tier,
    #: since_utc, elapsed_s, rate_ppm, rate_source, rate_learned_utc,
    #: rate_age_s, u_at_loss_ns.  None when hf-timestd publishes no coast.
    coast: Optional[dict] = None

    @property
    def coasting(self) -> bool:
        """True iff hf-timestd declares an A0 coast: no tier, a ``coast``
        block, ``clock_state`` holdover and the coast's time_method.  All
        three markers must stand, so an older producer's tierless offset (or
        a T0 station's) never reads as one."""
        std = self.standard or {}
        return (
            self.t_level_active is None
            and isinstance(self.coast, dict)
            and std.get("clock_state") == "holdover"
            and std.get("time_method") == A0_COAST_METHOD
        )

    @property
    def offset_usable(self) -> bool:
        """True iff the snapshot carries a concrete offset we can apply: an
        adjudicated tier's, or the held offset of an A0 coast (Michael,
        2026-12-15, I3).  A coast's labels are uncorrected but they are the
        station's best; its U grows, and the record blocks carry that U, so
        a client applies them rather than falling back to its own clock.

        False for an implausible offset (``offset_implausible``): the label
        then rides radiod's own clock, uncorrected and reported as such."""
        if self.rtp_to_utc_offset_ns is None or self.offset_implausible:
            return False
        return self.t_level_active is not None or self.coasting

    @property
    def offset_implausible(self) -> bool:
        """True iff an offset is published that no working radiod clock could
        need (beyond ``MAX_APPLICABLE_OFFSET_NS``)."""
        off = self.rtp_to_utc_offset_ns
        return off is not None and abs(off) > MAX_APPLICABLE_OFFSET_NS

    @property
    def offset_seconds(self) -> float:
        """rtp_to_utc_offset_ns expressed as a float in seconds. Undefined
        when `offset_usable` is False."""
        return (self.rtp_to_utc_offset_ns or 0) / 1_000_000_000.0

    def to_timing_authority(
        self, client_radiod: Optional[str] = None,
    ) -> dict:
        """Canonical timing-provenance block for data records.

        Identical across all sigmond clients (wspr/psk/codar/hf-tec/
        superdarn): the single authoritative record of how a sample's UTC
        label was derived, sourced entirely from hf-timestd's adjudicated
        authority.json — never from a secondary status feed. See
        CLIENT-CONTRACT §18 / METROLOGY §4.5. Use
        standalone_timing_authority() when no snapshot is available
        (hf-timestd absent / stale)."""
        return {
            "source": "hf-timestd-authority",
            "schema": "v1",
            "a_level": self.a_level,
            "t_level_active": self.t_level_active,
            "t_level_witnesses": list(self.t_level_witnesses),
            "rtp_to_utc_offset_ns": self.rtp_to_utc_offset_ns,
            "sigma_ns": self.sigma_ns,
            "disagreement_flags": list(self.disagreement_flags),
            "governor_radiod": self.governor_radiod,
            "host_clock_verdict": (
                self.host_clock.get("verdict") if isinstance(self.host_clock, dict) else None
            ),
            "client_radiod": client_radiod,
            "authority_utc_published": self.utc_published.isoformat(),
            **_standard_block(self),
        }


class AuthorityReader:
    """Atomic reader for /run/hf-timestd/authority.json.

    All error paths return None rather than raising, so callers can
    treat "file missing" identically to "hf-timestd not running."
    """

    def __init__(
        self,
        path: Path = DEFAULT_PATH,
        freshness_sec: float = DEFAULT_FRESHNESS_SEC,
        now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ):
        self.path = Path(path)
        self.freshness_sec = float(freshness_sec)
        self.now_fn = now_fn

    def read(self) -> Optional[AuthoritySnapshot]:
        try:
            with self.path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            return None
        except (OSError, json.JSONDecodeError) as e:
            logger.debug("authority.json read error: %s", e)
            return None

        if data.get("schema") not in _SUPPORTED_SCHEMAS:
            logger.debug("authority.json unsupported schema: %r", data.get("schema"))
            return None

        try:
            pub = _parse_iso_z(str(data["utc_published"]))
        except (KeyError, TypeError, ValueError) as e:
            logger.debug("authority.json utc_published parse: %s", e)
            return None

        if (self.now_fn() - pub).total_seconds() > self.freshness_sec:
            return None

        try:
            return AuthoritySnapshot(
                utc_published=pub,
                a_level=str(data.get("a_level", "A1")),
                t_level_active=data.get("t_level_active"),
                t_level_available=list(data.get("t_level_available") or []),
                t_level_witnesses=list(data.get("t_level_witnesses") or []),
                rtp_to_utc_offset_ns=(
                    int(data["rtp_to_utc_offset_ns"])
                    if data.get("rtp_to_utc_offset_ns") is not None
                    else None
                ),
                sigma_ns=(
                    int(data["sigma_ns"])
                    if data.get("sigma_ns") is not None
                    else None
                ),
                stations_contributing=list(data.get("stations_contributing") or []),
                last_transition_utc=data.get("last_transition_utc"),
                disagreement_flags=list(data.get("disagreement_flags") or []),
                governor_radiod=(
                    str(data["governor_radiod"])
                    if data.get("governor_radiod")
                    else None
                ),
                host_clock=(
                    dict(data["host_clock"])
                    if isinstance(data.get("host_clock"), dict) else None
                ),
                standard=(
                    {k: data.get(k) for k in STANDARD_TIMING_KEYS}
                    if "time_coverage_factor" in data else None
                ),
                coast=(
                    dict(data["coast"])
                    if isinstance(data.get("coast"), dict) else None
                ),
            )
        except (KeyError, TypeError, ValueError) as e:
            logger.debug("authority.json field error: %s", e)
            return None


# ── Standard timing fields (option A, migration step 2; 2026-12-13) ──
#
# The T/A labels say which rung of our ladder a station stands on.  Someone
# outside the project needs the same facts in words the timing world already
# uses: how far off the time could be (an expanded uncertainty U at k = 2, GUM
# style), what the time came from, whether the clock follows its source now or
# coasts, and how we know the frequency reference.  standard_timing() derives
# those nine fields from the labels and a few inputs the labels lack.  Spec:
# hf-timestd docs/superpowers/specs/2026-12-13-standard-timing-fields-design.md.

STANDARD_TIMING_KEYS = (
    "time_uncertainty_ns",
    "time_coverage_factor",
    "time_source",
    "clock_state",
    "time_method",
    "frequency_source",
    "frequency_provenance",
    "time_floor_source",
    "traceability_ref",
)

_TIER_SOURCE = {
    "T6": "GNSS", "T5": "GNSS", "T4": "GNSS",
    "T3": "TERRESTRIAL_RADIO", "T2": "NTP", "T0": "INTERNAL_OSCILLATOR",
}
_TIER_METHOD = {
    "T6": "hamsci:injected-pulse-calibration",
    "T5": "hamsci:host-pps",
    "T4": "hamsci:ntp-lan-stratum1",
    "T3": "hamsci:broadcast-time-signal",
    "T2": "hamsci:ntp-internet",
    "T0": "hamsci:none",
}
#: radiod stamps a block's UTC after it has processed the block (FFT, USB,
#: scheduling), so its labels run late by that delay.  T6 measures the delay
#: and corrects it; T3 reads its offset from the broadcasts in the samples.
#: T5 and T4 do neither: their labels keep the error, and U must cover it.
#: Standard uncertainty = the rms of the delay, 19.9 ms over six stations
#: (12-02 to 12-16 2026; station rms 11.5 to 33.3 ms).  The delay follows the
#: machine and its load, so no one constant corrects it.  Superseded where a
#: station applies its own last T6-measured delay off T6 (not built).
_UNCORRECTED_LATENCY_NS = 20_000_000.0
#: Type B floor u_B per tier, as a standard uncertainty in ns.  T6 has none
#: here: its floor comes from the chain-delay record (see _floor).  T2's
#: 25 ms, a U of 50 ms, already exceeds the delay term's 40 ms.
_TIER_FLOOR_NS = {
    "T5": math.hypot(500_000.0, _UNCORRECTED_LATENCY_NS),
    "T4": math.hypot(1_000_000.0, _UNCORRECTED_LATENCY_NS),
    "T3": 1_000_000.0,
    "T2": 25_000_000.0,
}
_T6_BIAS_NS = 150.0 / math.sqrt(3.0)   # the ±150 ns sub-sample edge bias, uniform
_T6_PLACEHOLDER_CHAIN_NS = 100.0   # until a site measures d_mod and its antenna run
_FREQUENCY_SOURCE = {"A1": "GNSS", "A0": "INTERNAL_OSCILLATOR"}
_PROVENANCE = ("observed", "attested", "assumed")

#: k: every published U is k times the combined standard uncertainty.
TIME_COVERAGE_FACTOR = 2

#: time_method of an A0 station coasting on its own oscillator after its last
#: time source failed (hf-timestd, 2026-12-14).  No T-level names the state.
A0_COAST_METHOD = "hamsci:internal-oscillator-coast"


def holdover_growth_ns(rate_ppm: float, coast_s: float) -> float:
    """The standard uncertainty (1 sigma) a coast adds, in ns.

    One convention for every coast (Michael, 2026-12-15, M1): a drift rate is
    a standard uncertainty, so a coast of ``coast_s`` seconds at ``rate_ppm``
    adds rate x time to u, and U (= k x u) grows at k x rate: 2 ppm gives
    7.2 ms of u and 14.4 ms of U an hour.  T1 adds this to its floor; the A0
    coast adds k times it to the U it held at loss (coast_uncertainty_ns).
    A rate or length that is NaN or infinite gives NaN (U unknown); a
    negative length gives 0, since a coast never shrinks U.
    """
    # max() hides a NaN (max(0.0, nan) is 0.0), so test it first.
    growth = float(rate_ppm) * 1e-6 * float(coast_s) * 1e9
    return max(0.0, growth) if math.isfinite(growth) else math.nan


def coast_uncertainty_ns(u_last_ns: Optional[float], *segments) -> Optional[int]:
    """U of an A0 coast: the U it held at loss plus k x the standard growth
    of each ``(rate_ppm, seconds)`` segment, integer ns rounded half up.  A
    coast whose rate changes part way (a measured rate that expires) passes
    one segment per rate.  None when U at loss is unknown or any segment's
    growth is (holdover_growth_ns gives NaN)."""
    if u_last_ns is None or isinstance(u_last_ns, bool):
        return None
    try:
        u = float(u_last_ns)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(u):
        return None
    for rate_ppm, seconds in segments:
        u += TIME_COVERAGE_FACTOR * holdover_growth_ns(rate_ppm, seconds)
    return int(math.floor(u + 0.5)) if math.isfinite(u) else None


def _standard_block(snap) -> dict:
    """The nine standard fields and the coast block for a record block, from
    a snapshot (all None on a producer that publishes none)."""
    std = getattr(snap, "standard", None)
    std = std if isinstance(std, dict) else {}
    coast = getattr(snap, "coast", None)
    out = {k: std.get(k) for k in STANDARD_TIMING_KEYS}
    out["coast"] = dict(coast) if isinstance(coast, dict) else None
    return out


def _floor(tier: str, t4_ptp: bool, chain_delay_sigma_ns: Optional[float],
           chain_delay_source: str = "measured"):
    """(method, u_B ns, floor source) for a tier that stands on a source."""
    if tier == "T6":
        placeholder = chain_delay_sigma_ns is None
        u_chain = _T6_PLACEHOLDER_CHAIN_NS if placeholder else float(chain_delay_sigma_ns)
        return (_TIER_METHOD["T6"], math.hypot(u_chain, _T6_BIAS_NS),
                "placeholder" if placeholder else
                ("chain-model" if chain_delay_source == "model" else "chain-delay"))
    method = "hamsci:ptp-lan" if (tier == "T4" and t4_ptp) else _TIER_METHOD[tier]
    return method, _TIER_FLOOR_NS[tier], "method"


def standard_timing(
    *,
    t_level: Optional[str],
    a_level: Optional[str],
    a_level_provenance: Optional[str],
    sigma_ns: Optional[float],
    t4_ptp: bool = False,
    chain_delay_sigma_ns: Optional[float] = None,
    chain_delay_source: str = "measured",
    coasting_from: Optional[str] = None,
    coast_s: float = 0.0,
    holdover_rate_ppm: float = 0.0,
    traceability_ref: Optional[str] = None,
) -> dict:
    """The nine standard timing fields for one authority tick.

    Always returns every key of STANDARD_TIMING_KEYS.  U = 2 * u_c, with
    u_c = sqrt(u_A**2 + u_B**2), u_A the tier's ``sigma_ns`` (0 when null)
    and u_B the tier's Type B floor; integer ns, rounded half up.  With no
    adjudicated tier, U is null, never a number; so too with a ``sigma_ns``
    that is NaN, infinite or negative, or a ``coast_s`` that is not finite.  T1 (holdover) borrows its
    source, method and floor from ``coasting_from``, the last tier held
    above it, and its floor grows by ``holdover_rate_ppm`` over ``coast_s``.
    ``chain_delay_source`` says how the T6 chain was found: ``"measured"`` on
    the station's own parts (floor source ``chain-delay``) or ``"model"``, from
    typical values plus its reported cables (``chain-model``).
    """
    out = dict.fromkeys(STANDARD_TIMING_KEYS)
    out["time_coverage_factor"] = TIME_COVERAGE_FACTOR
    out["frequency_source"] = _FREQUENCY_SOURCE.get(a_level) if a_level else None
    out["frequency_provenance"] = (
        a_level_provenance if a_level_provenance in _PROVENANCE else None)
    out["traceability_ref"] = traceability_ref

    if t_level == "T0":
        out.update(time_source=_TIER_SOURCE["T0"], clock_state="free-run",
                   time_method=_TIER_METHOD["T0"])
        return out
    if t_level == "T1":
        out["clock_state"] = "holdover"
        if coasting_from not in _TIER_FLOOR_NS and coasting_from != "T6":
            out["time_source"] = "OTHER"
            return out
        tier = coasting_from
        method, u_b, floor_source = _floor(tier, t4_ptp, chain_delay_sigma_ns, chain_delay_source)
        # The shared convention (M1): the rate is a standard uncertainty, so
        # its growth joins u_B and U = k x u_c grows at k x rate.  A coast of
        # unknown length grows the floor by an unknown amount (NaN).
        u_b = u_b + holdover_growth_ns(holdover_rate_ppm, coast_s)
    elif t_level == "T6" or t_level in _TIER_FLOOR_NS:
        tier = t_level
        out["clock_state"] = "locked"
        method, u_b, floor_source = _floor(tier, t4_ptp, chain_delay_sigma_ns, chain_delay_source)
    else:
        return out   # no adjudicated tier (or one this function does not know)

    # A sigma that is NaN, infinite or negative measures nothing.  It must
    # not cost the other fields (math.floor(nan) raised, and the caller's
    # guard then dropped all nine), nor shrink to 0, which would claim the
    # floor alone: U is unknown, so it is null.
    u_a = float(sigma_ns) if sigma_ns is not None else 0.0
    u_c = math.hypot(u_a, u_b) if u_a >= 0.0 else math.nan
    out.update(
        time_source=_TIER_SOURCE[tier],
        time_method=method,
        time_floor_source=floor_source,
        time_uncertainty_ns=(int(math.floor(TIME_COVERAGE_FACTOR * u_c + 0.5))
                             if math.isfinite(u_c) else None),
    )
    return out


def standalone_timing_authority(
    client_radiod: Optional[str] = None,
) -> dict:
    """Canonical timing-provenance block when authority.json is
    unavailable (hf-timestd absent or stale) — the standalone fallback.
    Shape matches AuthoritySnapshot.to_timing_authority so the record key
    is uniform across both states and across all clients."""
    return {
        "source": "standalone-fallback",
        "schema": "v1",
        "a_level": None,
        "t_level_active": None,
        "t_level_witnesses": [],
        "rtp_to_utc_offset_ns": None,
        "sigma_ns": None,
        "disagreement_flags": [],
        "governor_radiod": None,
        "host_clock_verdict": None,
        "client_radiod": client_radiod,
        "authority_utc_published": None,
        **_standard_block(None),
    }


def sysclock_timing_authority(
    tracking_csv: Optional[str] = None,
    run_chronyc: Optional[Callable[[], str]] = None,
    now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> dict:
    """Timing-provenance block for HOST-CLOCK instruments (sysclock frame).

    For clients whose instrument is not radiod-sampled (e.g. mag-recorder's
    RM3100 on USB-I2C) the RTP labelling invariant does not apply: samples
    are stamped from the system clock, and this block records what that
    clock was disciplined by at stamp time, so host-clock products carry
    the same annotated-timing provenance as RTP-frame records.

    The key set is a superset of AuthoritySnapshot.to_timing_authority():
    the shared keys stay so consumers can treat the block uniformly; the
    RTP-frame keys are present-but-null, and sysclock extras are added
    (timing_source, stratum, leap_status, system_time_offset_ns,
    rms_offset_ns).

    Sourced from ``chronyc -c tracking`` (14-field CSV). ``sigma_ns`` is
    chrony's worst-case error bound |offset| + root_dispersion +
    root_delay/2 — a hard bound, not a 1-sigma. ``t_level_active`` is
    "T4" whenever chrony reports itself synchronised (METROLOGY §4.5's
    sysclock tier: "system clock chronyed"); adjudicating anything finer
    is hf-timestd's job, not this helper's.

    tracking_csv   inject the CSV line directly (tests); otherwise
    run_chronyc    zero-arg callable returning the CSV (defaults to
                   invoking ``chronyc -c tracking``, 2 s timeout).
    All failure paths return the "sysclock-fallback" block — never raises.
    """
    fallback = {
        **standalone_timing_authority(),
        "source": "sysclock-fallback",
        "timing_source": None,
        "stratum": None,
        "leap_status": None,
        "system_time_offset_ns": None,
        "rms_offset_ns": None,
    }
    if tracking_csv is None:
        try:
            if run_chronyc is not None:
                tracking_csv = run_chronyc()
            else:
                import subprocess
                tracking_csv = subprocess.run(
                    ["chronyc", "-c", "tracking"],
                    capture_output=True, text=True, timeout=2.0, check=True,
                ).stdout
        except Exception as e:  # noqa: BLE001 - any failure means "no chrony"
            logger.debug("chronyc unavailable: %s", e)
            return fallback

    try:
        fields = tracking_csv.strip().splitlines()[0].split(",")
        # chronyc -c tracking: refid, refname, stratum, reftime, sysoffset,
        # lastoffset, rmsoffset, freq, residfreq, skew, rootdelay, rootdisp,
        # updateinterval, leap
        if len(fields) < 14:
            raise ValueError(f"expected 14 fields, got {len(fields)}")
        refname = fields[1]
        stratum = int(fields[2])
        sys_offset = float(fields[4])
        rms_offset = float(fields[6])
        root_delay = float(fields[10])
        root_disp = float(fields[11])
        leap = fields[13]
    except (ValueError, IndexError) as e:
        logger.debug("unparseable chronyc tracking output: %s", e)
        return fallback

    synchronised = leap == "Normal"
    return {
        **standalone_timing_authority(),
        "source": "chrony-sysclock",
        "t_level_active": "T4" if synchronised else None,
        "sigma_ns": (
            int((abs(sys_offset) + root_disp + root_delay / 2.0) * 1e9)
            if synchronised else None
        ),
        "authority_utc_published": now_fn().isoformat(),
        "timing_source": f"CHRONY_{refname}" if refname else "CHRONY",
        "stratum": stratum,
        "leap_status": leap,
        "system_time_offset_ns": int(sys_offset * 1e9),
        "rms_offset_ns": int(rms_offset * 1e9),
    }


@dataclass(frozen=True)
class AnchorUTC:
    """Result of :func:`acquire_anchor_utc` — the single RTP->UTC anchor a
    sigmond recorder pins once at stream start.

    utc             epoch seconds of the anchored RTP sample
    source          provenance of the value (see acquire_anchor_utc)
    offset_seconds  authority RTP->UTC offset applied (0.0 if none usable)
    offset_ns       raw published offset in ns (None if no usable authority)
    snapshot        the AuthoritySnapshot consulted (None if unavailable)
    rtp_referenced  True iff utc came from rtp_to_utc, not a wall-clock fallback
    """
    utc: float
    source: str
    offset_seconds: float
    offset_ns: Optional[int]
    snapshot: Optional[AuthoritySnapshot]
    rtp_referenced: bool

    @property
    def datetime(self) -> datetime:
        """The anchor as a tz-aware UTC datetime (codar/hf-tec/wspr want this)."""
        return datetime.fromtimestamp(self.utc, tz=timezone.utc)

    def timing_authority_applied(
        self,
        client_radiod: Optional[str] = None,
        now_fn: Optional[Callable[[], float]] = None,
    ) -> Optional[dict]:
        """The CLIENT-CONTRACT §3 ``timing_authority_applied`` block for a
        recorder whose labels ride THIS anchor — or None when they carry no
        authority correction (§18.5 amendment 2026-09-04: reading a snapshot
        is not applying it; only a corrected label reports populated).

        Built from the snapshot that actually corrected the label, never
        from a fresh read of authority.json — the two can differ, and the
        report describes the labels.  The five contract keys come first;
        the rest is additive provenance so a later reader can put this
        client's labels on the same timeline as its peers'.
        """
        if self.offset_ns is None or self.snapshot is None:
            return None
        snap = self.snapshot
        governor = getattr(snap, "governor_radiod", None)
        published = getattr(snap, "utc_published", None)
        age = None
        if isinstance(published, datetime):
            now = (now_fn or time.time)()
            age = now - published.timestamp()
        host_clock = getattr(snap, "host_clock", None)
        return {
            "source": f"hf-timestd@{governor}" if governor else "hf-timestd",
            "tier": getattr(snap, "t_level_active", None),
            "sigma_ns": getattr(snap, "sigma_ns", None),
            "snapshot_age_s": age,
            "radiod_id": client_radiod,
            "rtp_to_utc_offset_ns": self.offset_ns,
            "anchor_source": self.source,
            "anchor_utc": self.datetime.isoformat(),
            "host_clock_verdict": (
                host_clock.get("verdict") if isinstance(host_clock, dict) else None
            ),
            "authority_utc_published": (
                published.isoformat() if isinstance(published, datetime) else None
            ),
            # The standard fields of the snapshot that corrected the labels;
            # during an A0 coast "tier" is None while the offset IS applied,
            # and clock_state / time_method / coast say why (I3, 2026-12-15).
            # U is the snapshot's at anchor time; a coast's U grows after it.
            **_standard_block(snap),
        }


def acquire_anchor_utc(
    first_rtp: Optional[int],
    channel_info,
    rtp_to_utc: Callable,
    *,
    authority_reader=None,
    snapshot: Optional[AuthoritySnapshot] = None,
    samples_behind: int = 0,
    sample_rate: int = 12000,
    now_fn: Optional[Callable[[], float]] = None,
    anchor_hint_utc: Optional[float] = None,
    max_stale_seconds: Optional[float] = None,
    max_pair_age_s: Optional[float] = None,
) -> Optional[AnchorUTC]:
    """Pin one RTP timestamp to UTC — the canonical anchor every sigmond
    slot/frame recorder establishes once at stream start.

    Replaces the five hand-rolled ``_compute_anchor_utc`` /
    ``_anchor_utc_for`` / ``_acquire_reference_utc`` copies that had drifted
    apart (e.g. hf-tec compensated for dropped samples in its fallback while
    codar did not).  One implementation so an upstream timing fix lands once.

    Preferred path (``rtp_referenced=True``): ``rtp_to_utc(first_rtp,
    channel_info, wallclock_hint_sec=now+offset)`` plus the hf-timestd §18
    authority offset.  radiod's GPSDO-disciplined RTP counter is the time
    reference; the host clock is used only as a wrap-disambiguation hint
    (±period/2, hours-scale).  This is the METROLOGY §4.5 RTP-reference
    invariant.

    Fallback (``rtp_referenced=False``), when no RTP timestamp / channel_info
    is available or ``rtp_to_utc`` returns None: the host wall clock at
    ``now_fn()`` minus ``samples_behind/sample_rate`` — so the anchor names the
    FIRST sample the caller holds, not "now" — plus the authority offset if one
    is usable.

    ``rtp_to_utc`` is injected (pass ``ka9q.rtp_to_utc``; the deprecated
    ``rtp_to_wallclock`` alias works too) so this module keeps no ka9q
    dependency.  Provide either ``authority_reader`` (read here) or a pre-read
    ``snapshot``.

    ``source`` ∈ {``"rtp_to_utc+authority"``, ``"rtp_to_utc"``,
    ``"authority_on_wallclock"``, ``"wallclock_fallback"``}.

    ``anchor_hint_utc`` — the approximate UTC of ``first_rtp`` when the caller
    already knows it.  REQUIRED when re-mapping a FIXED anchor RTP taken long
    ago (the slide-follow re-pin every recorder does each tick): the wrap
    hint must lie within ±P/2 of the anchor's TRUE instant, P/2 = 49.7 h at
    12 kHz, and "now" leaves that window after two days of uptime.  AC0G-B4
    2026-09-08: the hint aliased, k flipped, the anchor's UTC jumped +99.42 h
    and 136 FT8 spots left the station labelled four days ahead.  Pass the
    UTC the anchor was first given.  Default: ``now_fn() + offset`` — correct
    only for an RTP that IS recent, i.e. the first anchor.

    ``max_stale_seconds`` — opt-in guard for that FIRST anchor (no
    ``anchor_hint_utc``): when ``rtp_to_utc`` lands more than this far from
    ``now_fn()``, the channel_info still carries an OLD GPS_TIME/RTP_TIMESNAP
    pair and the result is returned as None, "not ready", for the caller to
    retry on a later packet.  WB7ABP 2026-12-08: after a short radiod restart
    the first delivery beat the first STATUS with the new pair, the anchor
    landed 859 s off and wspr-recorder harvested nothing until restarted.
    Never applied to a re-pin (``anchor_hint_utc`` given), whose refreshed
    pair may legitimately move the anchor.

    ``max_pair_age_s`` — the same guard without the host's wall clock, and the
    better one where ka9q-python provides it: the first anchor is refused
    (None, "not ready") when ``channel_info.anchor_age_s()`` says this host
    received the pair longer ago than this, or cannot say.  Monotonic, so a
    host clock hours wrong changes nothing.  Give it only where a status
    listener keeps the pair fresh: radiod repeats the pair about twice a
    second, so 5 s is generous there, and a channel_info read once at start-up
    ages past any bound.  Never applied to a re-pin.
    """
    # Resolve at call time (not as a default arg) so ``time.time`` stays
    # patchable and an explicit now_fn still wins.
    if now_fn is None:
        now_fn = time.time
    if snapshot is None and authority_reader is not None:
        try:
            snapshot = authority_reader.read()
        except Exception as exc:  # noqa: BLE001 — never crash the audio path
            logger.warning("authority read failed at anchor: %s", exc)
            snapshot = None
    usable = snapshot is not None and snapshot.offset_usable
    # Not on a re-pin, which slot recorders repeat every tick.
    if (anchor_hint_utc is None
            and getattr(snapshot, "offset_implausible", False) is True):
        logger.warning(
            "hf-timestd's RTP->UTC offset of %+.3f s REFUSED (limit %.0f s): "
            "it belongs to an RTP counter radiod no longer runs.  This anchor "
            "rides radiod's own clock, uncorrected.",
            snapshot.rtp_to_utc_offset_ns / 1e9,
            MAX_APPLICABLE_OFFSET_NS / 1e9)
    # The schema publishes the integer; seconds derive from it here so any
    # snapshot carrying the published field will do.
    offset_ns = int(snapshot.rtp_to_utc_offset_ns) if usable else None
    offset_sec = offset_ns / 1_000_000_000.0 if usable else 0.0

    if (max_pair_age_s is not None and anchor_hint_utc is None
            and first_rtp is not None and channel_info is not None):
        # Before the conversion: a pair that arrives meanwhile is only fresher.
        age_fn = getattr(channel_info, "anchor_age_s", None)
        age = age_fn() if callable(age_fn) else None
        if age is None or age > max_pair_age_s:
            logger.warning(
                "anchor not ready: radiod's GPS_TIME/RTP_TIMESNAP pair is %s "
                "(bound %.1f s) -- retrying on a later packet",
                "of unknown age" if age is None else f"{age:.1f} s old",
                max_pair_age_s)
            return None

    if first_rtp is not None and channel_info is not None:
        try:
            hint = (
                anchor_hint_utc if anchor_hint_utc is not None
                else now_fn() + offset_sec
            )
            utc_sec = rtp_to_utc(
                int(first_rtp) & 0xFFFFFFFF,
                channel_info,
                wallclock_hint_sec=hint,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("rtp_to_utc raised at anchor: %s", exc)
            utc_sec = None
        if (utc_sec is not None and max_stale_seconds is not None
                and anchor_hint_utc is None
                and abs(utc_sec - now_fn()) > max_stale_seconds):
            logger.warning(
                "anchor not ready: rtp_to_utc puts RTP %d %+.1f s from now "
                "(bound %.1f s); channel_info still holds an old "
                "GPS_TIME/RTP_TIMESNAP pair -- retrying on a later packet",
                int(first_rtp) & 0xFFFFFFFF, utc_sec - now_fn(),
                max_stale_seconds)
            return None
        if utc_sec is not None:
            return AnchorUTC(
                utc=utc_sec + offset_sec,
                source="rtp_to_utc+authority" if usable else "rtp_to_utc",
                offset_seconds=offset_sec,
                offset_ns=offset_ns,
                snapshot=snapshot,
                rtp_referenced=True,
            )

    # Wall-clock fallback: name the FIRST held sample, apply the offset if any.
    utc = now_fn() - samples_behind / sample_rate + offset_sec
    return AnchorUTC(
        utc=utc,
        source="authority_on_wallclock" if usable else "wallclock_fallback",
        offset_seconds=offset_sec,
        offset_ns=offset_ns,
        snapshot=snapshot,
        rtp_referenced=False,
    )


class FreshPairGate:
    """Hold a stream's first anchor until radiod's pair is recent.

    After a radiod restart the first samples can arrive before the first
    STATUS packet with the new pair, and an anchor on the old pair is wrong by
    the length of the outage or more (WB7ABP 2026-12-08: 859 s).  Ask
    ``ready(channel_info)`` before the first anchor and drop the batch on
    False.  radiod repeats the pair about twice a second, so the wait is
    short.  If no fresh pair comes within ``grace_s`` the gate warns once and
    lets the stream go on: a dead status listener must not silence a decoder.

    Not for a client that keeps no status listener: its pair only ages.
    """

    def __init__(self, max_age_s: float = 5.0, grace_s: float = 30.0,
                 mono_fn: Callable[[], float] = time.monotonic):
        self.max_age_s = max_age_s
        self.grace_s = grace_s
        self._mono = mono_fn
        self._since: Optional[float] = None
        self._warned = False

    def ready(self, channel_info) -> bool:
        age_fn = getattr(channel_info, "anchor_age_s", None)
        if not callable(age_fn):        # no radiod pair, or an older ka9q-python
            return True
        age = age_fn()
        if age is not None and age <= self.max_age_s:
            self._since, self._warned = None, False
            return True
        now = self._mono()
        if self._since is None:
            self._since = now
        if now - self._since < self.grace_s:
            return False
        if not self._warned:
            self._warned = True
            logger.warning(
                "no fresh GPS_TIME/RTP_TIMESNAP pair from radiod in %.0f s "
                "(the one held is %s); anchoring on it, so these labels may be "
                "wrong", self.grace_s,
                "of unknown age" if age is None else f"{age:.0f} s old")
        return True


def applied_state_for_anchors(
    anchors: Iterable[Optional[AnchorUTC]],
    client_radiod: Optional[str],
    now_fn: Optional[Callable[[], float]] = None,
) -> Optional[dict]:
    """One instance's §3 ``timing_authority_applied`` block from the anchors
    of all its channels (psk/meteor: one per ChannelSink; wspr: one per
    BandRecorder), or None.

    Populated iff at least one channel is anchored and every anchored
    channel's anchor carries the authority offset — CLIENT-CONTRACT §18.7:
    a mixed state stays legal but must be VISIBLE, so it reports null here,
    never an average.  Channels not yet anchored have no label to report
    and do not veto.  The block is the newest applied anchor's own report
    plus ``channels: {total, anchored, applied}`` so the reader can see how
    many labels it stands for.
    """
    anchors = list(anchors)
    anchored = [a for a in anchors if a is not None]
    applied = [a for a in anchored if a.offset_ns is not None]
    counts = {"total": len(anchors), "anchored": len(anchored), "applied": len(applied)}
    if not anchored or len(applied) != len(anchored):
        return None
    newest = max(applied, key=lambda a: a.utc)
    block = newest.timing_authority_applied(client_radiod=client_radiod, now_fn=now_fn)
    if block is None:
        return None
    block["channels"] = counts
    return block


APPLIED_STATE_SCHEMA = "applied-state/v1"
#: A recorder writes its applied block once a minute; an inventory read
#: older than this treats the instance as not applying anything (stopped).
DEFAULT_APPLIED_STATE_MAX_AGE_S = 300.0


def write_applied_state(
    path: Path,
    block: Optional[dict],
    now_fn: Optional[Callable[[], float]] = None,
) -> None:
    """Leave the ``timing_authority_applied`` block a running recorder is
    applying where its own ``inventory --json`` (a separate process) can
    find it.  ``None`` is written explicitly: present-and-fresh-and-null
    means "running in §18 default mode", absent means "not running".
    Atomic (tmp + rename); never raises into the audio path.
    """
    now = (now_fn or time.time)()
    payload = {
        "schema": APPLIED_STATE_SCHEMA,
        "written_epoch": now,
        "written_utc": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
        "timing_authority_applied": block,
    }
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        tmp.replace(path)
    except OSError as exc:
        logger.warning("applied-state write failed at %s: %s", path, exc)


def read_applied_state(
    path: Path,
    max_age_s: float = DEFAULT_APPLIED_STATE_MAX_AGE_S,
    now_fn: Optional[Callable[[], float]] = None,
) -> Optional[dict]:
    """The block :func:`write_applied_state` left, or None when the file is
    missing, unreadable, of another schema, older than ``max_age_s`` (the
    recorder stopped writing, so nothing is being applied), or null."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("schema") != APPLIED_STATE_SCHEMA:
        return None
    try:
        written = float(data["written_epoch"])
    except (KeyError, TypeError, ValueError):
        return None
    if (now_fn or time.time)() - written > max_age_s:
        return None
    block = data.get("timing_authority_applied")
    return dict(block) if isinstance(block, dict) else None


def _parse_iso_z(s: str) -> datetime:
    if s.endswith("Z"):
        s = s[:-1]
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt
