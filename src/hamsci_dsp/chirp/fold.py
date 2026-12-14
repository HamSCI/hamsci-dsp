"""Fold-and-shear over known sweep families: the chirp scout's fine view.

A chirp transmitter sweeps at rate ``r`` (Hz/s) and repeats every ``P``
seconds, locked to UTC.  At an absolute UTC instant ``u`` it sits at
``f(u mod P = 0) + r * (u mod P)``.  The fold shifts each waterfall frame back
by ``r * (u_k mod P)`` and sums the frames, so a sweep of that family stacks
into one bin: its frequency at each UTC instant where ``u mod P = 0``.

A sweep that starts phi after each whole period (propagation and site delay)
splits that fold into two stacks one sweep width apart; ``healed_fold`` joins
them, and the scores come from it.  The scout folds each family at 0.25, 0.5
and 1 s, keeps the period that scores highest, and nominates a peak only when
it also beats two null periods (0.71 and 1.37 s) at the same rate.
Whitening, fold and CFAR follow the 2026-12 survey prototype
(``survey_fold.py``) in behaviour; the healing goes beyond it.

``u_s`` holds absolute UTC seconds from radiod's ``gps_time``, never host
time and never relative to the first frame: the fold's phase depends on it.

Pure functions.  No clock reads, no I/O.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

GPS_UNIX = 315964800 - 18  # GPS epoch in Unix s, minus the 18 leap seconds

PERIODS = (0.25, 0.5, 1.0)
NULL_PERIODS = (0.71, 1.37)
PERIOD_TOL = 1e-3
GROUP_FRAC = 0.10
ALIAS_SIGMA_RATIO = 3.0  # a cross-sign alias is this much weaker than its source
SCORE_HALF_WIDTH = 3       # bins either side of a peak for period and null scores


@dataclass(frozen=True)
class Family:
    """One sweep family: rate, period, the widest sweep seen, and a key like
    ``"-25734@1"``."""
    rate_hz_s: float
    period_s: float
    sweep_bw_hz: float
    key: str


@dataclass(frozen=True)
class FoldPeak:
    """A nominated fold peak.  ``freq_hz`` is the transmitter's frequency at
    each UTC instant where ``u mod P = 0``; ``period_scores`` maps 0.25, 0.5
    and 1.0 s to the best score within ±3 bins of ``bin``.  ``bin_hz`` is
    the waterfall's bin width, which sets the phase uncertainty."""
    family: Family
    bin: int
    freq_hz: float
    sigma: float
    null_ratio: float
    period_scores: dict
    bin_hz: float


def _canonical_period(p: float) -> Optional[float]:
    for c in PERIODS:
        if abs(p - c) <= PERIOD_TOL:
            return c
    return None


def families_from_seed(entries: Sequence[tuple[float, float, float]]) -> list[Family]:
    """Group seed entries ``(rate, period, sweep_bw)`` into families.

    Periods other than 0.25, 0.5 and 1 s drop out.  Within each period and
    sign, rates sort by magnitude; a rate joins the open group when it lies
    within 10 % of that group's first rate, else it opens a new group.  A
    family's rate is its group's median, its sweep width the group's widest.
    """
    by_key: dict[tuple[float, int], list[tuple[float, float]]] = {}
    for rate, period, bw in entries:
        p = _canonical_period(float(period))
        if p is None or rate == 0:
            continue
        by_key.setdefault((p, 1 if rate > 0 else -1), []).append((float(rate), float(bw)))
    out: list[Family] = []
    for (p, _sgn), members in by_key.items():
        members.sort(key=lambda m: abs(m[0]))
        groups: list[list[tuple[float, float]]] = []
        for m in members:
            if groups and abs(m[0] - groups[-1][0][0]) <= GROUP_FRAC * abs(groups[-1][0][0]):
                groups[-1].append(m)
            else:
                groups.append([m])
        for g in groups:
            rate = float(np.median([m[0] for m in g]))
            out.append(Family(rate_hz_s=rate, period_s=p,
                              sweep_bw_hz=max(m[1] for m in g),
                              key=f"{round(rate)}@{p:g}"))
    out.sort(key=lambda f: (f.period_s, abs(f.rate_hz_s), f.rate_hz_s))
    return out


def whiten(power_db: np.ndarray) -> np.ndarray:
    """Each bin minus its median over the dwell, over max(1.4826·MAD, 0.25 dB),
    clipped to [-5, 8].  K×N in, K×N float32 out."""
    q = np.asarray(power_db, dtype=np.float32)
    med = np.median(q, 0)
    mad = 1.4826 * np.median(np.abs(q - med), 0)
    z = (q - med) / np.maximum(mad, 0.25)
    return np.clip(z, -5, 8).astype(np.float32)


def _shifts(u_s: np.ndarray, rate_hz_s: float, period_s: float, bin_hz: float,
            n: int) -> np.ndarray:
    return np.rint(rate_hz_s * np.mod(u_s, period_s) / bin_hz).astype(np.int64) % n


def fold(z: np.ndarray, u_s: np.ndarray, rate_hz_s: float, period_s: float,
         bin_hz: float) -> np.ndarray:
    """Shift frame k by round(r·(u_k mod P)/bin) circularly and sum, / sqrt(K):
    ``acc[i] = Σ_k z[k, (i + s_k) mod N] / sqrt(K)``."""
    k_frames, n = z.shape
    acc = np.zeros(n, np.float32)
    if k_frames == 0:
        return acc
    s = _shifts(np.asarray(u_s, dtype=np.float64), rate_hz_s, period_s, bin_hz, n)
    for k in range(k_frames):
        sk = int(s[k])
        if sk == 0:
            acc += z[k]
        else:
            acc[:n - sk] += z[k, sk:]
            acc[n - sk:] += z[k, :sk]
    return acc / np.float32(np.sqrt(k_frames))


def healed_fold(z: np.ndarray, u_s: np.ndarray, rate_hz_s: float, period_s: float,
                bin_hz: float) -> np.ndarray:
    """``fold`` with the sweep's start phase left free: the fold of a sweep
    that starts any time within the period, healed into one stack.

    A sweep starting phi after each whole period splits the plain fold in
    two: frames with u mod P >= phi stack at f(start) + |r|·phi beyond the
    start edge, the rest one sweep width, round(r·P/bin) bins, away.  The
    fold therefore also reads, for each bin, the frames on one side of a
    split point from that partner bin and keeps the best split: frames with
    u mod P below a split up to P/2 read one sweep width along the sweep
    (the stack lands beyond the start edge), frames at or above a split from
    P/2 read one sweep width back (the stack lands in the band).  The larger
    share of the sweep thus stays where the plain fold put it, and a sweep
    at its true period stacks whole at any phi, while one folded at half or
    twice its period still stacks at most half: the period choice holds.
    Each frame still adds one row, so the noise matches ``fold``'s.  Bins
    wrap mod N as in ``fold``."""
    zz = np.asarray(z, dtype=np.float32)
    k_frames, n = zz.shape
    if k_frames == 0:
        return np.zeros(n, np.float32)
    u = np.asarray(u_s, dtype=np.float64)
    s = _shifts(u, rate_hz_s, period_s, bin_hz, n)
    w = int(round(rate_hz_s * period_s / bin_hz))
    # Row k of view[k, j] is z[k] rotated left by j: no modulo per bin.
    view = np.lib.stride_tricks.sliding_window_view(
        np.concatenate([zz, zz], axis=1), n, axis=1)
    plain = view[np.arange(k_frames), s]
    acc = plain.sum(0)
    m = np.mod(u, period_s)
    gain = np.zeros(n, np.float32)
    for side, sel, order in ((w, m < period_s / 2, np.argsort(m)),
                             (-w, m >= period_s / 2, np.argsort(-m))):
        ks = order[sel[order]]
        if len(ks) == 0:
            continue
        d = view[ks, (s[ks] + side) % n] - plain[ks]
        gain = np.maximum(gain, np.cumsum(d, 0).max(0))
    return (acc + gain) / np.float32(np.sqrt(k_frames))


def cfar(a: np.ndarray) -> np.ndarray:
    """Score against the fold's own noise: (a − median a) / (1.4826·MAD a)."""
    m = np.median(a)
    sd = 1.4826 * np.median(np.abs(a - m))
    return (a - m) / max(float(sd), 1e-6)


def _peaks(a: np.ndarray, thr: float, nms: int, cap: int) -> list[tuple[int, float]]:
    b = a.astype(np.float64, copy=True)
    out: list[tuple[int, float]] = []
    while len(out) < cap:
        i = int(np.argmax(b))
        if b[i] < thr:
            break
        out.append((i, float(b[i])))
        b[max(0, i - nms):min(len(b), i + nms + 1)] = -1e9
    return out


def _window_max(a: np.ndarray, i: int) -> float:
    return float(a[max(0, i - SCORE_HALF_WIDTH):i + SCORE_HALF_WIDTH + 1].max())


def fold_dwell(power_db: np.ndarray, u_s: np.ndarray, *, f0_hz: float, bin_hz: float,
               families: Sequence[Family], nominate_sigma: float = 8.0,
               null_contrast: float = 1.5, nms_bins: int = 40,
               max_peaks: int = 12) -> list[FoldPeak]:
    """Fold one dwell (K frames × N bins of dB, bin 0 at ``f0_hz``) over the
    families and return the nominated peaks, strongest first.

    Each family folds (``healed_fold``) at 0.25, 0.5 and 1 s; a peak keeps
    the period that scores highest within ±3 bins.  It counts when its score reaches
    ``nominate_sigma`` and ``null_contrast`` times the best score within ±3
    bins of the 0.71 s and 1.37 s folds at the same rate, and when it lies at
    least round(|r|·P/bin) bins from either edge (closer, the circular fold
    may have wrapped it; such a peak, like one the null contrast refuses,
    still suppresses its neighbours).  Non-maximum suppression over
    ±``nms_bins`` runs within each family and then across families.  A weaker
    peak of the same period and rate one sweep width from a stronger one
    (the other half of a split sweep) drops out.  A weaker peak at another
    period that sits where a stronger sweep of the same rate lands when folded
    at that period (its fold image) drops out too, as does a peak of the
    opposite sign and similar |rate| within a 3× stronger peak's sweep span
    (a frame-grid alias of that sweep).
    """
    q = np.asarray(power_db)
    u = np.asarray(u_s, dtype=np.float64)
    if q.ndim != 2 or q.shape[0] != len(u):
        raise ValueError("power_db must be K×N with one u_s per frame")
    if q.shape[0] == 0:
        return []
    z = whiten(q)
    n = z.shape[1]
    # A frame's sweep: how far a sweep moves between two frames, in bins.  The
    # halves of a split sweep land up to this far short of the nominal width.
    frame_s = float(np.median(np.diff(u))) if len(u) > 1 else 0.0
    cands: list[tuple[FoldPeak, bool]] = []
    for f in families:
        scores = {p: cfar(healed_fold(z, u, f.rate_hz_s, p, bin_hz)) for p in PERIODS}
        best = np.max(np.stack([scores[p] for p in PERIODS]), 0)
        found = _peaks(best, nominate_sigma, nms_bins, max_peaks)
        if not found:
            continue
        nulls = [cfar(healed_fold(z, u, f.rate_hz_s, p, bin_hz)) for p in NULL_PERIODS]
        for i, _ in found:
            ps = {p: _window_max(scores[p], i) for p in PERIODS}
            period = max(PERIODS, key=lambda p: (ps[p], p))
            sigma = ps[period]
            if sigma < nominate_sigma:
                continue
            null_max = max(_window_max(a, i) for a in nulls)
            refused = sigma < null_contrast * null_max
            margin = int(round(abs(f.rate_hz_s) * period / bin_hz))
            at_edge = refused or i < margin or i > n - 1 - margin
            fam = f if period == f.period_s else Family(
                rate_hz_s=f.rate_hz_s, period_s=period, sweep_bw_hz=f.sweep_bw_hz,
                key=f"{round(f.rate_hz_s)}@{period:g}")
            cands.append((FoldPeak(
                family=fam, bin=i, freq_hz=f0_hz + i * bin_hz, sigma=sigma,
                null_ratio=sigma / null_max if null_max > 0 else float("inf"),
                period_scores=ps, bin_hz=float(bin_hz)), at_edge))
    # Edge peaks, and peaks the null contrast refuses, stay in the selection,
    # so they still suppress their neighbours, images and wrap partners, and
    # drop out only of the report.
    cands.sort(key=lambda c: -c[0].sigma)
    kept: list[FoldPeak] = []
    out: list[FoldPeak] = []
    for c, at_edge in cands:
        if len(out) >= max_peaks:
            break
        if any(abs(c.bin - k.bin) <= nms_bins or _is_image(c, k, bin_hz, n)
               or _is_wrap(c, k, bin_hz, n, frame_s)
               or _is_alias(c, k, bin_hz, n)
               for k in kept):
            continue
        kept.append(c)
        if not at_edge:
            out.append(c)
    return out


def _is_image(c: FoldPeak, k: FoldPeak, bin_hz: float, n_bins: int) -> bool:
    """Whether weaker peak ``c`` is where stronger peak ``k``'s sweep lands
    when folded at the wrong one of their two periods.

    A sweep folded at a period n times shorter or longer than its own (n = 2
    or 4 here) stacks at n places, ``r·j·P_short/bin`` bins apart (j = 0..n-1);
    all but j = 0 are images.  The shorter fold of a long sweep puts them on
    one side of the top bin, the longer fold of a short sweep on the other, so
    both signs of j count.  The healed fold can also read each stack one
    sweep width (n steps, at the longer period) along, so j runs to 2n - 1.
    Bins compare mod N: the fold is circular."""
    rk, rc = k.family.rate_hz_s, c.family.rate_hz_s
    pk, pc = k.family.period_s, c.family.period_s
    if pc == pk or rk * rc <= 0 or abs(rc - rk) > GROUP_FRAC * abs(rk):
        return False
    p_short, p_long = min(pk, pc), max(pk, pc)
    n = int(round(p_long / p_short))
    step = rk * p_short / bin_hz
    for j in range(1, 2 * n):
        for sgn in (1, -1):
            d = (c.bin - (k.bin + sgn * j * step)) % n_bins
            if min(d, n_bins - d) <= SCORE_HALF_WIDTH:
                return True
    return False


def _is_wrap(c: FoldPeak, k: FoldPeak, bin_hz: float, n_bins: int,
             frame_s: float = 0.0) -> bool:
    """Whether weaker peak ``c`` is the other half of stronger peak ``k``'s
    split sweep: the same period, the same sign and rate within 10 %, and
    from one frame's sweep (round(|r|·frame_s/bin)) short of the sweep width
    w = round(|r|·P/bin) to w itself, ±3 bins, either way round the circle
    (mod N).  A sweep that starts part-way into its period stacks in two
    places about one sweep width apart; on real frames the split falls
    between frames, so the halves land short of w, by up to a frame's sweep
    (SIGMA 11-19: 168 bins against 172, frames 0.15 s apart), never long.

    Blind zone: a real weaker transmitter of the same family that sits in
    that window drops as a split half.  At -25734@1, 150 Hz bins and 0.15 s
    frames the window spans 143-175 bins, 21.5-26.3 kHz from the stronger
    peak.  A symmetric window (w ± 29) would widen it to 30.1 kHz."""
    rk, rc = k.family.rate_hz_s, c.family.rate_hz_s
    if (abs(c.family.period_s - k.family.period_s) > 1e-9 or rk * rc <= 0
            or abs(rc - rk) > GROUP_FRAC * abs(rk)):
        return False
    w = int(round(abs(rk) * k.family.period_s / bin_hz))
    short = int(round(abs(rk) * max(frame_s, 0.0) / bin_hz))
    lo, hi = w - short - SCORE_HALF_WIDTH, w + SCORE_HALF_WIDTH
    d = (c.bin - k.bin) % n_bins
    return lo <= d <= hi or lo <= n_bins - d <= hi


def _is_alias(c: FoldPeak, k: FoldPeak, bin_hz: float, n_bins: int) -> bool:
    """Whether weaker peak ``c`` is an opposite-sign alias of stronger peak
    ``k``: |rate| within 10 %, ``k`` at least ``ALIAS_SIGMA_RATIO`` times as
    strong, and ``c`` within the two peaks' sweep spans, round(|r|·P/bin)
    bins each (mod N): the healed fold may carry an alias one sweep width
    further.  On a regular frame grid a few frame phases of a strong sweep
    can stack in the opposite-sign fold (15 s on an exact 0.15 s grid: ~9
    sigma beside ~76)."""
    rk, rc = k.family.rate_hz_s, c.family.rate_hz_s
    if rk * rc >= 0 or abs(abs(rc) - abs(rk)) > GROUP_FRAC * abs(rk):
        return False
    if k.sigma < ALIAS_SIGMA_RATIO * c.sigma:
        return False
    span = int(round((abs(rk) * k.family.period_s + abs(rc) * c.family.period_s)
                     / bin_hz))
    d = (c.bin - k.bin) % n_bins
    return min(d, n_bins - d) <= span


def arrival_phase(peak: FoldPeak, sweep_lo_hz: Optional[float]
                  ) -> tuple[Optional[float], float]:
    """How far into its sweep the transmitter stands at each whole period, as
    (phase_s, sigma_s).

    The peak's frequency is where the transmitter sits at each UTC instant
    with ``u mod P = 0``.  A rising sweep starts at ``sweep_lo``, a falling one
    at ``sweep_hi = sweep_lo + bw``; phase_s is the time from that start to
    the peak frequency, mod P.  The sweep therefore starts (−phase_s) mod P
    after each whole period.  ``None`` without ``sweep_lo``.  sigma_s is one
    bin of frequency over the rate.
    """
    rate = peak.family.rate_hz_s
    period = peak.family.period_s
    sigma_s = peak.bin_hz / abs(rate)
    if sweep_lo_hz is None:
        return None, sigma_s
    start = sweep_lo_hz if rate > 0 else sweep_lo_hz + peak.family.sweep_bw_hz
    return float(np.mod((peak.freq_hz - start) / rate, period)), sigma_s
