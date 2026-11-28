"""Per-bin background and dashes for the chirp scout's waterfall.

A radiod spectrum frame gives power in dB per bin.  ``BinBackground`` keeps
a slow per-bin average so steady carriers drop out of the excess.
``frame_dashes`` turns one frame's excess into short runs of bright bins
("dashes"): at a few frames a second, a chirp sweep shows as one dash per
frame.  ``find_streaks`` fits lines through the dashes: one ``Streak`` per
repeating source, with its rate, span and period.

Pure functions and numpy.  No clock reads, no I/O.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

HOLD_DB = 6.0
MAD_FLOOR_DB = 0.5


class BinBackground:
    """Exponential average in dB for each bin, with a hold on bright bins.

    The first frame seeds the background.  A bin whose excess exceeds
    ``hold_db`` updates at one tenth the rate, so a sweep passing through
    does not lift the floor.
    """

    def __init__(self, n_bins: int, tau_frames: float = 150.0, hold_db: float = HOLD_DB):
        self.n_bins = n_bins
        self.alpha = 1.0 / tau_frames
        self.hold_db = hold_db
        self.background: np.ndarray | None = None

    def update(self, power_db: np.ndarray) -> np.ndarray:
        """Return the frame's excess over the background, then fold it in."""
        p = np.asarray(power_db, dtype=float)
        if p.shape != (self.n_bins,):
            raise ValueError(f"power_db must have shape ({self.n_bins},)")
        if self.background is None:
            self.background = p.copy()
            return np.zeros(self.n_bins)
        excess = p - self.background
        alpha = np.where(excess > self.hold_db, self.alpha / 10.0, self.alpha)
        self.background += alpha * excess
        return excess


@dataclass(frozen=True)
class Dash:
    """A run of bright adjacent bins in one frame."""
    t_s: float
    f_lo_hz: float
    f_hi_hz: float
    peak_db: float

    @property
    def f_hz(self) -> float:
        return 0.5 * (self.f_lo_hz + self.f_hi_hz)


def frame_dashes(excess_db, *, f0_hz: float, bin_hz: float, t_s: float,
                 k_mad: float = 6.0, min_bins: int = 2,
                 max_dashes: int = 200) -> tuple[list[Dash], float, bool]:
    """Find dashes in one frame's excess; return (dashes, median_excess_db, burst).

    A bin passes when its excess exceeds ``k_mad`` times the frame's median
    absolute excess (floored at 0.5 dB).  A dash is a maximal run of at
    least ``min_bins`` passing bins.  More than ``max_dashes`` runs mark a
    burst (lightning, switching noise): the frame yields no dashes.
    """
    ex = np.asarray(excess_db, dtype=float)
    median = float(np.median(ex))
    threshold = k_mad * max(float(np.median(np.abs(ex))), MAD_FLOOR_DB)
    passing = np.concatenate(([False], ex > threshold, [False]))
    edges = np.flatnonzero(np.diff(passing.astype(np.int8)))
    runs = [(a, b - 1) for a, b in zip(edges[0::2], edges[1::2]) if b - a >= min_bins]
    if len(runs) > max_dashes:
        return [], median, True
    dashes = [Dash(t_s=t_s, f_lo_hz=f0_hz + a * bin_hz, f_hi_hz=f0_hz + b * bin_hz,
                   peak_db=float(ex[a:b + 1].max())) for a, b in runs]
    return dashes, median, False


# --- the line search -------------------------------------------------------

SLOPE_BIN_HZ_S = 100.0      # slope histogram: linear bins of 100 Hz/s ...
SLOPE_BIN_FRAC = 0.002      # ... widening to 0.2 % of the slope
PAIR_FRAMES = 3             # pair each dash with the next three frames
PEAK_SIGMA = 5.0            # a rate peak must stand bg + 5 sqrt(bg) + 5 votes high
PEAK_WINDOW_BINS = 100      # neighbourhood for that background, each side
MAX_GAP_FRAMES = 3.5        # a sweep never spans a gap longer than this
CHANCE_CHAINS = 0.1         # random dash chains a sweep's length may admit, all rates together
SPAN_AGREE = 0.20           # sweeps of one source share their band within 20 %
LEVEL_GAP_DB = 3.0          # families differing this much in level stay apart
LEVEL_MIN_SWEEPS = 3
PERIOD_TOL = 0.03           # a start is explained within 3 % of the period
PERIOD_NEIGHBOURS = 50      # trial periods from each start's next 50 starts
MAX_PEAK_TRIES = 32         # rate peaks tried per call, found or not


@dataclass(frozen=True)
class Streak:
    """One repeating chirp source found on the waterfall.

    ``rate_hz_per_s`` is signed (positive sweeps up).  ``period_s`` is None
    for a single sweep; ``duration_s`` is None when the sweep fills (95 % or
    more of) its period.  ``starts_s`` holds each sweep's start, sorted.
    """
    centre_hz: float
    span_hz: float
    rate_hz_per_s: float
    period_s: Optional[float]
    duration_s: Optional[float]
    snr_db: float
    n_sweeps: int
    fit_score: float
    clipped: bool
    starts_s: tuple[float, ...]


def _slope_index(s):
    """Signed position on the slope histogram: 100 Hz/s bins, then 0.2 % bins."""
    s = np.asarray(s, dtype=float)
    a = np.abs(s)
    knee = SLOPE_BIN_HZ_S / SLOPE_BIN_FRAC
    g = np.where(a <= knee, a / SLOPE_BIN_HZ_S,
                 knee / SLOPE_BIN_HZ_S + np.log(np.maximum(a, knee) / knee) / np.log1p(SLOPE_BIN_FRAC))
    return np.sign(s) * g


@dataclass
class _Sweep:
    idx: np.ndarray         # dashes within two bins of the line (leading edge)
    tail: list              # a closing piece matched by its trailing edge
    lo: float
    hi: float
    t_first: float
    t_last: float
    cut: bool               # no frame seen just before or just after it


class _Search:
    """State for one ``find_streaks`` call: dash arrays and the pair list."""

    def __init__(self, dashes, view_lo_hz, view_hi_hz, bin_hz, frame_s,
                 rate_min, rate_max, min_dashes):
        order = sorted(range(len(dashes)), key=lambda i: dashes[i].t_s)
        d = [dashes[i] for i in order]
        self.t = np.array([x.t_s for x in d], dtype=float)
        self.lo = np.array([x.f_lo_hz for x in d], dtype=float)
        self.hi = np.array([x.f_hi_hz for x in d], dtype=float)
        self.pk = np.array([x.peak_db for x in d], dtype=float)
        self.view = (view_lo_hz, view_hi_hz)
        self.bin_hz, self.frame_s = bin_hz, frame_s
        self.min_dashes = min_dashes
        self.rate_min = rate_min
        self.frames = np.unique(self.t)
        self.min_sweep = self._min_sweep(max(2, min_dashes // 2))
        self.active = np.ones(self.t.size, bool)
        self._pairs(rate_min, rate_max)

    def _min_sweep(self, floor):
        """Fewest on-line dashes a sweep needs in this dwell's dash density.

        A random dash lands within two bins of a line in one of the next
        three frames with chance p; N dashes make about N p^(m-1) random
        chains of m at each rate tried.  A sweep needs the smallest
        m >= ``floor`` for which fewer than CHANCE_CHAINS such chains are
        expected over all MAX_PEAK_TRIES rates.
        """
        n = self.t.size
        n_frames = max(1.0, np.ptp(self.t) / self.frame_s + 1.0)
        width = max(self.view[1] - self.view[0], self.bin_hz)
        p = min(PAIR_FRAMES * (n / n_frames) * 4.0 * self.bin_hz / width, 0.9)
        m = floor
        while n * p ** (m - 1) > CHANCE_CHAINS / MAX_PEAK_TRIES and m < 50:
            m += 1
        return m

    def _pairs(self, rate_min, rate_max):
        """Pair each dash with the dashes of the next three frames.

        The slope uses the leading edge (top of an up-going dash, bottom of a
        down-going one): a frame integrates since the previous frame, so the
        leading edge marks where the sweep stood at the frame's own time.
        """
        times, first = np.unique(self.t, return_index=True)
        bounds = np.append(first, self.t.size)
        mid = self.lo + self.hi
        pa, pb, ps = [], [], []
        # Pairs are kept only when their slope is a rate we look for: a
        # dense frame pairs quadratically, and most pairs are not.
        for i in range(times.size):
            a = np.arange(bounds[i], bounds[i + 1])
            for j in range(i + 1, min(i + 1 + PAIR_FRAMES, times.size)):
                dt = times[j] - times[i]
                b = np.arange(bounds[j], bounds[j + 1])
                aa, bb = np.repeat(a, b.size), np.tile(b, a.size)
                up = mid[bb] > mid[aa]
                sl = np.where(up, self.hi[bb] - self.hi[aa], self.lo[bb] - self.lo[aa]) / dt
                ok = (np.abs(sl) >= rate_min) & (np.abs(sl) <= rate_max) & ((sl > 0) == up)
                pa.append(aa[ok])
                pb.append(bb[ok])
                ps.append(sl[ok])
        pa = np.concatenate(pa) if pa else np.zeros(0, int)
        pb = np.concatenate(pb) if pb else np.zeros(0, int)
        ps = np.concatenate(ps) if ps else np.zeros(0)
        self.pa, self.pb, self.ps, self.pdt = pa, pb, ps, self.t[pb] - self.t[pa]
        # Links for the sweep clustering: pairs at a sought rate, near in
        # time, sorted by slope so each rate reads only its own window.
        near = np.flatnonzero(self.pdt <= MAX_GAP_FRAMES * self.frame_s)
        near = near[np.argsort(ps[near], kind="stable")]
        self.la, self.lb, self.ls = pa[near], pb[near], ps[near]
        self.dt_min = float(self.pdt[near].min()) if near.size else self.frame_s
        # Each pair votes over its slope's uncertainty: one frequency bin on
        # each edge over the time step, plus one histogram bin.
        e = self.bin_hz / self.pdt + np.maximum(SLOPE_BIN_HZ_S, SLOPE_BIN_FRAC * np.abs(self.ps))
        self.p_lo = np.floor(_slope_index(self.ps - e)).astype(int)
        self.p_hi = np.floor(_slope_index(self.ps + e)).astype(int)
        self.offset = int(np.ceil(_slope_index(2.0 * max(rate_max, 1.0)))) + 2

    def peaks(self, tried):
        """Rate peaks among the active dashes' pairs, strongest first."""
        live = self.active[self.pa] & self.active[self.pb]
        n = 2 * self.offset + 1
        diff = np.zeros(n + 1)
        np.add.at(diff, np.clip(self.p_lo[live] + self.offset, 0, n - 1), 1.0)
        np.add.at(diff, np.clip(self.p_hi[live] + self.offset + 1, 0, n), -1.0)
        c = np.cumsum(diff)[:n]
        left, right = np.r_[-1.0, c[:-1]], np.r_[c[1:], -1.0]
        cand = np.flatnonzero((c > left) & (c >= right) & (c >= self.min_dashes))
        out = []
        for k in cand:
            if k in tried:
                continue
            bg = float(np.median(c[max(0, k - PEAK_WINDOW_BINS):k + PEAK_WINDOW_BINS + 1]))
            if c[k] >= bg + PEAK_SIGMA * (np.sqrt(bg) + 1.0):
                out.append((c[k], k))
        out.sort(reverse=True)
        return [k for _, k in out], live

    def peak_rate(self, k, live):
        """Median slope of the live pairs whose vote covers bin ``k``."""
        b = k - self.offset
        m = live & (self.p_lo <= b) & (self.p_hi >= b)
        return float(np.median(self.ps[m])) if m.any() else None

    def lead(self, r):
        return self.hi if r > 0 else self.lo

    def trail(self, r):
        return self.lo if r > 0 else self.hi

    def tol(self, r):
        return 2.0 * self.bin_hz + abs(r) * 0.03

    def clusters(self, r):
        """Single-linkage clusters of active dashes on intercept u = f - r t.

        Two dashes link when their intercepts agree within ``tol(r)`` and
        they lie within the next three frames and MAX_GAP_FRAMES frame times
        of each other.  Linking only near neighbours in time keeps a busy
        band from chaining all its dashes into one cluster through the
        intercept alone, and no sweep bridges a gap.
        """
        u = self.lead(r) - r * self.t
        # |u_a - u_b| <= tol needs |slope - r| <= tol / dt: read that window.
        w = self.tol(r) / self.dt_min
        i0, i1 = np.searchsorted(self.ls, [r - w, r + w], side="left")
        a, b = self.la[i0:i1], self.lb[i0:i1]
        m = self.active[a] & self.active[b]
        a, b = a[m], b[m]
        keep = np.abs(u[a] - u[b]) <= self.tol(r)
        # Propagate labels over linked dashes only: an unlinked dash is a
        # cluster of one, below any sweep's minimum.
        a, b = a[keep], b[keep]
        mark = np.zeros(self.t.size, bool)
        mark[a] = True
        mark[b] = True
        nodes = np.flatnonzero(mark)
        if nodes.size == 0:
            return []
        pos = np.cumsum(mark) - 1
        a, b = pos[a], pos[b]
        lab = np.arange(nodes.size)
        while True:
            old = lab.copy()
            np.minimum.at(lab, a, lab[b])
            np.minimum.at(lab, b, lab[a])
            lab = lab[lab]
            if np.array_equal(lab, old):
                break
        big = np.bincount(lab, minlength=nodes.size) >= self.min_sweep
        sel = np.flatnonzero(big[lab])
        if sel.size == 0:
            return []
        sel = sel[np.lexsort((self.t[nodes[sel]], lab[sel]))]
        cuts = np.flatnonzero(np.diff(lab[sel])) + 1
        return np.split(nodes[sel], cuts)

    def split_gaps(self, g):
        """Pieces of time-sorted ``g`` with no gap over MAX_GAP_FRAMES frames.

        A piece needs ``min_sweep`` distinct frames: a sweep leaves one dash
        per frame on its line, and overlapping noise dashes in one frame
        must not count as several.
        """
        cuts = np.flatnonzero(np.diff(self.t[g]) > MAX_GAP_FRAMES * self.frame_s) + 1
        return [p for p in np.split(g, cuts)
                if p.size >= self.min_sweep and np.unique(self.t[p]).size >= self.min_sweep]

    def too_slow(self, r):
        """A refined rate below the search's minimum (exactly 0 when the fit
        runs on a carrier's fixed edge): the candidate goes."""
        return r == 0 or abs(r) < self.rate_min

    def ls_rate(self, groups, r):
        """Least-squares slope with one intercept per sweep."""
        num = den = 0.0
        f = self.lead(r)
        for g in groups:
            t = self.t[g]
            if t.size < 2 or np.ptp(t) <= 0:
                continue
            tc = t - t.mean()
            num += float(np.sum(tc * (f[g] - f[g].mean())))
            den += float(np.sum(tc * tc))
        return num / den if den > 0 else r

    def on_line(self, g, r):
        """The dashes of cluster ``g`` within two bins of its line at rate ``r``.

        A closing piece clustered with its sweep has its leading edge stopped
        at the sweep's end, off the line; it would bias the rate.
        """
        res = self.lead(r)[g] - r * self.t[g]
        return g[np.abs(res - np.median(res)) <= 2.0 * self.bin_hz]

    def sweeps(self, r0):
        """Sweeps at rate ``r0``: cluster, refine the rate twice, attach tails."""
        r = r0
        for _ in range(2):
            groups = self.clusters(r)
            if not groups:
                return r, []
            r_new = self.ls_rate([self.on_line(g, r) for g in groups], r)
            if (r_new > 0) != (r > 0) or self.too_slow(r_new):
                return r, []
            r = r_new
        # A sweep keeps only the dashes on its line: with a wide intercept
        # tolerance at fast rates, a cluster also gathers random dashes.
        groups = [p for g in self.clusters(r) for p in self.split_gaps(self.on_line(g, r))]
        lead, trail = self.lead(r), self.trail(r)
        used = np.zeros(self.t.size, bool)
        for g in groups:
            used[g] = True
        out = []
        for g in groups:
            u = float(np.median(lead[g] - r * self.t[g]))
            t_last = float(self.t[g].max())
            tail = []
            # The frame after the sweep ends holds its closing piece: that
            # piece's trailing edge sits on the line at the previous frame.
            nxt = np.flatnonzero(self.active & ~used & (self.t > t_last)
                                 & (self.t <= t_last + 1.6 * self.frame_s))
            if nxt.size:
                miss = np.abs(trail[nxt] - (u + r * t_last))
                j = int(nxt[np.argmin(miss)])
                if miss.min() <= self.tol(r):
                    tail.append(j)
                    used[j] = True
            allg = np.concatenate([g, np.array(tail, int)])
            t_first, t_end = float(self.t[g].min()), float(self.t[allg].max())
            k0 = np.searchsorted(self.frames, t_first)
            k1 = np.searchsorted(self.frames, t_end, side="right")
            cut = (k0 == 0 or t_first - self.frames[k0 - 1] > 1.5 * self.frame_s
                   or k1 == self.frames.size or self.frames[k1] - t_end > 1.5 * self.frame_s)
            out.append(_Sweep(idx=g, tail=tail, lo=float(self.lo[allg].min()),
                              hi=float(self.hi[allg].max()), t_first=t_first,
                              t_last=t_last, cut=bool(cut)))
        return r, out


def _trim(st, s, lo, hi):
    """Sweep ``s`` cut to the dashes inside [lo, hi]; None if too few remain."""
    keep = s.idx[(st.lo[s.idx] >= lo) & (st.hi[s.idx] <= hi)]
    if keep.size == s.idx.size:
        return s
    if keep.size < st.min_sweep:
        return None
    tail = [j for j in s.tail if st.lo[j] >= lo and st.hi[j] <= hi]
    allg = np.concatenate([keep, np.array(tail, int)])
    return _Sweep(idx=keep, tail=tail, lo=float(st.lo[allg].min()), hi=float(st.hi[allg].max()),
                  t_first=float(st.t[keep].min()), t_last=float(st.t[keep].max()), cut=s.cut)


def _groups_by_band(st, sweeps):
    """Group sweeps that share their band (low and high edges within 20 %).

    The seed of each group is the sweep whose band most others share.  A
    sweep that overruns the seed's band (a stray dash on its line's
    extension) is trimmed to it first.  A sweep cut short (no frame seen
    just before or after it: the dwell's edge, or a dropped frame) joins
    when its band lies inside the group's.
    """
    if not sweeps:
        return []
    lo = np.array([s.lo for s in sweeps])
    hi = np.array([s.hi for s in sweeps])
    tol = SPAN_AGREE * np.maximum(hi - lo, 1.0)
    support = ((np.abs(lo[None, :] - lo[:, None]) <= tol[:, None])
               & (np.abs(hi[None, :] - hi[:, None]) <= tol[:, None])).sum(axis=1)
    left = sorted(range(len(sweeps)),
                  key=lambda i: (-support[i], -sweeps[i].idx.size, sweeps[i].t_first))
    groups = []
    while left:
        seed = sweeps[left[0]]
        a, b, tl = seed.lo, seed.hi, tol[left[0]]
        rest_idx = np.array(left[1:], int)
        near = rest_idx[(lo[rest_idx] < b + tl) & (hi[rest_idx] > a - tl)] if rest_idx.size else rest_idx
        grp, taken = [seed], set()
        for i in near:
            s = _trim(st, sweeps[i], a - tl, b + tl)
            if s is None:
                continue
            agree = abs(s.lo - a) <= tl and abs(s.hi - b) <= tl
            if agree or s.cut:
                grp.append(s)
                taken.add(int(i))
        groups.append(grp)
        left = [i for i in left[1:] if i not in taken]
    return groups


def _split_by_level(sweeps, level):
    """Split at the widest gap of >= 3 dB with >= 3 sweeps each side; recurse."""
    if len(sweeps) < 2 * LEVEL_MIN_SWEEPS:
        return [sweeps]
    order = sorted(sweeps, key=level)
    lv = np.array([level(s) for s in order])
    gaps = np.diff(lv)
    ok = [i for i in range(LEVEL_MIN_SWEEPS - 1, len(order) - LEVEL_MIN_SWEEPS)
          if gaps[i] >= LEVEL_GAP_DB]
    if not ok:
        return [sweeps]
    i = max(ok, key=lambda k: gaps[k])
    return _split_by_level(order[:i + 1], level) + _split_by_level(order[i + 1:], level)


def _explain(starts, p):
    """Fit start_k = t0 + n_k * p from a trial ``p``; return (explained, refined p).

    t0 starts at the circular mean phase; three least-squares passes over
    the explained starts let the fit follow a small error in ``p``.
    """
    ang = 2.0 * np.pi * starts / p
    t0 = p * np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) / (2.0 * np.pi)
    inl = np.zeros(starts.size, bool)
    for _ in range(3):
        n = np.round((starts - t0) / p)
        inl = np.abs(starts - t0 - n * p) <= PERIOD_TOL * p
        if inl.sum() < 2 or np.unique(n[inl]).size < 2:
            break
        p_new, t0 = np.polyfit(n[inl], starts[inl], 1)
        if p_new <= 0:
            break
        p = float(p_new)
    n = np.round((starts - t0) / p)
    inl = np.abs(starts - t0 - n * p) <= PERIOD_TOL * p
    return int(inl.sum()), p


def _fit_period(starts):
    """Period that explains most starts; ties go to the larger period.

    Trial periods come from the differences between each start and its
    next 50 starts, binned within 1 %: two sweeps give one trial however
    far apart.  None for fewer than two starts.
    """
    s = np.sort(np.asarray(starts, dtype=float))
    if s.size < 2:
        return None
    d = np.concatenate([s[i + 1:i + 1 + PERIOD_NEIGHBOURS] - s[i] for i in range(s.size)])
    d = np.sort(d[d > 1e-3])
    if d.size == 0:
        return None
    trials, i = [], 0
    while i < d.size:
        j = int(np.searchsorted(d, d[i] * 1.01, side="right"))
        trials.append(float(np.median(d[i:j])))
        i = j
    best = (0, 0.0)
    for p in trials:
        best = max(best, _explain(s, p))
    return best[1] if best[0] >= 2 else None


def find_streaks(dashes: Sequence[Dash], *, view_lo_hz: float, view_hi_hz: float,
                 bin_hz: float, frame_s: float, rate_min_hz_s: float = 200.0,
                 rate_max_hz_s: float = 2.0e6, min_dashes: int = 4) -> list[Streak]:
    """Fit chirp lines through a dwell's dashes; return one Streak per source.

    Rates come from a histogram of pair slopes; each strong rate gives
    sweeps (dashes sharing an intercept), and sweeps sharing a band and a
    level form a family whose start times give the period.  A rate's
    families claim their dashes before the next rate is tried, so one
    source yields one streak.  Two gates keep a busy band's random dashes
    out: a rate peak must stand well above the histogram around it, and a
    sweep needs more dashes on its line as the dash density makes chance
    chains likelier.
    """
    if len(dashes) < min_dashes:
        return []
    st = _Search(dashes, view_lo_hz, view_hi_hz, bin_hz, frame_s,
                 rate_min_hz_s, rate_max_hz_s, min_dashes)
    streaks: list[Streak] = []
    tried: set = set()
    while len(tried) < MAX_PEAK_TRIES:
        peaks, live = st.peaks(tried)
        found = False
        for k in peaks[:MAX_PEAK_TRIES - len(tried)]:
            tried.add(k)
            r0 = st.peak_rate(k, live)
            if r0 is None:
                continue
            new = _streaks_at(st, r0)
            if new:
                streaks.extend(new)
                found = True
                break
        if not found:
            break
    streaks.sort(key=lambda s: (s.centre_hz, s.rate_hz_per_s))
    return streaks


def _streaks_at(st: _Search, r0: float) -> list[Streak]:
    """Streaks at one peak rate; their dashes leave the active set."""
    r, sweeps = st.sweeps(r0)
    out = []

    def members(s):
        return np.concatenate([s.idx, np.array(s.tail, int)])

    def level(s):
        return float(np.median(st.pk[members(s)]))

    for grp in _groups_by_band(st, sweeps):
        for fam in _split_by_level(grp, level):
            idx = np.concatenate([members(s) for s in fam])
            if idx.size < st.min_dashes:
                continue
            rf = st.ls_rate([s.idx for s in fam], r)
            if st.too_slow(rf):
                continue
            if (rf > 0) != (r > 0):
                rf = r
            lead, trail = st.lead(rf), st.trail(rf)
            # Intercepts at the family's own rate: an intercept taken at the
            # peak's rate would drift with time and bias the period.
            us = [float(np.median(lead[s.idx] - rf * st.t[s.idx])) for s in fam]
            lo = float(np.median([s.lo for s in fam]))
            hi = float(np.median([s.hi for s in fam]))
            span = hi - lo
            # Start = when the line crosses the family's starting edge; the
            # family's edge, not each sweep's, so a sweep cut by the dwell's
            # start still has its start where the source began it.
            edge = lo if rf > 0 else hi
            starts = sorted(float((edge - u) / rf) for u in us)
            period = _fit_period(starts) if len(fam) > 1 else None
            dur = span / abs(rf)
            duration = dur if period is None or dur < 0.95 * period else None
            good = 0
            for s, u in zip(fam, us):
                good += int(np.sum(np.abs(lead[s.idx] - (u + rf * st.t[s.idx])) <= st.bin_hz))
                for j in s.tail:
                    good += int(abs(trail[j] - (u + rf * s.t_last)) <= st.bin_hz)
            clipped = bool(np.any((st.lo[idx] <= st.view[0] + 2 * st.bin_hz)
                                  | (st.hi[idx] >= st.view[1] - 2 * st.bin_hz)))
            out.append(Streak(centre_hz=0.5 * (lo + hi), span_hz=span, rate_hz_per_s=float(rf),
                              period_s=period, duration_s=duration,
                              snr_db=float(np.median(st.pk[idx])), n_sweeps=len(fam),
                              fit_score=good / idx.size, clipped=clipped,
                              starts_s=tuple(starts)))
            st.active[idx] = False
    return out
