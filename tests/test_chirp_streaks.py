"""Per-bin background, dashes and the line search for the chirp scout's waterfall."""
import time

import numpy as np

from hamsci_dsp.chirp.streaks import BinBackground, Dash, Streak, find_streaks, frame_dashes

F0, BIN = 10.0e6, 100.0


def _noise(rng, n=1000):
    return rng.normal(0.0, 1.0, n)


def test_first_frame_seeds_background():
    bg = BinBackground(50)
    ex = bg.update(np.random.default_rng(1).normal(-90, 3, 50))
    assert ex.shape == (50,)
    assert np.all(ex == 0.0)


def test_steady_carriers_make_no_dashes():
    rng = np.random.default_rng(2)
    carriers = rng.choice(1000, 20, replace=False)
    bg = BinBackground(1000)
    for i in range(300):
        p = _noise(rng)
        p[carriers] += 30.0
        dashes, _, burst = frame_dashes(bg.update(p), f0_hz=F0, bin_hz=BIN, t_s=i * 0.15)
        if i > 0:
            assert dashes == [] and not burst


def test_moving_tone_makes_one_dash_per_frame():
    rng = np.random.default_rng(3)
    bg = BinBackground(1000)
    bg.update(_noise(rng))
    for i in range(1, 30):
        centre = 25 * i
        p = _noise(rng)
        p[centre - 2:centre + 2] += 20.0
        dashes, _, burst = frame_dashes(bg.update(p), f0_hz=F0, bin_hz=BIN, t_s=float(i))
        assert not burst and len(dashes) == 1
        d = dashes[0]
        assert d.t_s == float(i)
        assert abs(d.f_hz - (F0 + (centre - 0.5) * BIN)) <= BIN
        assert d.peak_db > 15.0


def test_sweep_does_not_lift_the_floor():
    bg = BinBackground(100)
    p = np.zeros(100)
    bg.update(p)
    before = bg.background[40]
    p[40] = 30.0
    for _ in range(10):
        bg.update(p)
    assert bg.background[40] - before < 1.0


def test_burst_frame_is_dropped():
    ex = np.zeros(3000)
    for k in range(300):
        ex[10 * k + 1:10 * k + 4] = 40.0
    dashes, _, burst = frame_dashes(ex, f0_hz=F0, bin_hz=BIN, t_s=0.0)
    assert dashes == [] and burst is True


def test_dash_geometry_and_min_bins():
    ex = np.zeros(20)
    ex[3:7] = 10.0
    ex[12] = 10.0                      # one bin only: below min_bins
    dashes, med, burst = frame_dashes(ex, f0_hz=F0, bin_hz=BIN, t_s=2.5)
    assert not burst and med == 0.0 and len(dashes) == 1
    d = dashes[0]
    assert d == Dash(t_s=2.5, f_lo_hz=F0 + 3 * BIN, f_hi_hz=F0 + 6 * BIN, peak_db=10.0)
    assert d.f_hz == F0 + 4.5 * BIN


# --- the line search ---------------------------------------------------------

SBIN = 150.0
VIEW = (4.40e6, 4.52e6)
FRAME = 0.146
CODAR = dict(centre=4.4630e6, span=25.73e3, rate=25730.0, period=1.0)


def _frame_times(rng=None, *, dwell=45.0, jitter_s=0.0, drop_every=0):
    """Frame times every FRAME s; jittered, with every drop_every-th frame lost.

    Returns (all frame times, kept mask).  A lost frame's content is lost:
    the next frame still covers only its own interval.
    """
    t = np.arange(0.0, dwell, FRAME)
    if jitter_s:
        t = np.sort(t + rng.normal(0.0, jitter_s, t.size))
    keep = np.ones(t.size, bool)
    if drop_every:
        keep[drop_every - 1::drop_every] = False
    return t, keep


def _sweep_dashes(times, keep, *, centre, span, rate, period, t_first=0.0,
                  n_sweeps=None, level=20.0, level_sd=0.0, rng=None, view=VIEW,
                  bin_hz=SBIN, grid_hz=VIEW[0]):
    """Dashes a sawtooth sweep leaves in frames that integrate since the last frame.

    Sweep k runs from t_first + k * period for span / |rate| seconds; between
    sweeps the sweep flies back unseen.  Each frame lights every bin the
    sweep crossed since the previous frame, clipped to the view.
    """
    dur = span / abs(rate)
    f_start = centre - span / 2 if rate > 0 else centre + span / 2
    if n_sweeps is None:
        ks = range(int(np.floor((times[0] - t_first) / period)) - 1,
                   int(np.ceil((times[-1] - t_first) / period)) + 1)
    else:
        ks = range(n_sweeps)
    out, seen = [], set()
    for i in range(1, times.size):
        a0, b0 = times[i - 1], times[i]
        for k in ks:
            s = t_first + k * period
            a, b = max(a0, s), min(b0, s + dur)
            if b <= a:
                continue
            lo, hi = sorted((f_start + rate * (a - s), f_start + rate * (b - s)))
            lo, hi = max(lo, view[0]), min(hi, view[1] - 1.0)
            if hi <= lo:
                continue
            ia, ib = int((lo - grid_hz) // bin_hz), int((hi - grid_hz) // bin_hz)
            if ib - ia < 1 or not keep[i]:
                continue
            seen.add(k)
            pk = level + (rng.normal(0.0, level_sd) if level_sd else 0.0)
            out.append(Dash(t_s=float(times[i]), f_lo_hz=grid_hz + ia * bin_hz,
                            f_hi_hz=grid_hz + ib * bin_hz, peak_db=float(pk)))
    return out, len(seen)


def _find(dashes, view=VIEW, bin_hz=SBIN, frame_s=FRAME):
    dashes = sorted(dashes, key=lambda d: (d.t_s, d.f_lo_hz))
    return find_streaks(dashes, view_lo_hz=view[0], view_hi_hz=view[1],
                        bin_hz=bin_hz, frame_s=frame_s)


def _assert_codar(s, rate=CODAR["rate"]):
    assert abs(s.rate_hz_per_s - rate) <= 0.01 * abs(rate)
    assert s.period_s is not None and abs(s.period_s - 1.0) <= 0.01
    assert abs(s.centre_hz - CODAR["centre"]) <= 300.0


def test_codar_sweep():
    t, keep = _frame_times()
    dashes, _ = _sweep_dashes(t, keep, t_first=0.37, **CODAR)
    streaks = _find(dashes)
    assert len(streaks) == 1
    s = streaks[0]
    assert isinstance(s, Streak)
    _assert_codar(s)
    assert s.n_sweeps >= 40 and not s.clipped
    assert list(s.starts_s) == sorted(s.starts_s)


def test_downward_sweep_keeps_its_sign():
    t, keep = _frame_times()
    dashes, _ = _sweep_dashes(t, keep, t_first=0.37, **{**CODAR, "rate": -25730.0})
    streaks = _find(dashes)
    assert len(streaks) == 1
    s = streaks[0]
    assert s.rate_hz_per_s < 0
    _assert_codar(s, rate=-25730.0)
    assert s.n_sweeps >= 40


def test_jittered_and_dropped_frames():
    rng = np.random.default_rng(5)
    t, keep = _frame_times(rng, jitter_s=0.022, drop_every=15)
    dashes, n_true = _sweep_dashes(t, keep, t_first=0.37, **CODAR)
    streaks = _find(dashes)
    assert streaks
    assert all(s.n_sweeps <= n_true for s in streaks)
    best = max(streaks, key=lambda s: s.n_sweeps)
    _assert_codar(best)


def test_two_time_slots_keep_the_true_period():
    rng = np.random.default_rng(6)
    t, keep = _frame_times()
    a, _ = _sweep_dashes(t, keep, t_first=0.2, level=20.0, level_sd=0.3, rng=rng, **CODAR)
    b, _ = _sweep_dashes(t, keep, t_first=0.7, level=12.0, level_sd=0.3, rng=rng, **CODAR)
    streaks = _find(a + b)
    assert len(streaks) == 2
    for s in streaks:
        assert abs(s.period_s - 1.0) <= 0.01
    assert sorted(round(s.snr_db) for s in streaks) == [12, 20]

    b, _ = _sweep_dashes(t, keep, t_first=0.7, level=20.0, level_sd=0.3, rng=rng, **CODAR)
    streaks = _find(a + b)
    assert len(streaks) == 1
    assert abs(streaks[0].period_s - 0.5) <= 0.005


def test_clipped_at_view_edge():
    view = (VIEW[0], CODAR["centre"])
    t, keep = _frame_times()
    dashes, _ = _sweep_dashes(t, keep, t_first=0.37, view=view, **CODAR)
    streaks = _find(dashes, view=view)
    assert streaks
    assert all(s.clipped is True for s in streaks)


def test_single_sweep_has_no_period():
    t, keep = _frame_times()
    dashes, _ = _sweep_dashes(t, keep, t_first=10.0, n_sweeps=1, **CODAR)
    streaks = _find(dashes)
    assert len(streaks) == 1
    s = streaks[0]
    assert s.period_s is None and s.n_sweeps == 1
    assert abs(s.rate_hz_per_s - CODAR["rate"]) <= 0.01 * CODAR["rate"]


def _noise_dashes(rng, times, per_frame=3.0, view=VIEW, bin_hz=SBIN):
    """Random dashes: Poisson count per frame, uniform in frequency, 2-6 bins wide."""
    n = rng.poisson(per_frame, len(times))
    t = np.repeat(np.asarray(times, dtype=float), n)
    ia = rng.integers(0, int((view[1] - view[0]) / bin_hz) - 6, t.size)
    ib = ia + rng.integers(1, 6, t.size)
    pk = rng.uniform(6.0, 20.0, t.size)
    return [Dash(t_s=float(a), f_lo_hz=view[0] + i * bin_hz, f_hi_hz=view[0] + j * bin_hz,
                 peak_db=float(p)) for a, i, j, p in zip(t, ia, ib, pk)]


def test_noise_and_carriers_make_no_streak():
    t, _ = _frame_times()
    for seed in range(7, 12):
        assert _find(_noise_dashes(np.random.default_rng(seed), t)) == []


def test_codar_in_a_busy_band_makes_one_streak():
    t, keep = _frame_times()
    dashes, _ = _sweep_dashes(t, keep, t_first=0.37, **CODAR)
    streaks = _find(dashes + _noise_dashes(np.random.default_rng(12), t))
    assert len(streaks) == 1
    _assert_codar(streaks[0])


# Coarse view: the whole HF range in 4 kHz bins, a frame every 0.4 s.
COARSE = (0.0, 64.8e6)
CBIN, CFRAME = 4000.0, 0.4


def test_two_sweep_coarse_family_keeps_its_period():
    # An ionosonde sweeping 2-30 MHz at 100 kHz/s every 900 s: a dwell
    # catches two sweeps, and the one start difference gives the period.
    t = np.arange(0.0, 1500.0, CFRAME)
    dashes, n = _sweep_dashes(t, np.ones(t.size, bool), centre=16.0e6, span=28.0e6,
                              rate=100e3, period=900.0, t_first=100.0, n_sweeps=2,
                              view=COARSE, bin_hz=CBIN, grid_hz=COARSE[0])
    assert n == 2
    streaks = _find(dashes, view=COARSE, bin_hz=CBIN, frame_s=CFRAME)
    assert len(streaks) == 1
    s = streaks[0]
    assert s.n_sweeps == 2
    assert s.period_s is not None and abs(s.period_s - 900.0) <= 9.0
    assert abs(s.rate_hz_per_s - 100e3) <= 1e3


# Bounds for the dense dwells.  On the devbox the coarse case takes ~0.7 s
# and the fine ~1.3 s (task-2 report); before the link filter they took
# ~85 s and ~17 s.  10 s and 5 s leave a loaded machine room yet still
# fail a return to quadratic work.
def test_dense_coarse_dwell_is_fast_and_empty():
    rng = np.random.default_rng(21)
    t = np.arange(0.0, 900.0, CFRAME)
    dashes = _noise_dashes(rng, t, per_frame=30.0, view=COARSE, bin_hz=CBIN)
    t0 = time.perf_counter()
    streaks = _find(dashes, view=COARSE, bin_hz=CBIN, frame_s=CFRAME)
    elapsed = time.perf_counter() - t0
    assert streaks == []
    assert elapsed < 10.0


def test_dense_fine_dwell_is_fast_and_empty():
    rng = np.random.default_rng(22)
    view = (4.0e6, 6.0e6)
    t, _ = _frame_times()
    dashes = _noise_dashes(rng, t, per_frame=60.0, view=view)
    t0 = time.perf_counter()
    streaks = _find(dashes, view=view)
    elapsed = time.perf_counter() - t0
    assert streaks == []
    assert elapsed < 5.0


def test_a_zero_refined_rate_is_dropped_not_divided_by():
    """A carrier whose low edge never moves, beside a slow down-drifting line,
    gives a candidate whose refined rate is exactly 0 Hz/s: the least-squares
    fit runs on the carrier's fixed leading (low) edge.  SIGMA's full fine
    waterfall raised ZeroDivisionError here; the candidate must go instead."""
    rng = np.random.default_rng(0)
    dashes = []
    for i in range(300):
        t = i * 0.15
        hi = 1.0e6 + 150.0 + (150.0 if rng.random() < 0.5 else 0.0)
        dashes.append(Dash(t, 1.0e6, hi, 20.0))
        f = round((1.0e6 + 3000.0 - 300.0 * (t % 10.0)) / 150.0) * 150.0
        dashes.append(Dash(t, f, f + 150.0, 15.0))
    out = find_streaks(dashes, view_lo_hz=0.99e6, view_hi_hz=1.01e6, bin_hz=150.0,
                       frame_s=0.15, rate_max_hz_s=2.0e5)
    assert all(abs(s.rate_hz_per_s) >= 200.0 for s in out)
    assert any(abs(s.rate_hz_per_s + 300.0) < 10.0 for s in out)
