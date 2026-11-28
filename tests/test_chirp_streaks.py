"""Per-bin background and dashes for the chirp scout's waterfall."""
import numpy as np

from hamsci_dsp.chirp.streaks import BinBackground, Dash, frame_dashes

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
