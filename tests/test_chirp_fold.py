"""Fold-and-shear over known sweep families, on synthetic waterfalls."""
import numpy as np

from hamsci_dsp.chirp.fold import (
    Family, FoldPeak, arrival_phase, families_from_seed, fold, fold_dwell, whiten)

U0 = 1796650000.0
BIN_HZ = 150.0
N = 2000
F0 = 4.40e6
R = -25734.0


def fam(rate=R, period=1.0, bw=25734.0):
    return Family(rate_hz_s=rate, period_s=period, sweep_bw_hz=bw,
                  key=f"{round(rate)}@{period:g}")


FAMILIES = [fam(R, 1.0), fam(-R, 1.0), fam(2 * R, 0.5, 2 * 25734.0 * 0.5),
            fam(-2 * R, 0.5, 2 * 25734.0 * 0.5)]


def waterfall(seconds=15.0, f_top=600, rate=R, period=1.0, seed=1, phi=0.0):
    """K frames every 0.2 s on absolute UTC from U0, N(0,1) dB noise, and a
    sweep at +12 dB in bin f_top + r*((u - phi) mod P)/bin (off-screen bins
    skipped): f_top is the sweep's start bin, and it starts phi s after each
    whole period of UTC.

    Each frame time carries up to ±50 ms of jitter, as radiod's spectrum polls
    do: on an exact 0.2 s grid u mod P takes only five values, every lit bin
    stacks 1/5 of the frames, and any fold at any rate scores ~14 sigma."""
    rng = np.random.default_rng(seed)
    k = int(round(seconds / 0.2))
    u = U0 + 0.2 * np.arange(k) + rng.uniform(-0.05, 0.05, k)
    u[0] = U0
    p = rng.normal(0.0, 1.0, (len(u), N))
    if rate is not None:
        b = np.rint(f_top + rate * np.mod(u - phi, period) / BIN_HZ).astype(int)
        for k, i in enumerate(b):
            if 0 <= i < N:
                p[k, i] += 12.0
    return p, u


def run(p, u, families=FAMILIES):
    return fold_dwell(p, u, f0_hz=F0, bin_hz=BIN_HZ, families=families)


def test_fold_finds_a_sweep_at_its_top_of_second_frequency():
    p, u = waterfall()
    out = run(p, u)
    assert len(out) == 1
    pk = out[0]
    assert isinstance(pk, FoldPeak)
    assert abs(pk.bin - 600) <= 1
    assert pk.family.rate_hz_s == R
    assert pk.family.period_s == 1.0
    assert pk.sigma >= 8.0
    assert pk.freq_hz == F0 + pk.bin * BIN_HZ
    assert set(pk.period_scores) == {0.25, 0.5, 1.0}


def test_highest_period_wins_and_no_two_second_family():
    p, u = waterfall()
    out = run(p, u)
    assert all(pk.family.period_s in (0.25, 0.5, 1.0) for pk in out)
    pk = out[0]
    assert pk.period_scores[1.0] == max(pk.period_scores.values())
    assert pk.period_scores[1.0] == pk.sigma


def test_wrong_sign_scores_low():
    p, u = waterfall()
    z = whiten(p)
    from hamsci_dsp.chirp.fold import cfar
    a = cfar(fold(z, u, -R, 1.0, BIN_HZ))
    assert a.max() < 8.0
    assert not [pk for pk in run(p, u, [fam(-R, 1.0)])]


def test_carrier_does_not_nominate():
    p, u = waterfall(rate=None)
    p[:, 900] += 12.0
    assert run(p, u) == []


def test_broadband_burst_fails_null_contrast():
    p, u = waterfall(rate=None)
    burst = (u >= U0 + 5.0) & (u < U0 + 5.4 - 1e-6)
    p[burst, :] += 6.0
    assert run(p, u) == []
    # The null rule bites: a real sweep beats its null folds by its
    # null_ratio, and a contrast above that refuses it.
    p, u = waterfall()
    pk = run(p, u)[0]
    assert pk.null_ratio >= 1.5
    assert fold_dwell(p, u, f0_hz=F0, bin_hz=BIN_HZ, families=FAMILIES,
                      null_contrast=pk.null_ratio * 1.01) == []


def test_missing_frames_still_fold():
    p, u = waterfall()
    keep = ~((u >= U0 + 2.0) & (u < U0 + 3.0 - 1e-6))
    out = run(p[keep], u[keep])
    assert len(out) == 1
    assert abs(out[0].bin - 600) <= 1
    assert out[0].family.period_s == 1.0


def test_peak_near_edge_is_dropped():
    p, u = waterfall(f_top=5)
    assert run(p, u) == []
    # Whole sweep on screen, but its top sits within |r|*P/bin of the edge.
    p, u = waterfall(f_top=N - 5)
    assert run(p, u) == []


def test_families_group_by_ten_percent_and_drop_long_periods():
    fams = families_from_seed([(-25734.0, 1.0, 25000.0), (-25800.0, 1.0, 26000.0),
                               (-26000.0, 2.0, 25000.0), (51468.0, 0.5, 25000.0),
                               (51000.0, 0.5, 24000.0)])
    assert len(fams) == 2
    assert all(f.period_s in (0.25, 0.5, 1.0) for f in fams)
    neg = [f for f in fams if f.rate_hz_s < 0][0]
    assert neg.period_s == 1.0
    assert neg.rate_hz_s == np.median([-25734.0, -25800.0])
    assert neg.sweep_bw_hz == 26000.0
    assert neg.key == "-25767@1"
    pos = [f for f in fams if f.rate_hz_s > 0][0]
    assert pos.period_s == 0.5 and pos.sweep_bw_hz == 25000.0
    assert pos.key == "51234@0.5"


def _phase_err(phase, phi, period):
    """Circular distance between a phase_s and the phase a sweep starting phi
    after each whole period gives: the peak sits (-phi) mod P into its sweep."""
    d = np.mod(phase - np.mod(-phi, period), period)
    return min(d, period - d)


def test_arrival_phase_from_top_frequency():
    # The sweep starts 0.3 s after each whole second at bin 1000 (its top,
    # since it falls): the phase must say so, from the true band edge.
    bw = 25734.0
    p, u = waterfall(f_top=1000, phi=0.3)
    (pk,) = run(p, u)
    sweep_lo = F0 + 1000 * BIN_HZ - bw
    phase, sigma = arrival_phase(pk, sweep_lo)
    assert sigma == BIN_HZ / abs(R) == 150 / 25734
    assert _phase_err(phase, 0.3, 1.0) <= 2 * sigma
    assert arrival_phase(pk, None) == (None, sigma)


PHIS = (0.0, 0.1, 0.3, 0.45, 0.7)


def test_a_late_one_second_sweep_folds_to_one_peak_at_its_period():
    # A sweep starting phi after each whole second splits the 1 s fold into
    # two stacks one sweep width apart (fractions 1 - phi and phi).  Either
    # way exactly one peak reports, at 1 s, and its phase recovers phi.
    bw = 25734.0
    for phi in PHIS:
        for seed in (1, 2):
            p, u = waterfall(f_top=1000, phi=phi, seed=seed)
            out = run(p, u)
            assert [pk.family.key for pk in out] == ["-25734@1"], (phi, seed, out)
            phase, sigma = arrival_phase(out[0], F0 + 1000 * BIN_HZ - bw)
            assert _phase_err(phase, phi, 1.0) <= 2 * sigma, (phi, seed, phase)


def test_a_late_half_second_sweep_folds_to_one_peak_at_its_period():
    bw = 25734.0
    for phi in PHIS:
        for seed in (1, 2):
            p, u = waterfall(f_top=1000, rate=2 * R, period=0.5, phi=phi, seed=seed)
            out = run(p, u)
            assert [pk.family.key for pk in out] == ["-51468@0.5"], (phi, seed, out)
            phase, sigma = arrival_phase(out[0], F0 + 1000 * BIN_HZ - bw)
            assert _phase_err(phase, phi, 0.5) <= 2 * sigma, (phi, seed, phase)


def test_short_period_sweep_reports_no_long_period_phantom():
    # A 0.5 s sweep folded at 1 s stacks half-strength at f_top and at
    # f_top - r*0.5/bin; a 0.25 s sweep likewise at 0.5 and 1 s.  Only the
    # true period may report.
    fams = FAMILIES + [fam(R, 0.25, 25734.0 * 0.25)]
    for seed in (1, 2, 3):
        p, u = waterfall(rate=2 * R, period=0.5, seed=seed)
        out = run(p, u, fams)
        assert [(pk.family.period_s, abs(pk.bin - 600) <= 1) for pk in out] == [(0.5, True)]
        p, u = waterfall(rate=R, period=0.25, f_top=1000, seed=seed)
        out = run(p, u, fams)
        assert [(pk.family.period_s, abs(pk.bin - 1000) <= 1) for pk in out] == [(0.25, True)]



def exact_grid(frames, seed, f_top=600):
    """Frames on an exact 0.15 s grid (the scout's poll), no jitter."""
    rng = np.random.default_rng(seed)
    u = U0 + 0.15 * np.arange(frames)
    p = rng.normal(0.0, 1.0, (len(u), N))
    b = np.rint(f_top + R * np.mod(u, 1.0) / BIN_HZ).astype(int)
    p[np.arange(len(u)), b] += 12.0
    return p, u


def test_exact_cadence_without_jitter_discriminates_rate():
    # u mod 1 takes 20 values.  The wrong sign stays under 8 sigma, and the
    # opposite-sign 0.5 s alias a 15 s dwell stacks (~9 sigma) drops out.
    from hamsci_dsp.chirp.fold import cfar
    for frames in (67, 80, 100):           # 10, 12 and 15 s dwells
        for seed in (1, 2, 3, 7):
            p, u = exact_grid(frames, seed)
            assert cfar(fold(whiten(p), u, -R, 1.0, BIN_HZ)).max() < 8.0
            out = run(p, u)
            assert [(pk.family.key, abs(pk.bin - 600) <= 1) for pk in out] == [("-25734@1", True)]


def test_opposite_sign_sweeper_far_away_still_nominates():
    # A genuine +25734@1 sweeper 1000 bins away, comparable in strength.
    p, u = waterfall(f_top=600)
    b = np.rint(1600 - R * np.mod(u, 1.0) / BIN_HZ).astype(int)
    p[np.arange(len(u)), b] += 12.0
    out = run(p, u)
    keys = sorted((pk.family.key, pk.bin) for pk in out)
    assert [k for k, _ in keys] == ["-25734@1", "25734@1"]
    assert abs(dict(keys)["25734@1"] - 1600) <= 1


def _wrap_pair(offset_bins, frame_s=0.15, k_bin=900):
    """A stronger -25734@1 peak at k_bin and a weaker one offset_bins above
    it; whether _is_wrap calls the weaker one the stronger's split half."""
    from hamsci_dsp.chirp.fold import _is_wrap

    def peak(b, sigma):
        return FoldPeak(family=fam(R, 1.0), bin=b, freq_hz=F0 + b * BIN_HZ, sigma=sigma,
                        null_ratio=5.0, period_scores={}, bin_hz=BIN_HZ)
    return _is_wrap(peak(k_bin + offset_bins, 10.0), peak(k_bin, 20.0), BIN_HZ, N, frame_s)


W = int(round(abs(R) * 1.0 / BIN_HZ))  # 172 bins: one -25734@1 sweep width


def test_wrap_partner_drops_short_of_the_width_by_up_to_a_frames_sweep():
    """SIGMA 11-19: the split falls between frames, so the halves land up to
    one frame's sweep (26 bins at 0.15 s) short of the width: 168 against
    172.  Either direction round the circle counts."""
    for off in (W, W - 4, W - 26, W + 3, -(W - 4), -(W + 3)):
        assert _wrap_pair(off), off


def test_a_real_source_just_past_the_sweep_width_survives():
    """A split's halves land at or short of the width, never long by more
    than the ±3-bin score window, so a second same-family transmitter 10 or
    25 bins past the width is real and stays."""
    for off in (W + 10, W + 25, -(W + 10), -(W + 25)):
        assert not _wrap_pair(off), off


def test_the_wrap_rule_blind_zone_short_of_the_width_is_pinned():
    """The trade-off, pinned: a real weaker same-family transmitter that sits
    between one frame's sweep short of the width and the width itself, here
    15 bins short (2.25 kHz), cannot be told from a split half and drops.  At
    0.15 s frames the blind zone runs 143-175 bins (21.5-26.3 kHz) from the
    stronger peak."""
    assert _wrap_pair(W - 15)
    assert _wrap_pair(-(W - 15))
