import numpy as np
import pytest
from hamsci_dsp.chirp.waveform import Waveform, gated, samples_per_period
from hamsci_dsp.chirp.screen import half_band_db, null_levels, NULL_RATES_HZ_PER_S

FS = 192_000
WF = Waveform(13_487_500, -99_260.0, 0.5)


def _sweeps(offset_hz, m=20, seed=4, amp=1.0):
    rng = np.random.default_rng(seed)
    n = samples_per_period(WF, FS)
    t = np.arange(n) / FS
    s = amp * gated(WF, FS, 0.1) * np.exp(2j * np.pi * offset_hz * t)
    return np.stack([s * np.exp(2j * np.pi * rng.random())
                     + 0.2 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
                     for _ in range(m)])


def test_null_rates_are_the_twelve_specified():
    assert NULL_RATES_HZ_PER_S == (60e3, -60e3, 70e3, -70e3, 130e3, -130e3,
                                   150e3, -150e3, 165e3, -165e3, 240e3, -240e3)


def test_centred_chirp_fills_both_halves():
    assert half_band_db(_sweeps(0.0), WF, FS, 0.1) < 6.0


def test_neighbour_25khz_away_shows_as_image():
    # same rate, centre 25 kHz off: it overlaps one half of the sweep only
    from hamsci_dsp.chirp.clean import matched_profile
    x = _sweeps(25_000.0)
    lag = int(np.argmax(matched_profile(x, WF, FS))) / FS     # wherever the image lands
    assert half_band_db(x, WF, FS, lag) > 6.0


# A strong chirp leaks through the mismatched filter at the negative null rates
# (amp 1.0: 19-23 dB), in proportion to its own level.  The null test uses a
# signal near real strength: peak about 35 dB over the median.
NULL_AMP = 0.05


def test_twelve_null_rates_stay_near_floor():
    levels = null_levels(_sweeps(0.0, amp=NULL_AMP), WF, FS)
    assert len(levels) == len(NULL_RATES_HZ_PER_S) == 12
    assert max(levels) < 10.0


def _seed_counts(seeds=20):
    centred = image = null = 0
    from hamsci_dsp.chirp.clean import matched_profile
    for seed in range(1, seeds + 1):
        c = _sweeps(0.0, seed=seed)
        centred += half_band_db(c, WF, FS, 0.1) < 6.0
        x = _sweeps(25_000.0, seed=seed)
        lag = int(np.argmax(matched_profile(x, WF, FS))) / FS
        image += half_band_db(x, WF, FS, lag) > 6.0
        w = _sweeps(0.0, seed=seed, amp=NULL_AMP)
        pw = matched_profile(w, WF, FS)
        peak = 10 * np.log10(pw.max() / np.median(pw))
        nmax = max(null_levels(w, WF, FS))
        null += (nmax < 10.0) and (peak - nmax >= 3.0)
    return centred, image, null


@pytest.mark.slow
def test_screens_hold_in_90_percent_of_20_seeds():
    """Seeds 1..20, noise 0.2, m=20.  Measured: centred 20/20, image 20/20, nulls 20/20."""
    for count in _seed_counts():
        assert count >= 18
