"""Two screens on a detected chirp arrival: the half-band image test and the null rates.

Ports the screens of the 11-08 analyze.py.  A chirp centred on the group's
centre fills both halves of the sweep.  A chirp from a neighbouring centre
(same rate, 25 kHz away) overlaps one half only, so it shows as an image:
one half stands near the noise.  The null rates are chirp rates no radar
uses; their peak-over-median levels measure the chain's own floor.

Pure functions.  No clock reads, no I/O.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from hamsci_dsp.chirp.clean import matched_profile
from hamsci_dsp.chirp.waveform import Waveform, replica, samples_per_period

NULL_RATES_HZ_PER_S: tuple = (60e3, -60e3, 70e3, -70e3, 130e3, -130e3,
                              150e3, -150e3, 165e3, -165e3, 240e3, -240e3)


def _half_profile(sweeps: np.ndarray, wf: Waveform, fs: float, half: int) -> np.ndarray:
    n = samples_per_period(wf, fs)
    x = np.asarray(sweeps)
    if x.ndim != 2 or x.shape[1] != n:
        raise ValueError(f"sweeps must have shape (M, {n})")
    t = np.arange(n) / fs
    c = replica(wf, fs) * ((t < wf.period_s / 2) if half == 0 else (t >= wf.period_s / 2))
    R = np.fft.ifft(np.fft.fft(x, axis=1) * np.conj(np.fft.fft(c))[None, :], axis=1)
    return np.mean(np.abs(R) ** 2, axis=0)


def half_band_db(sweeps, wf: Waveform, fs: float, tau_s: float) -> float:
    """Absolute dB difference between the two half-sweep levels at ``tau_s``.

    Each half-sweep profile (replica masked to the first or second half of
    the period) is read at the lag nearest ``tau_s``, as the peak within two
    samples, over that profile's own median.
    """
    i = int(round(tau_s * fs))
    levels = []
    for half in (0, 1):
        p = _half_profile(sweeps, wf, fs, half)
        near = p[np.arange(i - 2, i + 3) % p.size]
        levels.append(10 * np.log10(near.max() / np.median(p)))
    return float(abs(levels[0] - levels[1]))


def null_levels(sweeps, wf: Waveform, fs: float, rates=NULL_RATES_HZ_PER_S) -> list:
    """Peak-over-median dB of the matched profile at each null rate.

    Uses the same centre and period as ``wf``; only the rate changes.
    """
    out = []
    for k in rates:
        p = matched_profile(sweeps, replace(wf, rate_hz_per_s=float(k)), fs)
        out.append(float(10 * np.log10(p.max() / np.median(p))))
    return out
