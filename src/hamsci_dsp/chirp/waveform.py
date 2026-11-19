"""A chirp sounder's waveform: descriptor, replica, gated model and gate fit.

Ports the module globals of codar-mf's clean.py into one frozen descriptor.
A gated chirp compressed by the plain-chirp matched filter gives a main peak
with rungs every 1 / (|k| * Tg).  The rung pattern depends on the gate period
and duty, not on the gate phase.

Pure functions.  No clock reads, no I/O.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from hamsci_dsp.sigmondb_rows import group_key as _group_key


@dataclass(frozen=True)
class Waveform:
    """One sweep group's transmitted waveform.

    ``sweep_s`` names a sweep shorter than its period.  It enters the group
    key and the bandwidth; the replica still fills the whole period.
    The gate turns on at the sweep start (gate phase 0).
    """
    centre_hz: float
    rate_hz_per_s: float
    period_s: float = 1.0
    sweep_s: Optional[float] = None
    gate_period_s: Optional[float] = None
    gate_duty: float = 0.5

    def group_key(self) -> str:
        return _group_key(self.centre_hz, self.rate_hz_per_s, self.period_s,
                          self.sweep_s)

    def bandwidth_hz(self) -> float:
        return abs(self.rate_hz_per_s) * (self.sweep_s or self.period_s)


def samples_per_period(wf: Waveform, fs: float) -> int:
    """Samples in one sweep period; the period must hold whole samples."""
    x = wf.period_s * fs
    n = int(round(x))
    if abs(x - n) > 1e-6:
        raise ValueError(
            f"period {wf.period_s} s at {fs} Hz holds {x} samples, not a whole number")
    return n


def _chirp(wf: Waveform, t: np.ndarray) -> np.ndarray:
    P = wf.period_s
    return np.exp(1j * np.pi * wf.rate_hz_per_s * ((t % P) - P / 2) ** 2)


def replica(wf: Waveform, fs: float) -> np.ndarray:
    """One period of the baseband chirp, complex128."""
    t = np.arange(samples_per_period(wf, fs)) / fs
    return _chirp(wf, t)


def gated(wf: Waveform, fs: float, tau_s: float) -> np.ndarray:
    """Noiseless gated chirp whose sweep starts ``tau_s`` after sample 0.

    Plain (ungated) when ``gate_period_s`` is None.
    """
    t = np.arange(samples_per_period(wf, fs)) / fs
    u = (t - tau_s) % wf.period_s
    out = _chirp(wf, u)
    if wf.gate_period_s is not None:
        out = out * (((u / wf.gate_period_s) % 1.0) < wf.gate_duty)
    return out


def rung_spacing_s(wf: Waveform) -> Optional[float]:
    """Lag between the main peak and its first gating rung."""
    if wf.gate_period_s is None:
        return None
    return 1.0 / (abs(wf.rate_hz_per_s) * wf.gate_period_s)


@dataclass(frozen=True)
class GateFit:
    period_s: float
    n_rungs: int


_MIN_RUNG_DB = 6.0           # a rung must stand this far over the median
_DROP_DB = (2.0, 6.0)        # and sit this far under the main peak (50 % gate: 3.9)
_L_MIN_S, _L_MAX_S = 2e-3, 40e-3


def fit_gate(profile: np.ndarray, wf: Waveform, fs: float) -> Optional[GateFit]:
    """Fit the gate period from a plain-replica matched profile.

    Take the strongest lag, scan rung spacings of 2 to 40 ms in one-sample
    steps, and keep the spacing whose first rungs score highest over the
    median.  Accept it only when that rung stands 6 dB over the median and
    2 to 6 dB under the main peak.  Return None otherwise.
    """
    p = np.asarray(profile, dtype=float)
    n = p.size
    med = float(np.median(p))
    if med <= 0:
        return None
    i0 = int(np.argmax(p))
    lo, hi = int(np.ceil(_L_MIN_S * fs)), int(np.floor(_L_MAX_S * fs))
    lags = np.arange(lo, min(hi, n // 2) + 1)
    if lags.size == 0:
        return None
    score = 0.5 * (p[(i0 + lags) % n] + p[(i0 - lags) % n]) / med
    j = int(np.argmax(score))
    L = int(lags[j])
    rung_db = 10 * np.log10(score[j])
    drop_db = 10 * np.log10(p[i0] / (score[j] * med))
    if rung_db < _MIN_RUNG_DB or not (_DROP_DB[0] <= drop_db <= _DROP_DB[1]):
        return None

    def clears(m: int) -> bool:
        c = i0 + m * L
        near = p[np.arange(c - 2, c + 3) % n]
        return 10 * np.log10(near.max() / med) >= _MIN_RUNG_DB

    n_rungs = sum(clears(m) for m in (-4, -3, -2, -1, 1, 2, 3, 4))
    return GateFit(period_s=1.0 / (abs(wf.rate_hz_per_s) * (L / fs)), n_rungs=n_rungs)
