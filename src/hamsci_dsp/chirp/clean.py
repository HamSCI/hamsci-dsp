"""CLEAN for chirp delay profiles: remove each arrival's gating ladder.

Ports codar-mf's clean.py with the waveform passed in.  The plain-replica
matched filter turns one gated arrival into a main peak plus rungs every
1 / (|k| * Tg).  Their power pattern depends on the gate period and duty,
not on the gate phase, so one synthesised response serves every site in a
sweep group.  CLEAN takes the strongest peak of the residual, synthesises a
noiseless gated chirp at that delay (sub-sample), and fits all amplitudes
together after each new component.

Pure functions.  No clock reads, no I/O.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import numpy as np

from hamsci_dsp.chirp.waveform import (Waveform, gated, replica,
                                       rung_spacing_s, samples_per_period)

_RESIDUE_S = 1e-4        # within this of a stronger component: main-lobe residue
_RUNG_TOL_S = 3e-4       # within this of m * L: sits on a rung
_MAX_RUNG = 4


@dataclass(frozen=True)
class Component:
    """One CLEAN component.  Tags: "A" arrival, "R" rung, "m" main-lobe residue."""
    tau_s: float
    level_db: float
    tag: str
    parent_tau_s: Optional[float] = None
    rung: Optional[int] = None


@lru_cache(maxsize=8)
def _replica_fft_conj(wf: Waveform, fs: float) -> np.ndarray:
    out = np.conj(np.fft.fft(replica(wf, fs)))
    out.setflags(write=False)
    return out


def matched_profile(sweeps: np.ndarray, wf: Waveform, fs: float) -> np.ndarray:
    """Mean matched-filter power per lag against the plain replica.

    ``sweeps`` has shape (M, N), N = samples_per_period(wf, fs).
    """
    x = np.asarray(sweeps)
    if x.ndim != 2 or x.shape[1] != samples_per_period(wf, fs):
        raise ValueError(f"sweeps must have shape (M, {samples_per_period(wf, fs)})")
    R = np.fft.ifft(np.fft.fft(x, axis=1) * _replica_fft_conj(wf, fs)[None, :], axis=1)
    return np.mean(np.abs(R) ** 2, axis=0)


@lru_cache(maxsize=64)      # whole sweeps (1 MB at 128 kS/s) keyed by an exact delay
def _response(wf: Waveform, fs: float, tau_s: float) -> np.ndarray:
    """Normalised profile of one noiseless arrival at ``tau_s``."""
    r = matched_profile(gated(wf, fs, tau_s)[None, :], wf, fs)
    out = r / r.max()
    out.setflags(write=False)
    return out


def _refine(p: np.ndarray, i: int) -> float:
    """Parabolic peak interpolation in log power; returns a fractional index."""
    n = p.size
    a, b, c = np.log(p[(i - 1) % n]), np.log(p[i]), np.log(p[(i + 1) % n])
    den = a - 2 * b + c
    return i + (0.5 * (a - c) / den if den < 0 else 0.0)


def joint_fit(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least-squares amplitudes by the normal equations: k x k, k <= 12,
    where an SVD would factor the whole N x k matrix."""
    G = A.T @ A
    try:
        if np.linalg.cond(G) < 1e10:
            return np.linalg.solve(G, A.T @ y)
    except np.linalg.LinAlgError:
        pass
    return np.linalg.lstsq(A, y, rcond=None)[0]


def clean(profile: np.ndarray, wf: Waveform, fs: float, *,
          floor_db: float = 10.0, max_comp: int = 12, response=None,
          period_s: Optional[float] = None):
    """Matching pursuit with a joint amplitude refit after every new component.

    Greedy one-at-a-time subtraction misassigns power where ladders overlap.
    Refitting every amplitude together removes that.  Returns the components,
    strongest first and all tagged "A", and the residual profile.

    A profile that covers only part of the period (a dechirped channel's delay
    window) passes ``period_s``, the span it covers, and ``response``: a
    function of the delay from the profile's first lag that returns one
    noiseless arrival's profile on the same lags, with peak 1.
    """
    if response is None:
        def response(tau_s):
            return _response(wf, fs, tau_s)
    p = np.asarray(profile, dtype=float)
    n = p.size
    period = wf.period_s if period_s is None else period_s
    floor = np.median(p)
    sig = p - floor
    taus: list = []
    cols: list = []
    res, amps = sig.copy(), np.zeros(0)
    blocked = np.zeros(n, bool)          # lags already explained by a component
    for _ in range(4 * max_comp):
        if len(taus) == max_comp:
            break
        i = int(np.argmax(np.where(blocked, -np.inf, res)))
        if res[i] <= floor * 10 ** (floor_db / 10):
            break
        fi = _refine(np.maximum(res, floor * 1e-3), i)
        tau = (fi / fs) % period
        if any(abs(((tau - t + period / 2) % period) - period / 2) * fs < 1.0
               for t in taus):
            blocked[i] = True            # main-lobe leftover of an existing component
            continue
        taus.append(tau)
        cols.append(response(tau))
        A = np.stack(cols, axis=1)
        amps = joint_fit(A, sig)
        while (amps < 0).any():          # drop components the fit rejects
            keep = amps > 0
            taus = [t for t, k in zip(taus, keep) if k]
            cols = [c for c, k in zip(cols, keep) if k]
            A = np.stack(cols, axis=1)
            amps = joint_fit(A, sig)
        res = sig - A @ amps
    pairs = sorted(zip(taus, (10 * np.log10(a / floor) for a in amps)),
                   key=lambda c: -c[1])
    return [Component(t, float(db), "A") for t, db in pairs], res + floor


def tag_ladder(comps: list, wf: Waveform) -> list:
    """Tag components that sit on a stronger component's ladder.

    Within 0.1 ms of a stronger component: "m", main-lobe residue.  Within
    0.3 ms of m * L for 1 <= |m| <= 4 (L the rung spacing): "R", a rung.
    Everything else keeps its tag.  The first stronger parent that matches wins.
    """
    L = rung_spacing_s(wf)
    P = wf.period_s
    out = []
    for j, c in enumerate(comps):
        tagged = c
        for c0 in comps[:j]:
            d = ((c.tau_s - c0.tau_s + P / 2) % P) - P / 2
            if abs(d) < _RESIDUE_S:
                tagged = Component(c.tau_s, c.level_db, "m", c0.tau_s, None)
                break
            if L is not None:
                m = round(d / L)
                if m != 0 and abs(d - m * L) < _RUNG_TOL_S and abs(m) <= _MAX_RUNG:
                    tagged = Component(c.tau_s, c.level_db, "R", c0.tau_s, int(m))
                    break
        out.append(tagged)
    return out
