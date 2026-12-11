"""Identify a Digisonde's code, pulse spacing, multiplexing and polarization order.

Ported from chirpsounder2 (MIT licence; Vierinen, Chartier, Frissell and
others), rust/crates/iono-core/src/digisonde_match.rs (CodeSearch) at 988c847.
Correlates one block of baseband against a bank of transmit templates over a
grid of carrier offsets, once raw and once spectrally whitened, and keeps the
most coherent match whose peak stands at least 10 dB above the median.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from hamsci_dsp.digisonde.codes import template

COHERENCE_FLOOR = 0.005
SCORE_FLOOR_DB = 10.0


@dataclass(frozen=True)
class CodeMatch:
    ipp_us: int
    mode: int
    carrier_offset_hz: float
    lag_s: float
    score_db: float
    coherence: float
    all_polarizations: bool
    fine_frequency_count: int
    multiplex_block_pulses: int
    polarization_interleaved: bool


class CodeSearch:
    def __init__(self, samples: int, sr: float, ipps: Sequence[int] = (5000, 10000),
                 programs: Sequence[tuple[int, int]] = ((1, 1),),
                 orders: Sequence[bool] = (False,)):
        if not (1 <= len(orders) <= 2):
            raise ValueError("one or two polarization orders")
        if not (1 <= len(programs) <= 16
                and all(1 <= f <= 4 and 1 <= b <= 16 for f, b in programs)):
            raise ValueError("invalid multiplex programs")
        self.sr = sr
        self.n = 1 << max(0, (samples - 1).bit_length())
        meta, kernels = [], []
        for order in orders:
            for fine, block in programs:
                for ipp in ipps:
                    for mode in range(4):
                        for all_pol in (False, True):
                            if all_pol and mode < 3:
                                continue
                            c = template(samples, sr, ipp, mode, all_pol=all_pol, fine=fine,
                                         block=block, pol_interleaved=order)
                            energy = float(np.sum(np.abs(c) ** 2))
                            k = np.zeros(self.n, np.complex64)
                            k[:samples] = c
                            kernels.append(np.conj(np.fft.fft(k)).astype(np.complex64))
                            meta.append((ipp, mode, all_pol, fine, block, order, energy))
        self._meta = meta
        self._kernels = np.array(kernels)

    def seek(self, z: np.ndarray, span_hz: float, step_hz: float,
             doppler_bins: int = 2) -> Optional[CodeMatch]:
        if not (0 <= doppler_bins <= 100) or len(z) > self.n or span_hz < 0 or step_hz <= 0:
            raise ValueError("invalid search request")
        z = np.asarray(z, np.complex64)
        mean = z.mean()
        n, sr = self.n, self.sr
        bins = math.ceil(span_hz / step_hz)
        best: Optional[CodeMatch] = None
        for whiten in (False, True):
            x = np.zeros(n, np.complex64)
            if whiten:
                # taper first: a clipped rectangular sinusoid makes broadband edge impulses
                i = np.arange(len(z))
                w = (0.5 - 0.5 * np.cos(2 * np.pi * i / (len(z) - 1))).astype(np.float32)
                x[:len(z)] = (z - mean) * w
                spec = np.fft.fft(x).astype(np.complex64)
                a = np.abs(spec)
                floor = np.median(a)
                big = a > 10 * floor
                spec[big] *= floor / a[big]
            else:
                x[:len(z)] = z - mean
                spec = np.fft.fft(x).astype(np.complex64)
            input_energy = float(np.sum(np.abs(spec).astype(np.float64) ** 2))
            if input_energy <= 0:
                continue
            for center in range(-bins, bins + 1):
                for doppler in range(-doppler_bins, doppler_bins + 1):
                    shift = round(center * step_hz / sr * n) + doppler
                    shifted = np.roll(spec, -shift)
                    # numpy's ifft divides by n; rustfft's does not
                    work = np.fft.ifft(shifted[None, :] * self._kernels, axis=1) * n
                    pw = (work.real ** 2 + work.imag ** 2).astype(np.float32)
                    for k, (ipp, mode, all_pol, fine, block, order, energy) in enumerate(self._meta):
                        lag = int(np.argmax(pw[k]))
                        peak = float(pw[k, lag])
                        coherence = peak / (n * energy * input_energy)
                        if not math.isfinite(coherence) or coherence < COHERENCE_FLOOR:
                            continue
                        if best is None or coherence > best.coherence:
                            noise = float(np.median(pw[k])) / math.log(2)
                            score = 10 * math.log10(peak / max(noise, np.finfo(np.float32).tiny))
                            # a tone's correlation is nearly flat: require a localized peak
                            if score < SCORE_FLOOR_DB:
                                continue
                            best = CodeMatch(ipp, mode, shift * sr / n, lag / sr, score,
                                             coherence, all_pol, fine, block, order)
        return best
