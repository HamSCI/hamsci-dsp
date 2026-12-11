"""Per-IPP complementary-code decoding and coherent Doppler power.

Ported from chirpsounder2 (MIT licence; Vierinen, Chartier, Frissell and
others), rust/crates/iono-core/src/dsp.rs (Digisonde) at 988c847.  Input is
one IPP of channelized baseband at 100 kS/s; output gates are 10 us apart.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from hamsci_dsp.digisonde.codes import CHIP_S, CODE_A, CODE_B

SAMPLE_RATE = 100_000
PASSBAND_HZ = 30_000


class Decoder:
    def __init__(self, ipp_us: int):
        self.ipp_us = ipp_us
        self.n = ipp_us // 10
        n = self.n
        j = np.arange(n * 8)
        t = j / SAMPLE_RATE - 16 * CHIP_S
        ipp = ipp_us * 1e-6
        codes = np.zeros(n * 8, np.complex64)
        i = np.floor(np.where(t > 0, t, 0) / ipp).astype(np.int64)
        phase = np.mod(t, ipp)
        chip = np.floor(phase / CHIP_S).astype(np.int64)
        ok = (t > 0) & (i < 8) & (phase > 0) & (phase <= 16 * CHIP_S) & (chip < 16)
        c = np.where(i % 2 == 0, CODE_A[np.minimum(chip, 15)], CODE_B[np.minimum(chip, 15)])
        codes.real[ok] = np.where(i >= 4, -c, c)[ok]
        f = np.fft.fftfreq(n, 1 / SAMPLE_RATE)
        self.kernels = []
        for k in range(8):
            v = np.fft.fft(codes[k * n:(k + 1) * n]).astype(np.complex64)
            self.kernels.append(np.where(np.abs(f) <= PASSBAND_HZ, np.conj(v),
                                         np.complex64(1e-30)).astype(np.complex64))

    def decode_ipp(self, z: np.ndarray, pi: int, clip_ratio: Optional[float] = None) -> np.ndarray:
        """Decode one IPP (n samples at 100 kS/s) as pulse pi of the code sequence."""
        if len(z) != self.n:
            raise ValueError(f"IPP holds {len(z)} samples, expected {self.n}")
        s = np.fft.fft(np.asarray(z, np.complex64))
        if clip_ratio is not None:
            if not (np.isfinite(clip_ratio) and clip_ratio >= 2):
                raise ValueError("clip_ratio must be finite and >= 2")
            band = self.n * 15 // 100
            idx = np.arange(self.n)
            amp = np.abs(s)
            floor = np.median(amp[(idx <= band) | (idx >= self.n - band)])
            if np.isfinite(floor) and floor > 0:
                big = amp > clip_ratio * floor
                s[big] *= floor / amp[big]
        # rustfft's inverse does not scale and the Rust divides by n; numpy's
        # ifft already divides by n, so no further scaling here.
        return np.fft.ifft(s * self.kernels[pi % 8]).astype(np.complex64)

    def power(self, decoded: Sequence[np.ndarray]) -> np.ndarray:
        """(2, n) peak Doppler power per gate: per polarization, the A+B sum of
        each quartet, transformed across quartets."""
        nq = len(decoded) // 4
        d = np.asarray(decoded[:nq * 4], np.complex64).reshape(nq, 4, self.n)
        out = np.empty((2, self.n), np.float32)
        for mode in range(2):
            spectra = np.fft.fft(d[:, 2 * mode] + d[:, 2 * mode + 1], axis=0)
            out[mode] = np.max(np.abs(spectra) ** 2, axis=0)
        return out
