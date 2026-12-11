"""Assemble one sounding's oblique ionogram from its frequency steps.

Ported from chirpsounder2 (MIT licence; Vierinen, Chartier, Frissell and
others), the per-frequency loop of rust/crates/iono-receiver/src/main.rs
(digisonde) at 988c847.  SNR per gate = (power - median) / median, per
polarization, kept where it clears the threshold and NaN elsewhere.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np

from hamsci_dsp.digisonde.codes import pulse_plan
from hamsci_dsp.digisonde.decoder import SAMPLE_RATE, Decoder
from hamsci_dsp.digisonde.program import Program


@dataclass
class Ionogram:
    program: Program
    t0_ns: int
    freqs_hz: np.ndarray
    gates_s: np.ndarray
    snr: np.ndarray                 # float32 (2, nf, nr): O, X; NaN below threshold
    noise: np.ndarray               # float32 (2, nf): the median power per step
    missing: dict = field(default_factory=dict)


def decoding_ipp_us(p: Program) -> int:
    return (p.physical_ipp_us or p.ipp_us) if p.multiplex_block_pulses else p.ipp_us


def decode_step(p: Program, iq: np.ndarray, decoder: Decoder) -> tuple[np.ndarray, np.ndarray]:
    """(linear SNR (2, nr), noise floor (2,)) for one step's baseband at 100 kS/s,
    starting at the step's start and holding at least one dwell."""
    ipp_samples = round(SAMPLE_RATE * decoding_ipp_us(p) * 1e-6)
    raw_samples = p.n_ipp * round(SAMPLE_RATE * p.ipp_us * 1e-6)
    if len(iq) < raw_samples:
        raise ValueError(f"step holds {len(iq)} samples, needs {raw_samples}")
    decoded = [decoder.decode_ipp(iq[ppi * ipp_samples:(ppi + 1) * ipp_samples], logical)
               for ppi, logical in pulse_plan(p, raw_samples // ipp_samples)]
    if p.polarization_interleaved and p.multiplex_phase_pulses is None:
        for g in range(0, len(decoded) - 3, 4):
            decoded[g + 1], decoded[g + 2] = decoded[g + 2], decoded[g + 1]
    power = decoder.power(decoded)
    floor = np.median(power, axis=1).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = ((power - floor[:, None]) / floor[:, None]).astype(np.float32)
    return snr, floor


def assemble(p: Program, t0_ns: int, steps: Iterable[tuple[int, Optional[np.ndarray], str]],
             threshold_db: float = 3.0) -> Ionogram:
    """An Ionogram from (k, iq or None, reason) per step; a step given None, or
    never given, stays NaN and lands in ``missing``."""
    nf = p.frequency_count
    decoder = Decoder(decoding_ipp_us(p))
    nr = decoder.n
    snr = np.full((2, nf, nr), np.nan, np.float32)
    noise = np.full((2, nf), np.nan, np.float32)
    missing: dict[int, str] = {}
    seen = set()
    threshold = 10 ** (threshold_db / 10)
    for k, iq, reason in steps:
        seen.add(k)
        if iq is None:
            missing[k] = reason or "missing"
            continue
        s, floor = decode_step(p, iq, decoder)
        noise[:, k] = floor
        snr[:, k, :] = np.where(s >= threshold, s, np.nan)
    for k in range(nf):
        if k not in seen:
            missing[k] = "not recorded"
    return Ionogram(program=p, t0_ns=t0_ns,
                    freqs_hz=np.array([p.frequency_hz(k) for k in range(nf)]),
                    gates_s=np.arange(nr) * 1e-5, snr=snr, noise=noise, missing=missing)
