"""PINS complementary codes, transmit templates and multiplex pulse plans.

Ported from chirpsounder2 (MIT licence; Vierinen, Chartier, Frissell and
others), rust/crates/iono-core/src/digisonde_match.rs and the pulse plan in
rust/crates/iono-receiver/src/main.rs (digisonde) at 988c847.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import numpy as np

if TYPE_CHECKING:
    from hamsci_dsp.digisonde.program import Program

CODE_A = np.array([1, 1, -1, 1, 1, 1, 1, -1, -1, 1, 1, 1, -1, 1, -1, -1], dtype=np.float32)
CODE_B = np.array([-1, -1, 1, -1, -1, -1, -1, 1, -1, 1, 1, 1, -1, 1, -1, -1], dtype=np.float32)
CHIP_S = 1 / 30_000
PULSE_S = 16 * CHIP_S


def logical_pulse_index(pulse: int, polarization_interleaved: bool) -> int:
    """Map physical A-O, A-X, B-O, B-X pulses to the legacy A-O, B-O, A-X, B-X order."""
    if polarization_interleaved:
        return (pulse // 4) * 4 + (pulse % 2) * 2 + (pulse % 4) // 2
    return pulse


def multiplex_pulse_index(pulse: int, block: int, fine: int) -> int:
    """The physical pulse carrying the pulse-th pulse of the first fine frequency."""
    return (pulse // block) * (block * fine) + pulse % block


def multiplex_quartets(physical_count: int, block: int, fine_count: int, phase: int,
                       pol_first: bool) -> list[tuple[tuple[int, int], ...]]:
    """Complete code/O-X quartets of (physical, logical) within a read window
    whose origin sits ``phase`` pulses into the transmitter's sequence."""
    if block <= 0 or fine_count <= 0:
        raise ValueError("block and fine_count must be positive")
    groups: dict[int, list[Optional[tuple[int, int]]]] = {}
    for physical in range(physical_count):
        seq = physical + phase
        if seq // block % fine_count != 0:
            continue
        selected = seq // (block * fine_count) * block + seq % block
        logical = logical_pulse_index(selected, pol_first)
        groups.setdefault(logical // 4, [None] * 4)[logical % 4] = (physical, logical)
    return [tuple(g) for _, g in sorted(groups.items()) if all(x is not None for x in g)]


def template(n: int, sr: float, ipp_us: int, mode: int, *, all_pol: bool = False,
             fine: int = 1, block: int = 1, pol_interleaved: bool = False) -> np.ndarray:
    """The transmitted baseband pulse train, n samples at sr (template_ordered)."""
    if not (0 <= mode < 4 and fine > 0 and block > 0):
        raise ValueError("invalid template parameters")
    ipp = ipp_us * 1e-6
    t = np.arange(n, dtype=np.float64) / sr - PULSE_S
    out = np.zeros(n, dtype=np.complex64)
    pos = t > 0
    pulse = np.zeros(n, dtype=np.int64)
    pulse[pos] = np.floor(t[pos] / ipp).astype(np.int64)
    p = np.mod(t, ipp)
    keep = pos & (p > 0) & (p < PULSE_S) & ((pulse // block) % fine == 0)
    sel = (pulse // (block * fine)) * block + pulse % block
    if pol_interleaved:
        sel = (sel // 4) * 4 + (sel % 2) * 2 + (sel % 4) // 2
    if not all_pol and mode >= 2:
        keep &= sel % 4 < 2
    sign = np.where(((mode == 1) & (sel % 4 >= 2)) | ((mode == 3) & (sel % 8 >= 4)), -1.0, 1.0)
    chip = np.minimum(np.floor(p * 30e3).astype(np.int64), 15)
    chips = np.where(sel % 2 == 0, CODE_A[chip], CODE_B[chip])
    out.real[keep] = (sign * chips)[keep]
    return out


def pulse_plan(p: "Program", physical_count: int) -> list[tuple[int, int]]:
    """(physical pulse, logical pulse) pairs to decode for one frequency step.

    physical_count: physical pulses in the step's read window (used only when
    the program sets a code phase)."""
    physical = p.physical_ipp_us or p.ipp_us
    fine = p.ipp_us // physical
    if p.multiplex_phase_pulses is not None:
        if p.multiplex_block_pulses is None:
            raise ValueError("code phase requires a multiplex block")
        return [pair for q in multiplex_quartets(physical_count, p.multiplex_block_pulses, fine,
                                                 p.multiplex_phase_pulses,
                                                 p.polarization_interleaved) for pair in q]
    return [(pi if p.multiplex_block_pulses is None
             else multiplex_pulse_index(pi, p.multiplex_block_pulses, fine),
             logical_pulse_index(pi, p.polarization_interleaved)) for pi in range(p.n_ipp)]
