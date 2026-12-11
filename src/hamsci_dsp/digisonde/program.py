"""A Digisonde sounding program: when it sounds, which frequencies, which code.

Ported from chirpsounder2 (MIT licence; Vierinen, Chartier, Frissell and
others), rust/crates/iono-receiver/src/main.rs (Config, validate_digisonde,
digisonde_frequency_count, digisonde_frequency_sample) at 988c847.  Field names
follow chirpsounder2's station JSON so its configs load unchanged.

``ipp_us`` names the effective pulse spacing on one fine frequency;
``physical_ipp_us`` the transmitter's own when it multiplexes fine frequencies.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Optional

PRIS_US = (5000, 10000, 20000, 40000)
DAY_NS = 86_400 * 10**9


@dataclass(frozen=True)
class Program:
    name: str
    interval_s: float
    start_offset_s: float
    onset_s: float
    freq_start_hz: float
    freq_stop_hz: float
    freq_step_hz: float
    n_ipp: int
    ipp_us: int
    physical_ipp_us: Optional[int] = None
    multiplex_block_pulses: Optional[int] = None
    multiplex_phase_pulses: Optional[int] = None
    polarization_interleaved: bool = False
    mode: int = 3
    fine_step_hz: float = 0.0
    inter_frequency_gap_s: float = 0.0

    @classmethod
    def from_chirpsounder_json(cls, d: dict, name: str) -> "Program":
        """A Program from a chirpsounder2 station config; keys it does not use are ignored."""
        known = {f.name for f in fields(cls)}
        kw = {k: v for k, v in d.items() if k in known and k != "name"}
        kw.setdefault("onset_s", 0.0)
        kw.setdefault("start_offset_s", 0.0)
        return cls(name=name, **kw)

    @property
    def frequency_count(self) -> int:
        # stop-exclusive; the tolerance keeps decimal MHz arithmetic from dropping a full bin
        return math.floor((self.freq_stop_hz - self.freq_start_hz) / self.freq_step_hz + 1e-9)

    def frequency_hz(self, k: int) -> float:
        return self.freq_start_hz + k * self.freq_step_hz

    @property
    def dwell_s(self) -> float:
        return self.n_ipp * self.ipp_us * 1e-6 + self.inter_frequency_gap_s

    @property
    def fine_count(self) -> int:
        return self.ipp_us // (self.physical_ipp_us or self.ipp_us)

    def step_start_ns(self, t0_ns: int, k: int) -> int:
        """UTC ns at which step k of the sounding nominally starting at t0_ns begins."""
        return t0_ns + round(self.onset_s * 1e9) + round(k * self.dwell_s * 1e9)

    def next_sounding_ns(self, after_ns: int) -> int:
        """The first nominal sounding start at or after after_ns, on the grid
        start_offset_s + m * interval_s counted from each UTC midnight."""
        interval = round(self.interval_s * 1e9)
        day = after_ns // DAY_NS * DAY_NS
        for base in (day - DAY_NS, day):
            base += round(self.start_offset_s * 1e9)
            m = max(0, -(-(after_ns - base) // interval))
            t = base + m * interval
            if t < base + DAY_NS and t >= after_ns:
                return t
        return day + DAY_NS + round(self.start_offset_s * 1e9)

    def validate(self) -> None:
        """Raise ValueError unless chirpsounder2 would accept this program."""
        def need(ok: bool, msg: str) -> None:
            if not ok:
                raise ValueError(f"program {self.name}: {msg}")

        need(0 <= self.inter_frequency_gap_s <= 1, "invalid inter-frequency gap")
        need(self.ipp_us in PRIS_US, "unsupported effective Digisonde PRI")
        physical = self.physical_ipp_us or self.ipp_us
        need(physical in PRIS_US and self.ipp_us % physical == 0 and self.ipp_us // physical <= 4,
             "invalid physical/effective PRI relationship")
        need(4 <= self.n_ipp <= 128 and self.n_ipp % 4 == 0,
             "pulse count must be a multiple of four, up to 128")
        need(self.mode in (0, 1, 2, 3), "mode must be 0-3")
        block = self.multiplex_block_pulses
        if block is not None:
            need(0 < block <= self.n_ipp and self.n_ipp % block == 0
                 and self.physical_ipp_us is not None, "invalid fine-frequency multiplex block")
        phase = self.multiplex_phase_pulses
        if phase is not None:
            need(0 <= phase <= 256, "invalid physical code phase")
            need(block is not None, "code phase requires fine-frequency multiplexing")
            from hamsci_dsp.digisonde.codes import multiplex_quartets
            need(len(multiplex_quartets(self.n_ipp * self.ipp_us // physical, block,
                                        self.fine_count, phase,
                                        self.polarization_interleaved)) >= 2,
                 "read window contains fewer than two complete code quartets")
        need(all(math.isfinite(v) for v in (self.freq_start_hz, self.freq_stop_hz,
                                            self.freq_step_hz))
             and self.freq_start_hz >= 0.5e6 and self.freq_stop_hz <= 24.5e6
             and self.freq_stop_hz > self.freq_start_hz and self.freq_step_hz >= 1000,
             "invalid RF grid")
        need(1 <= self.frequency_count < 2000, "frequency extent is empty or too large")
        need(self.interval_s > 0 and self.dwell_s * self.frequency_count <= self.interval_s,
             "the sweep outlasts the interval")
