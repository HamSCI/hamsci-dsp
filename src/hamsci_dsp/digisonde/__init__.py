"""Digisonde (PINS complementary-code) oblique-ionogram decoding.

Ported from chirpsounder2 (MIT licence; Vierinen, Chartier, Frissell and
others), rust/crates/iono-core and iono-receiver at 988c847; see
THIRD_PARTY_NOTICES.
"""
from hamsci_dsp.digisonde.codes import (CODE_A, CODE_B, logical_pulse_index,
                                        multiplex_pulse_index, multiplex_quartets, pulse_plan,
                                        template)
from hamsci_dsp.digisonde.decoder import SAMPLE_RATE, Decoder
from hamsci_dsp.digisonde.ionogram import Ionogram, assemble, decode_step
from hamsci_dsp.digisonde.program import Program
from hamsci_dsp.digisonde.search import CodeMatch, CodeSearch

__all__ = ["CODE_A", "CODE_B", "SAMPLE_RATE", "CodeMatch", "CodeSearch", "Decoder", "Ionogram",
           "Program", "assemble", "decode_step", "logical_pulse_index", "multiplex_pulse_index",
           "multiplex_quartets", "pulse_plan", "template"]
