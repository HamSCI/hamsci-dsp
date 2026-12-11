from dataclasses import replace

import numpy as np

from hamsci_dsp.digisonde.codes import (CODE_A, CODE_B, logical_pulse_index, multiplex_pulse_index,
                                        multiplex_quartets, pulse_plan, template)
from digisonde_fixtures import PROGRAM_14153


def test_codes_are_chirpsounders():
    assert CODE_A.tolist() == [1, 1, -1, 1, 1, 1, 1, -1, -1, 1, 1, 1, -1, 1, -1, -1]
    assert CODE_B.tolist() == [-1, -1, 1, -1, -1, -1, -1, 1, -1, 1, 1, 1, -1, 1, -1, -1]


def test_quartets_with_phase_one():
    g = multiplex_quartets(32, 4, 2, 1, False)
    assert len(g) == 3 and g[0] == ((7, 4), (8, 5), (9, 6), (10, 7))


def test_interleaved_order_maps_AO_AX_BO_BX_to_AO_BO_AX_BX():
    assert [logical_pulse_index(i, True) for i in range(8)] == [0, 2, 1, 3, 4, 6, 5, 7]
    assert [logical_pulse_index(i, False) for i in range(5)] == [0, 1, 2, 3, 4]


def test_multiplex_pulse_index_skips_the_other_fine_frequency():
    assert [multiplex_pulse_index(p, 2, 2) for p in range(6)] == [0, 1, 4, 5, 8, 9]


def test_template_pulse_shape_at_100k():
    t = template(1000, 100e3, 10000, 3)
    assert t.dtype == np.complex64
    assert np.count_nonzero(t) == 53                 # one 16-chip pulse at 100 kS/s
    assert np.all(t[:54] == 0) and t[54].real == CODE_A[0]


def test_template_mode_one_flips_the_second_pair():
    t = template(4000, 100e3, 10000, 1)
    first = [t[i * 1000 + 54].real for i in range(4)]
    assert first == [CODE_A[0], CODE_B[0], -CODE_A[0], -CODE_B[0]]


def test_pulse_plan_without_multiplex_is_identity_order():
    p = replace(PROGRAM_14153, physical_ipp_us=None, multiplex_block_pulses=None, ipp_us=10000,
                n_ipp=32)
    assert pulse_plan(p, 32) == [(i, i) for i in range(32)]


def test_pulse_plan_multiplexed_reads_every_other_block():
    plan = pulse_plan(PROGRAM_14153, 32)          # block 4, two fine frequencies
    assert [ph for ph, _ in plan[:8]] == [0, 1, 2, 3, 8, 9, 10, 11]
    assert [lg for _, lg in plan] == list(range(16))


def test_pulse_plan_with_phase_uses_complete_quartets():
    p = replace(PROGRAM_14153, multiplex_phase_pulses=1)
    plan = pulse_plan(p, 32)
    assert plan[:4] == [(7, 4), (8, 5), (9, 6), (10, 7)] and len(plan) == 12
