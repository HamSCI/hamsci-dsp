from dataclasses import replace

import pytest

from hamsci_dsp.digisonde.program import Program
from digisonde_fixtures import PROGRAM_14153

MILLSTONE_W2NAF = dict(interval_s=450, start_offset_s=0, freq_start_hz=2e6, freq_stop_hz=18e6,
                       freq_step_hz=25e3, n_ipp=32, ipp_us=10000)


def test_w2naf_config_gives_640_steps_of_320_ms():
    p = Program.from_chirpsounder_json(MILLSTONE_W2NAF, "w2naf")
    assert p.frequency_count == 640 and p.dwell_s == pytest.approx(0.32)
    assert p.frequency_hz(639) == pytest.approx(17_975_000)
    p.validate()


def test_stop_is_exclusive_with_decimal_tolerance():
    p = Program(name="x", interval_s=450, start_offset_s=0, onset_s=0, freq_start_hz=2.0e6,
                freq_stop_hz=2.3e6, freq_step_hz=0.1e6, n_ipp=32, ipp_us=10000)
    assert p.frequency_count == 3


def test_step_start_adds_onset_and_whole_dwells():
    p = replace(PROGRAM_14153, onset_s=1.0)
    # dwell = 16 * 20 ms = 0.32 s, the catalog's coarse dwell
    assert p.step_start_ns(1_000_000_000_000, 2) == 1_000_000_000_000 + 1_000_000_000 + 640_000_000


def test_fine_count_is_effective_over_physical_pri():
    assert PROGRAM_14153.fine_count == 2
    assert replace(PROGRAM_14153, physical_ipp_us=None, multiplex_block_pulses=None).fine_count == 1


def test_next_sounding_start_is_on_the_interval_grid():
    p = PROGRAM_14153
    day = 1_796_860_800 * 10**9          # a UTC midnight
    assert p.next_sounding_ns(day + 1) == day + 450 * 10**9
    assert p.next_sounding_ns(day) == day


def test_the_14153_fixture_is_valid():
    PROGRAM_14153.validate()


@pytest.mark.parametrize("bad", [dict(ipp_us=7000), dict(n_ipp=30), dict(n_ipp=132),
    dict(physical_ipp_us=10000, ipp_us=50000), dict(freq_stop_hz=25e6),
    dict(freq_step_hz=500), dict(physical_ipp_us=None),          # block without physical_ipp_us
    dict(multiplex_phase_pulses=257), dict(mode=4)])
def test_validate_refuses(bad):
    with pytest.raises(ValueError):
        replace(PROGRAM_14153, **bad).validate()
