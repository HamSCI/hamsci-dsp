"""Shared test fixtures for hamsci_dsp.digisonde (test-only)."""
from hamsci_dsp.digisonde.program import Program

# GIRO program 14153 as the catalog describes it; placeholder values until a
# capture measures the real ones.
PROGRAM_14153 = Program(
    name="14153", interval_s=450, start_offset_s=0, onset_s=0.0,
    freq_start_hz=2e6, freq_stop_hz=16e6, freq_step_hz=25e3,
    n_ipp=16, ipp_us=20000, physical_ipp_us=10000, multiplex_block_pulses=4,
    fine_step_hz=5000, mode=3)
