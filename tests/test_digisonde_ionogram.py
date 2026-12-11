import numpy as np

from hamsci_dsp.digisonde.codes import template
from hamsci_dsp.digisonde.decoder import Decoder
from hamsci_dsp.digisonde.ionogram import assemble, decode_step
from hamsci_dsp.digisonde.program import Program

P4 = Program(name="t", interval_s=60, start_offset_s=0, onset_s=0, freq_start_hz=2.0e6,
             freq_stop_hz=2.1e6, freq_step_hz=25e3, n_ipp=16, ipp_us=10000)
NS = 16 * 1000                     # samples per dwell at 100 kS/s


def noise(seed, scale=0.05):
    r = np.random.default_rng(seed)
    return (scale * (r.standard_normal(NS) + 1j * r.standard_normal(NS))).astype(np.complex64)


def echo(gate, seed):
    return np.roll(template(NS, 1e5, 10000, 3), gate) + noise(seed)


def test_decode_step_finds_the_echo_gate():
    snr, floor = decode_step(P4, echo(300, 0), Decoder(10000))
    assert snr.shape == (2, 1000) and floor.shape == (2,)
    assert int(np.argmax(snr[0])) == 300 and snr[0, 300] > 100


def test_echo_in_one_step_lands_in_its_cell():
    steps = [(k, echo(300, k) if k == 2 else noise(k), "") for k in range(4)]
    ion = assemble(P4, 0, steps)
    assert ion.snr.shape == (2, 4, 1000) and ion.noise.shape == (2, 4)
    assert np.nanargmax(ion.snr[0, 2]) == 300
    assert ion.freqs_hz.tolist() == [2.0e6, 2.025e6, 2.05e6, 2.075e6]
    assert ion.gates_s[1] == 1e-5 and ion.missing == {}


def test_missing_step_is_recorded():
    steps = [(0, noise(0), ""), (1, None, "late retune"), (2, noise(2), ""), (3, noise(3), "")]
    ion = assemble(P4, 0, steps)
    assert ion.missing == {1: "late retune"}
    assert np.isnan(ion.snr[:, 1, :]).all() and np.isnan(ion.noise[:, 1]).all()


def test_a_step_never_offered_is_missing():
    ion = assemble(P4, 0, [(0, noise(0), "")])
    assert set(ion.missing) == {1, 2, 3}


def test_noise_only_sounding_bounds_false_alarms():
    ion = assemble(P4, 0, [(k, noise(10 + k), "") for k in range(4)])
    assert np.isfinite(ion.noise).all()
    assert np.mean(np.isfinite(ion.snr)) < 0.05


def test_short_iq_is_refused():
    import pytest
    with pytest.raises(ValueError):
        decode_step(P4, noise(0)[:NS - 1], Decoder(10000))


def test_multiplexed_program_decodes_at_the_physical_pri():
    from digisonde_fixtures import PROGRAM_14153
    from hamsci_dsp.digisonde.codes import multiplex_pulse_index
    p = PROGRAM_14153                          # 16 pulses at 20 ms effective, 10 ms physical
    gate, phys = 250, 1000
    wave = template(p.n_ipp * phys, 1e5, 10000, 3)
    x = np.zeros(p.n_ipp * 2 * phys, np.complex64)
    for l in range(p.n_ipp):
        slot = multiplex_pulse_index(l, 4, 2)
        x[slot * phys + gate:(slot + 1) * phys] = wave[l * phys:(l + 1) * phys - gate]
    r = np.random.default_rng(6)
    x += (0.02 * (r.standard_normal(x.size) + 1j * r.standard_normal(x.size))).astype(np.complex64)
    snr, floor = decode_step(p, x, Decoder(10000))
    assert snr.shape == (2, 1000) and int(np.argmax(snr[0])) == gate
