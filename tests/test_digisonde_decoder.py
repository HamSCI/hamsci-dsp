import numpy as np
import pytest

from hamsci_dsp.digisonde.codes import multiplex_pulse_index, template
from hamsci_dsp.digisonde.decoder import Decoder


@pytest.mark.parametrize("block", [1, 2, 4, 16])
def test_demultiplexing_recovers_a_known_delay(block):
    nr, nipp, lag = 1000, 16, 80
    wave = template(nipp * nr, 100_000., 10000, 3)
    physical, sel = np.zeros((2 * nipp, nr), np.complex64), 0
    for p in range(2 * nipp):
        if (p // block) % 2 == 0:
            physical[p, lag:] = wave[sel * nr: sel * nr + nr - lag]
            sel += 1
    d = Decoder(10000)
    dec = [d.decode_ipp(physical[multiplex_pulse_index(p, block, 2)].copy(), p)
           for p in range(nipp)]
    pw = d.power(dec)
    assert pw.shape == (2, 1000) and pw.dtype == np.float32
    assert abs(int(np.argmax(pw[0])) - lag) <= 1


def test_doppler_shift_keeps_the_delay():
    nr, nipp, lag = 1000, 32, 333
    wave = template(nipp * nr, 100_000., 10000, 3)
    rows = np.zeros((nipp, nr), np.complex64)
    for p in range(nipp):
        rows[p, lag:] = wave[p * nr: p * nr + nr - lag] * np.exp(1j * 0.4 * (p // 4))
    d = Decoder(10000)
    pw = d.power([d.decode_ipp(rows[p], p) for p in range(nipp)])
    assert abs(int(np.argmax(pw[0])) - lag) <= 1


def test_clip_ratio_below_two_is_refused():
    with pytest.raises(ValueError):
        Decoder(10000).decode_ipp(np.zeros(1000, np.complex64), 0, clip_ratio=1.5)


def test_wrong_length_is_refused():
    with pytest.raises(ValueError):
        Decoder(10000).decode_ipp(np.zeros(999, np.complex64), 0)
