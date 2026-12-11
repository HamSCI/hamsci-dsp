"""Ported from chirpsounder2's digisonde_match.rs tests (988c847)."""
import numpy as np
import pytest

from hamsci_dsp.digisonde.codes import template
from hamsci_dsp.digisonde.search import CodeSearch

N, SR = 16000, 100e3


def test_identifies_known_code_ipp_carrier_and_delay():
    c = template(N, SR, 5000, 3)
    i = np.arange(N)
    z = c[(i + N - 17) % N] * np.exp(2j * np.pi * 3000 * i / SR).astype(np.complex64)
    m = CodeSearch(N, SR).seek(z, 4000., 1000.)
    assert (m.ipp_us, m.mode) == (5000, 3)
    assert abs(m.carrier_offset_hz - 3000) < 8
    assert abs(m.lag_s - 0.00017) < 0.00002 and m.coherence > 0.4


@pytest.mark.parametrize("ipp", [20000, 40000])
def test_custom_bank_recovers_multiplexed_pulse_spacing(ipp):
    z = template(N, SR, ipp, 0)
    m = CodeSearch(N, SR, ipps=(5000, 10000, 20000, 40000)).seek(z, 0., 5000.)
    assert m.ipp_us == ipp and m.coherence > 0.99 and abs(m.lag_s) < 0.00002


@pytest.mark.parametrize("carrier", [0., 5000.])
def test_unmodulated_carrier_is_not_a_detection(carrier):
    z = np.exp(2j * np.pi * carrier * np.arange(N) / 100000.).astype(np.complex64)
    assert CodeSearch(N, SR).seek(z, 10000., 5000., doppler_bins=2) is None


@pytest.mark.parametrize("carrier", [0., 5000.])
def test_code_train_survives_a_stronger_stationary_carrier(carrier):
    code = template(N, SR, 10000, 3)
    z = code + 10 * np.exp(2j * np.pi * carrier * np.arange(N) / 100000.).astype(np.complex64)
    m = CodeSearch(N, SR).seek(z, 10000., 5000.)
    assert m.score_db > 10 and m.coherence > 0.1
    assert abs(m.carrier_offset_hz) < 20 and m.lag_s < 0.00002


def test_single_impulse_is_not_a_detection():
    z = np.zeros(N, np.complex64)
    z[723] = 1
    assert CodeSearch(N, SR).seek(z, 0., 1000.) is None


def test_both_polarizations_resolve_mode_three():
    z = template(N, SR, 10000, 3, all_pol=True)
    m = CodeSearch(N, SR).seek(z, 0., 5000.)
    assert (m.ipp_us, m.mode, m.all_polarizations) == (10000, 3, True)
    assert abs(m.carrier_offset_hz) < 1 and m.coherence > 0.99


@pytest.mark.parametrize("order", [False, True])
def test_polarization_first_order_is_identified(order):
    legacy = template(N, SR, 10000, 3, all_pol=True, fine=2, block=2)
    physical = np.zeros(N, np.complex64)
    for p in range(16):
        if (p // 2) % 2 != 0:
            continue
        selected = (p // 4) * 2 + p % 2
        logical = (selected // 4) * 4 + [0, 2, 1, 3][selected % 4] if order else selected
        source = (logical // 2) * 4 + logical % 2
        physical[p * 1000:(p + 1) * 1000] = legacy[source * 1000:(source + 1) * 1000]
    m = CodeSearch(N, SR, ipps=(10000,), programs=((2, 2),), orders=(False, True)).seek(
        physical, 0., 5000.)
    assert m.polarization_interleaved == order
    assert m.coherence > 0.95 and m.lag_s < 0.00002
    wrong = CodeSearch(N, SR, ipps=(10000,), programs=((2, 2),), orders=(not order,)).seek(
        physical, 0., 5000.)
    assert wrong is None or wrong.coherence < m.coherence * 0.8


@pytest.mark.parametrize("block", [1, 2, 4])
def test_multiplexed_delay_does_not_fold_at_the_physical_pri(block):
    delay = 2441
    code = template(N, SR, 10000, 3, fine=2, block=block)
    x = code[(np.arange(N) + N - delay) % N]
    m = CodeSearch(N, SR, ipps=(10000,), programs=((2, 1), (2, 2), (2, 4))).seek(x, 0., 5000.)
    error = (m.lag_s - delay / 100e3 + 0.04) % 0.08 - 0.04
    assert m.coherence > 0.6 and abs(error) < 2e-5
