"""The map's index against radiod's A/D sample count, on a working model of radiod.

The model does what ka9q-radio fleet-v398 does: overlap-save blocks of L input
samples through one front-end FIR of length M (filter.c), an RTP counter that
advances after each block (audio.c), and a status reply sent before the next
block is filtered (radio.c downconvert -> response).  A pulse goes in at a known
A/D sample; the tests ask each count where it was.
"""
from dataclasses import replace

import numpy as np
import pytest

from hamsci_dsp.counter_map import CounterMap, CounterPoll
from hamsci_dsp.t6_anchor import T6Anchor

F_IN, L, M = 48_000, 960, 481            # 20 ms blocks; the filter runs 240 samples late
PULSE = 24_003                           # the A/D sample at the pulse's centre


class Radiod:
    """One channel of the model, ``decim`` input samples to each output sample."""

    def __init__(self, decim, rtp0):
        n = np.arange(L * 60)
        x = np.exp(-0.5 * ((n - PULSE) / 60.0) ** 2)
        h = np.hamming(M)
        y = np.convolve(x, h / h.sum())[:n.size]         # causal: late by (M-1)/2
        self.out, self.decim, self.rtp0, self.olen = y[::decim], decim, rtp0, L // decim

    def status(self, j):
        """The reply sent once block ``j`` has gone out."""
        return CounterPoll(rtp_timesnap=(self.rtp0 + (j + 1) * self.olen) % 2**32,
                           input_samples=j * L, filter_blocksize=L, input_samprate=F_IN,
                           output_samprate=F_IN // self.decim, gps_time_ns=10**18)

    def block_anchor(self, j):
        """radiod's ANCHOR_RTP and ANCHOR_INPUT_SAMPLE (pilot_chan.c)."""
        return (self.rtp0 + j * self.olen) % 2**32, j * L

    def map(self):
        return CounterMap.from_polls([self.status(j) for j in (3, 7, 9, 20)])

    def pulse_rtp(self):
        p = self.out
        i = int(np.argmax(p))
        a, b, c = np.log(p[i - 1:i + 2])
        return self.rtp0 + i + 0.5 * (a - c) / (a - 2 * b + c)


def index_at(m, rtp):
    """input_index for a fractional RTP."""
    return m.input_index(int(rtp)) + (rtp - int(rtp)) * m.ilen / m.olen


@pytest.mark.parametrize("decim, rtp0", [(4, 100), (10, 4_000_000_000)])
def test_adc_offset_finds_the_sample_the_converter_took(decim, rtp0):
    r = Radiod(decim, rtp0)
    m = r.map()
    found = index_at(m, r.pulse_rtp())
    assert found == pytest.approx(PULSE - L + (M - 1) / 2, abs=0.05)    # the map's own count
    assert found + m.adc_offset(M) == pytest.approx(PULSE, abs=0.05)


def test_two_channels_agree_without_the_offset():
    """Why a T6 label needs no correction: both sides carry the same offset."""
    a, b = Radiod(4, 100), Radiod(10, 77_000)
    assert index_at(a.map(), a.pulse_rtp()) == pytest.approx(index_at(b.map(), b.pulse_rtp()),
                                                             abs=0.05)


def test_the_real_station_numbers():
    """AC0G-SIGMA 2026-12-14: 129.6 MS/s, 20 ms blocks, FIR 648001: 17.5 ms."""
    m = CounterMap(0, 0, 2_592_000, 2560, 129_600_000, 0.0, 3)
    assert m.adc_offset(648_001) / m.input_samprate == pytest.approx(17.5e-3, abs=1e-12)


def test_block_anchor_shows_which_pairing_radiod_uses():
    r = Radiod(4, 100)
    rtp, idx = r.block_anchor(5)
    assert r.map().pairs_status_one_block_early(rtp, idx)
    assert not r.map().pairs_status_one_block_early(rtp, idx - L)       # a radiod that pairs them
    assert not r.map().pairs_status_one_block_early(rtp, idx + 1)


def _anchor(r, utc_ns):
    """hf-timestd's file: the pulse is a pilot edge of known UTC."""
    return T6Anchor(radiod_status="x", anchor_input_index=index_at(r.map(), r.pulse_rtp()),
                    anchor_utc_ns=utc_ns, input_samprate=F_IN, input_epoch_gps_s=0.0,
                    counter_epoch_id="e", u_epoch_ns=1.0, k=2.0, p=None,
                    a_level_provenance="assumed", updated_at_ns=0)


@pytest.mark.parametrize("period_s", [1.0, 0.5, 0.25])
def test_sweep_start_puts_the_onset_on_the_utc_second(period_s):
    """radiod's sweep time at A/D sample n is fmod(n / f_in + start, period)
    (sweep.c).  It must equal UTC modulo the period."""
    utc = 1_797_000_000_123_456_789
    r = Radiod(4, 100)
    a = _anchor(r, utc)
    start = a.sweep_start_s(period_s, r.map().adc_offset(M))
    assert 0 <= start < period_s
    t = (PULSE / F_IN + start) % period_s
    want = (utc % round(period_s * 1e9)) / 1e9
    assert (t - want + period_s / 2) % period_s - period_s / 2 == pytest.approx(0, abs=2e-6)


def test_sweep_start_keeps_nanoseconds_at_a_large_count():
    a = replace(_anchor(Radiod(4, 100), 1_797_000_000_500_000_000), input_samprate=129_600_000,
                anchor_input_index=87_848_356_896_000.5)
    n = 87_848_356_896_000 + 2_268_000                  # the anchor's A/D sample, less half
    start = a.sweep_start_s(1.0, 2_268_000.0)
    from fractions import Fraction
    t = (Fraction(n) / 129_600_000 + Fraction(start)) % 1
    assert abs(float(t) - 0.5) < 6e-9                   # half a sample is 3.9 ns


def test_utc_of_a_reported_sweep_epoch():
    r = Radiod(4, 100)
    a = _anchor(r, 5_000_000_000)
    off = r.map().adc_offset(M)
    assert a.utc_ns_at_adc(PULSE, off) == pytest.approx(5_000_000_000, abs=2_000)
    assert a.utc_ns_at_adc(PULSE + F_IN, off) - a.utc_ns_at_adc(PULSE, off) == 1_000_000_000


@pytest.mark.parametrize("bad", [0, -5, None, 2.5, True])
def test_adc_offset_needs_the_reported_filter_length(bad):
    with pytest.raises(ValueError):
        Radiod(4, 100).map().adc_offset(bad)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), 1 / 3])
def test_sweep_start_needs_a_period(bad):
    with pytest.raises(ValueError):
        _anchor(Radiod(4, 100), 0).sweep_start_s(bad, 0.0)
