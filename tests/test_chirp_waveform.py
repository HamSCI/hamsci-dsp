import numpy as np, pytest
from hamsci_dsp.chirp.waveform import (Waveform, replica, gated, rung_spacing_s,
                                       samples_per_period, fit_gate)
# matched_profile arrives in Task 2; the two fit tests import it locally.

FS = 64_000
LONG = Waveform(4_463_000, -25_733.913, 1.0, gate_period_s=1945.6e-6)
MID = Waveform(13_475_000, 95_580.0, 0.5, gate_period_s=972.8e-6)

def test_group_key_keeps_backfill_form():
    assert LONG.group_key() == "4.4630 -25.73"
    assert Waveform(13_487_500, -99_260.0, 0.5).group_key() == "13.4875 -99.26 0.5s"

def test_replica_one_period_unit_modulus():
    r = replica(LONG, FS)
    assert r.shape == (64_000,) and np.allclose(np.abs(r), 1.0)

def test_period_must_hold_whole_samples():
    assert samples_per_period(MID, 192_000) == 96_000
    with pytest.raises(ValueError):
        samples_per_period(Waveform(4e6, -25e3, 1.0 / 3), 64_000)

def test_rung_spacing_matches_11_08_ladders():
    assert rung_spacing_s(LONG) == pytest.approx(19.973e-3, rel=1e-3)
    assert rung_spacing_s(MID) == pytest.approx(10.755e-3, rel=1e-3)
    assert rung_spacing_s(Waveform(4e6, -25e3)) is None

@pytest.mark.parametrize("wf,fs", [(LONG, 64_000), (MID, 192_000)])
def test_fit_gate_recovers_period(wf, fs):
    from hamsci_dsp.chirp.clean import matched_profile
    rng = np.random.default_rng(3)
    n = samples_per_period(wf, fs)
    x = np.stack([gated(wf, fs, 0.0429) * np.exp(2j*np.pi*rng.random())
                  + 0.3*(rng.standard_normal(n) + 1j*rng.standard_normal(n)) for _ in range(20)])
    plain = Waveform(wf.centre_hz, wf.rate_hz_per_s, wf.period_s)
    fit = fit_gate(matched_profile(x, plain, fs), plain, fs)
    assert fit is not None and fit.period_s == pytest.approx(wf.gate_period_s, rel=0.01)

def test_fit_gate_none_for_ungated_chirp():
    from hamsci_dsp.chirp.clean import matched_profile
    plain = Waveform(4_463_000, -25_733.913)
    x = gated(plain, FS, 0.0429)[None, :]
    assert fit_gate(matched_profile(x, plain, FS), plain, FS) is None
