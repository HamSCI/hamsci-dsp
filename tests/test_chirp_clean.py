import numpy as np, pytest
from hamsci_dsp.chirp.waveform import Waveform, gated, samples_per_period, rung_spacing_s
from hamsci_dsp.chirp.clean import matched_profile, clean, tag_ladder

FS = 64_000
WF = Waveform(4_463_000, -25_733.913, 1.0, gate_period_s=1945.6e-6)

def _mix(wf, fs, truth, m=30, noise=0.6, seed=1):
    rng = np.random.default_rng(seed); n = samples_per_period(wf, fs)
    x = np.zeros((m, n), complex)
    for i in range(m):
        for tau, a in truth:
            x[i] += a * np.exp(2j*np.pi*rng.random()) * gated(wf, fs, tau)
        x[i] += noise * (rng.standard_normal(n) + 1j*rng.standard_normal(n))
    return x

def _nearest_us(got, tau, period):
    return min(abs(((g - tau + period/2) % period) - period/2) for g in got) * 1e6

def test_four_arrivals_within_half_microsecond():
    truth = [(0.042906, 1.0), (0.000246, 0.42), (0.054850, 0.15), (0.300000, 0.05)]
    comps, _ = clean(matched_profile(_mix(WF, FS, truth), WF, FS), WF, FS)
    arrivals = [c.tau_s for c in tag_ladder(comps, WF) if c.tag == "A"]
    for tau, _a in truth:
        assert _nearest_us(arrivals, tau, 1.0) < 0.5

@pytest.mark.parametrize("rel_db", [-8.0, -12.0, -16.0])
def test_arrival_on_a_rung_survives(rel_db):
    L = rung_spacing_s(WF)
    truth = [(0.042906, 1.0), (0.042906 + L, 10 ** (rel_db / 20))]
    comps, _ = clean(matched_profile(_mix(WF, FS, truth, m=100, seed=2), WF, FS), WF, FS)
    assert any(abs(c.tau_s - (0.042906 + L)) < 1e-6 for c in comps)

@pytest.mark.parametrize("wf,fs", [
    (Waveform(4_463_000, +25_733.913, 1.0, gate_period_s=1945.6e-6), 64_000),   # up-sweep
    (Waveform(13_475_000, 95_580.0, 0.5, gate_period_s=972.8e-6), 192_000),     # 0.5 s period
])
def test_up_sweep_and_half_second_period(wf, fs):
    truth = [(0.0123, 1.0), (0.2101, 0.3)]
    comps, _ = clean(matched_profile(_mix(wf, fs, truth, m=20), wf, fs), wf, fs)
    got = [c.tau_s for c in tag_ladder(comps, wf) if c.tag == "A"]
    for tau, _a in truth:
        assert _nearest_us(got, tau, wf.period_s) < 0.5

def test_one_arrival_leaves_one_A_and_no_rung_arrivals():
    x = _mix(WF, FS, [(0.042906, 1.0)])
    comps = tag_ladder(clean(matched_profile(x, WF, FS), WF, FS)[0], WF)
    assert [c.tag for c in comps].count("A") == 1
