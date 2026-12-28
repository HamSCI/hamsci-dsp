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

def _rung_recovery(rel_db, m, seeds=20):
    """Seeds (of 1..seeds) where a component lands within 1 us of the rung arrival."""
    L = rung_spacing_s(WF)
    hit = 0
    for seed in range(1, seeds + 1):
        truth = [(0.042906, 1.0), (0.042906 + L, 10 ** (rel_db / 20))]
        comps, _ = clean(matched_profile(_mix(WF, FS, truth, m=m, seed=seed), WF, FS), WF, FS)
        hit += any(abs(c.tau_s - (0.042906 + L)) < 1e-6 for c in comps)
    return hit


@pytest.mark.slow
@pytest.mark.parametrize("m,rel_db", [(30, -8.0), (100, -12.0)])
def test_arrival_on_a_rung_is_recovered_in_90_percent_of_seeds(m, rel_db):
    """A rung-hidden arrival is recovered within 1 us in >= 90 % of 20 seeds.

    Claims: at m=30 sweeps, down to -8 dB under the main peak; at m=100
    sweeps, down to -12 dB.  Measured recovery over seeds 1..20 (noise 0.6,
    arrival on the +1 rung of a 0 dB arrival):

        rel level    m=30    m=100
         -3 dB      19/20     -
         -4 dB      18/20     -
         -6 dB      18/20     -
         -8 dB      18/20   20/20
        -10 dB      14/20   18/20
        -12 dB      10/20   18/20
        -14 dB       9/20   14/20
        -16 dB       9/20   12/20

    Weaker levels recover in under 90 % of seeds and carry no claim.
    """
    assert _rung_recovery(rel_db, m) >= 18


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


def test_a_windowed_profile_with_its_own_response_gives_the_same_components():
    """A dechirped channel holds only the lags of its delay window."""
    truth = [(0.042906, 1.0), (0.061500, 0.3)]
    p = matched_profile(_mix(WF, FS, truth), WF, FS)
    i0, n = int(0.010 * FS), int(0.080 * FS)

    def response(tau_s):
        r = matched_profile(gated(WF, FS, i0 / FS + tau_s)[None, :], WF, FS)
        return (r / r.max())[i0:i0 + n]

    whole, _ = clean(p, WF, FS)
    part, res = clean(p[i0:i0 + n], WF, FS, response=response, period_s=n / FS)
    assert res.size == n
    a = sorted(c.tau_s for c in tag_ladder(whole, WF) if c.tag == "A" and 0.01 < c.tau_s < 0.09)
    b = sorted(c.tau_s + i0 / FS for c in tag_ladder(part, WF) if c.tag == "A")
    assert len(b) >= 2
    for tau, _a in truth:
        assert _nearest_us(b, tau, 1.0) < 0.5 and _nearest_us(a, tau, 1.0) < 0.5


def test_joint_fit_matches_least_squares():
    from hamsci_dsp.chirp.clean import joint_fit
    rng = np.random.default_rng(3)
    A = np.abs(rng.standard_normal((20_000, 8)))
    y = A @ np.arange(1.0, 9.0) + 0.1 * rng.standard_normal(20_000)
    assert np.allclose(joint_fit(A, y), np.linalg.lstsq(A, y, rcond=None)[0], rtol=1e-10)


def test_joint_fit_survives_a_repeated_column():
    from hamsci_dsp.chirp.clean import joint_fit
    a = np.random.default_rng(4).standard_normal(5_000)
    A = np.stack([a, a], axis=1)                    # no unique answer: the SVD decides
    got = joint_fit(A, 3 * a)
    assert np.allclose(got, np.linalg.lstsq(A, 3 * a, rcond=None)[0])
