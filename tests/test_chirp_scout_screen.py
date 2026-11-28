"""The scout's four screens and the signature match."""
from hamsci_dsp.chirp.scout_screen import (
    MATCH, Signature, artefact_reason, match_key, persistent, reject_match)
from hamsci_dsp.chirp.streaks import Streak


def streak(centre=4.46e6, rate=25_730.0, period=1.0, span=20_000.0, snr=20.0,
           n=8, fit=0.95):
    return Streak(centre_hz=centre, span_hz=span, rate_hz_per_s=rate,
                  period_s=period, duration_s=None, snr_db=snr, n_sweeps=n,
                  fit_score=fit, clipped=False, starts_s=())


def sig(key="k", centre=4.46e6, rate=25_730.0, period=1.0, span=20_000.0):
    return Signature(centre, rate, period, span, key)


def test_persistent_needs_sweeps_and_period():
    assert persistent(streak())
    assert not persistent(streak(n=4))
    assert persistent(streak(n=2), min_sweeps=2)
    assert not persistent(streak(fit=0.79))
    assert not persistent(streak(period=None))


def test_carrier_is_an_artefact():
    assert artefact_reason(streak(rate=150.0), []) == "carrier"
    assert artefact_reason(streak(rate=-199.0), []) == "carrier"
    assert artefact_reason(streak(rate=200.0), []) == ""


def test_alias_needs_a_stronger_opposite_twin():
    ny = 5.0e6
    me = streak(centre=4.0e6, rate=25_000.0, snr=10.0)
    twin = streak(centre=2 * ny - 4.0e6 + 2_000.0, rate=-25_000.0, snr=35.0)
    assert artefact_reason(me, [me, twin], nyquist_hz=ny) == "alias"
    weak = streak(centre=twin.centre_hz, rate=-25_000.0, snr=20.0)
    assert artefact_reason(me, [weak], nyquist_hz=ny) == ""
    assert artefact_reason(me, [twin]) == ""  # no nyquist given
    same_sign = streak(centre=twin.centre_hz, rate=25_000.0, snr=35.0)
    assert artefact_reason(me, [same_sign], nyquist_hz=ny) == ""
    off = streak(centre=twin.centre_hz + 2_000.0, rate=-25_000.0, snr=35.0)
    assert artefact_reason(me, [off], nyquist_hz=ny) == ""
    other_period = streak(centre=twin.centre_hz, rate=-25_000.0, snr=35.0,
                          period=1.02)
    assert artefact_reason(me, [other_period], nyquist_hz=ny) == ""
    no_period = streak(centre=twin.centre_hz, rate=-25_000.0, snr=35.0,
                       period=None)
    assert artefact_reason(me, [no_period], nyquist_hz=ny) == ""


def test_match_tolerances():
    one = lambda s: match_key(s, [sig()])
    assert one(streak(centre=4.46e6 + 2_999)) == "k"
    assert one(streak(centre=4.46e6 + 3_001)) == ""
    assert one(streak(rate=25_850.0)) == "k"
    # The brief's 25 900 would match: below 100 kHz/s the 500 Hz/s floor
    # (not 0.5 %) sets the tolerance, as in the server.
    assert one(streak(rate=26_200.0)) == "k"
    assert one(streak(rate=26_231.0)) == ""
    low = lambda r: match_key(streak(rate=r), [sig(rate=300.0)])
    assert low(700.0) == "k"           # 500 Hz/s floor
    assert low(801.0) == ""
    assert one(streak(rate=-25_730.0)) == ""   # opposite sign
    assert one(streak(period=1.009)) == "k"
    assert one(streak(period=1.02)) == ""


def test_rate_tolerance_uses_the_larger_magnitude():
    # 501 apart: tolerance 500 from 100 000, 502.5 from 100 501.
    pub = [sig(rate=100_000.0)]
    assert match_key(streak(rate=100_501.0), pub) == "k"
    assert match_key(streak(rate=100_000.0), [sig(rate=100_501.0)]) == "k"
    assert match_key(streak(rate=100_511.0), pub) == ""


def test_zero_rate_agrees_with_either_sign():
    assert match_key(streak(rate=0.0), [sig(rate=-300.0)]) == "k"
    assert match_key(streak(rate=-300.0), [sig(rate=0.0)]) == "k"


def test_missing_period_skips_the_period_test():
    assert match_key(streak(period=None), [sig(period=7.0)]) == "k"
    assert match_key(streak(period=7.0), [sig(period=None)]) == "k"
    assert match_key(streak(period=7.0), [sig(period=1.0)]) == ""


def test_wide_span_needs_overlap():
    wide = streak(centre=10e6, span=500e3, rate=1e6)
    pub = lambda c: sig(centre=c, rate=1e6, span=500e3)
    # 40 % overlap: no match, though a 3 kHz centre test would also fail.
    assert match_key(wide, [pub(10e6 + 300e3)]) == ""
    # 60 % overlap: match although the centres are 200 kHz apart.
    assert match_key(wide, [pub(10e6 + 200e3)]) == "k"
    # one span unknown: the centre test applies.
    assert match_key(wide, [Signature(10e6 + 200e3, 1e6, 1.0, None, "k")]) == ""


def test_closest_wins_with_ties_by_rate_then_key():
    s = streak()
    pubs = [sig("far", centre=4.46e6 + 2_000), sig("near", centre=4.46e6 - 500)]
    assert match_key(s, pubs) == "near"
    pubs = [sig("b", rate=25_800.0), sig("a", rate=25_740.0)]
    assert match_key(s, pubs) == "a"
    assert match_key(s, [sig("b"), sig("a")]) == "a"


def test_reject_match_returns_chirp_id():
    rej = [sig("chirp-123"), sig("chirp-9", centre=9e6)]
    assert reject_match(streak(), rej) == "chirp-123"
    assert reject_match(streak(centre=7e6), rej) == ""
    assert reject_match(streak(), []) == ""


def test_match_rules_are_overridable():
    tight = dict(MATCH, centre_tol_hz=100.0)
    assert match_key(streak(centre=4.46e6 + 500), [sig()], tight) == ""
