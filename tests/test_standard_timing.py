"""standard_timing(): the nine standard timing fields beside the T/A labels.

Spec: hf-timestd docs/superpowers/specs/2026-12-13-standard-timing-fields-design.md."""
import math

from hamsci_dsp.timing import standard_timing, STANDARD_TIMING_KEYS

#: T5 and T4: the method's own floor and the 20 ms of radiod processing delay
#: they do not correct, in quadrature, times k = 2.
U_T5 = round(2 * math.hypot(0.5e6, 20e6))
U_T4 = round(2 * math.hypot(1e6, 20e6))


def st(**kw):
    base = dict(t_level="T6", a_level="A1", a_level_provenance="observed", sigma_ns=40)
    base.update(kw)
    return standard_timing(**base)


def test_every_key_always_present():
    assert set(st(t_level=None)) == set(STANDARD_TIMING_KEYS) and len(STANDARD_TIMING_KEYS) == 9


def test_t6_with_chain_delay_record():
    d = st(chain_delay_sigma_ns=12.0)
    ub = math.sqrt(12.0**2 + (150 / math.sqrt(3))**2)
    assert d["time_uncertainty_ns"] == round(2 * math.sqrt(40**2 + ub**2))
    assert (d["time_source"], d["clock_state"], d["time_method"], d["time_floor_source"]) == \
        ("GNSS", "locked", "hamsci:injected-pulse-calibration", "chain-delay")
    assert d["time_coverage_factor"] == 2


def test_t6_without_record_uses_placeholder():
    # 100 ns until a site measures its chain: a station on the 200 ns default
    # knows d_mod only to "under 200 ns" and subtracts no antenna run (12-13).
    d = st(chain_delay_sigma_ns=None)
    ub = math.sqrt(100.0**2 + (150 / math.sqrt(3))**2)
    assert d["time_floor_source"] == "placeholder"
    assert d["time_uncertainty_ns"] == round(2 * math.sqrt(40**2 + ub**2))


def test_t5_t4_t3_t2_t0_rows():
    assert (st(t_level="T5", sigma_ns=0)["time_uncertainty_ns"], st(t_level="T5")["time_method"]) == (U_T5, "hamsci:host-pps")
    t4 = st(t_level="T4", sigma_ns=0)
    assert (t4["time_source"], t4["time_method"], t4["time_uncertainty_ns"]) == ("GNSS", "hamsci:ntp-lan-stratum1", U_T4)
    assert st(t_level="T4", t4_ptp=True)["time_method"] == "hamsci:ptp-lan"
    t3 = st(t_level="T3", sigma_ns=0)
    assert (t3["time_source"], t3["time_method"], t3["time_uncertainty_ns"]) == ("TERRESTRIAL_RADIO", "hamsci:broadcast-time-signal", 2_000_000)
    t2 = st(t_level="T2", sigma_ns=0)
    assert (t2["time_source"], t2["time_method"], t2["time_uncertainty_ns"]) == ("NTP", "hamsci:ntp-internet", 50_000_000)
    t0 = st(t_level="T0")
    assert (t0["time_source"], t0["clock_state"], t0["time_method"], t0["time_uncertainty_ns"], t0["time_floor_source"]) == \
        ("INTERNAL_OSCILLATOR", "free-run", "hamsci:none", None, None)
    assert all(st(t_level=t)["time_floor_source"] == "method" for t in ("T5", "T4", "T3", "T2"))


def test_t1_coasts_on_its_origin_and_grows():
    d = st(t_level="T1", sigma_ns=0, coasting_from="T4", coast_s=100.0, holdover_rate_ppm=2.0)
    assert (d["time_source"], d["clock_state"], d["time_method"], d["time_floor_source"]) == \
        ("GNSS", "holdover", "hamsci:ntp-lan-stratum1", "method")
    assert d["time_uncertainty_ns"] == round(2 * (math.hypot(1e6, 20e6) + 2.0e-6 * 100.0 * 1e9))


def test_t1_with_no_origin_claims_nothing():
    d = st(t_level="T1", coasting_from=None)
    assert (d["time_source"], d["clock_state"], d["time_method"], d["time_uncertainty_ns"]) == ("OTHER", "holdover", None, None)


def test_no_tier_publishes_null_uncertainty():
    d = st(t_level=None)
    assert d["time_uncertainty_ns"] is None and d["time_source"] is None and d["clock_state"] is None


def test_sigma_null_with_a_tier_uses_the_floor_alone():
    assert st(t_level="T2", sigma_ns=None)["time_uncertainty_ns"] == 50_000_000


def test_frequency_fields():
    assert st(a_level="A1")["frequency_source"] == "GNSS"
    assert st(a_level="A0")["frequency_source"] == "INTERNAL_OSCILLATOR"
    assert st(a_level="unknown")["frequency_source"] is None and st(a_level=None)["frequency_source"] is None
    assert st(a_level_provenance="attested")["frequency_provenance"] == "attested"
    assert st(a_level_provenance="guessed")["frequency_provenance"] is None


def test_traceability_ref_passes_through():
    assert st()["traceability_ref"] is None and st(traceability_ref="sf:AC0G-B4")["traceability_ref"] == "sf:AC0G-B4"


def test_a_modelled_chain_says_chain_model():
    """A station whose chain comes from typical values plus its reported
    cables says so, apart from one measured on its own parts (12-13)."""
    d = st(chain_delay_sigma_ns=15.0, chain_delay_source="model")
    ub = math.sqrt(15.0**2 + (150 / math.sqrt(3))**2)
    assert d["time_floor_source"] == "chain-model"
    assert d["time_uncertainty_ns"] == round(2 * math.sqrt(40**2 + ub**2))
    assert st(chain_delay_sigma_ns=15.0)["time_floor_source"] == "chain-delay"
    assert st(chain_delay_sigma_ns=15.0, chain_delay_source="measured")["time_floor_source"] == "chain-delay"
    assert st(chain_delay_sigma_ns=None, chain_delay_source="model")["time_floor_source"] == "placeholder"


# --- deferred review fixes (12-14) -------------------------------------------

def test_a_non_finite_sigma_keeps_the_fields_and_claims_no_u():
    """A NaN (or infinite, or negative) sigma is no measurement.  The function
    used to raise on it (math.floor(nan)), and the authority manager's guard
    then dropped all nine fields.  Now every field but U stands, and U is null:
    an unknown u_A gives no number, never the floor alone."""
    for bad in (float("nan"), float("inf"), -1.0):
        d = st(sigma_ns=bad)
        assert set(d) == set(STANDARD_TIMING_KEYS)
        assert d["time_uncertainty_ns"] is None, bad
        assert (d["time_source"], d["clock_state"], d["time_method"]) == (
            "GNSS", "locked", "hamsci:injected-pulse-calibration")
        assert d["time_floor_source"] == "placeholder"
    t1 = st(t_level="T1", coasting_from="T4", sigma_ns=float("nan"), coast_s=60.0,
            holdover_rate_ppm=0.01)
    assert (t1["clock_state"], t1["time_method"], t1["time_uncertainty_ns"]) == (
        "holdover", "hamsci:ntp-lan-stratum1", None)


def test_a_non_finite_coast_claims_no_u():
    d = st(t_level="T1", coasting_from="T4", sigma_ns=None, coast_s=float("nan"),
           holdover_rate_ppm=0.01)
    assert d["clock_state"] == "holdover" and d["time_uncertainty_ns"] is None


# --- the processing delay T5 and T4 do not correct (12-16) --------------------

def test_t5_and_t4_cover_the_delay_they_do_not_correct():
    """Only T6 measures how late radiod's labels run (rms 20 ms over six
    stations).  At T5 and T4 the label keeps that error, so U must cover it:
    W0WWV at T5 claimed 1 ms while its labels ran 11.4 ms late, SIGMA at T4
    2 ms against 18.5 ms.  KPH2, the latest median, runs 21.4 ms late."""
    for tier in ("T5", "T4"):
        assert st(t_level=tier, sigma_ns=None)["time_uncertainty_ns"] >= 40_000_000
        assert st(t_level=tier, sigma_ns=None)["time_floor_source"] == "method"


def test_a_coast_from_t5_or_t4_keeps_the_delay_term():
    for tier, u in (("T5", U_T5), ("T4", U_T4)):
        d = st(t_level="T1", coasting_from=tier, sigma_ns=None, coast_s=0.0)
        assert d["time_uncertainty_ns"] == u


def test_tiers_that_correct_the_delay_do_not_pay_for_it():
    """T6 measures the delay and T3 reads its offset from the broadcasts in
    the samples themselves, so neither carries it."""
    assert st()["time_uncertainty_ns"] < 1_000
    assert st(t_level="T3", sigma_ns=None)["time_uncertainty_ns"] == 2_000_000
