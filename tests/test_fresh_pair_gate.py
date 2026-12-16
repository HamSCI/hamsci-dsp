"""FreshPairGate: hold a stream's first anchor until radiod's pair is recent."""
import logging
from types import SimpleNamespace

from hamsci_dsp.timing import FreshPairGate


class Clock:
    now = 100.0

    def __call__(self):
        return self.now


def ci(age):
    return SimpleNamespace(anchor_age_s=lambda: age)


def test_a_recent_pair_passes():
    assert FreshPairGate(mono_fn=Clock()).ready(ci(0.4))


def test_an_old_or_unknown_pair_waits_and_a_fresh_one_ends_the_wait():
    g = FreshPairGate(mono_fn=Clock())
    assert not g.ready(ci(859.0))
    assert not g.ready(ci(None))
    assert g.ready(ci(0.2))


def test_after_the_grace_it_goes_on_and_says_so_once(caplog):
    clock = Clock()
    g = FreshPairGate(grace_s=30.0, mono_fn=clock)
    with caplog.at_level(logging.WARNING):
        assert not g.ready(ci(None))
        clock.now += 29.0
        assert not g.ready(ci(None))
        clock.now += 1.0
        assert g.ready(ci(None))
        assert g.ready(ci(None))
    assert sum("no fresh" in r.message for r in caplog.records) == 1


def test_each_new_wait_gets_its_own_grace():
    clock = Clock()
    g = FreshPairGate(grace_s=30.0, mono_fn=clock)
    assert not g.ready(ci(None))
    assert g.ready(ci(0.1))
    clock.now += 1000.0
    assert not g.ready(ci(700.0))


def test_a_source_with_no_radiod_pair_is_never_held():
    g = FreshPairGate(mono_fn=Clock())
    assert g.ready(None)                                  # Kiwi, standalone
    assert g.ready(SimpleNamespace(gps_time=1))           # older ka9q-python
