"""IRI results shared between processes: the same numbers, computed once."""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from datetime import datetime, timezone

import pytest

from hamsci_dsp.ionosphere import iri_share
from hamsci_dsp.ionosphere.iri_share import ENV_DIR, shared
from hamsci_dsp.ionosphere.model import IonosphericModel

VALUES = {"hmF2": 0.1 + 0.2, "foF2": float("nan"), "TEC": 1 / 3}


class _Counter:
    def __init__(self, values=VALUES):
        self.calls, self.values = 0, values

    def __call__(self):
        self.calls += 1
        return self.values


def test_unset_always_computes(monkeypatch):
    monkeypatch.delenv(ENV_DIR, raising=False)
    run = _Counter()
    shared("k", run)
    shared("k", run)
    assert run.calls == 2


def test_a_hit_returns_the_exact_values(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_DIR, str(tmp_path / "iri"))
    run = _Counter()
    shared("k", run)
    got = shared("k", run)
    assert run.calls == 1
    assert repr(got) == repr(VALUES)  # to the last bit, NaN included


def test_another_key_computes(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_DIR, str(tmp_path))
    run = _Counter()
    shared("a", run)
    shared("b", run)
    assert run.calls == 2


def test_a_damaged_file_computes(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_DIR, str(tmp_path))
    run = _Counter()
    shared("k", run)
    for f in tmp_path.iterdir():
        f.write_text('{"key": "k", "val')
    assert repr(shared("k", run)) == repr(VALUES)
    assert run.calls == 2


def test_an_unusable_folder_computes(monkeypatch, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("")
    monkeypatch.setenv(ENV_DIR, str(blocker / "iri"))
    run = _Counter()
    assert shared("k", run) is VALUES
    assert run.calls == 1


def test_a_failed_run_raises_and_stores_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_DIR, str(tmp_path))

    def fails():
        raise RuntimeError("driver")

    with pytest.raises(RuntimeError):
        shared("k", fails)
    run = _Counter()
    shared("k", run)
    assert run.calls == 1


def test_old_files_are_removed(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_DIR, str(tmp_path))
    shared("old", _Counter())
    past = time.time() - iri_share.KEEP_S - 60
    old = list(tmp_path.iterdir())
    for f in old:
        os.utime(f, (past, past))
    shared("new", _Counter())
    assert not any(f.exists() for f in old)


def _worker(folder, gate, out):
    os.environ[ENV_DIR] = folder

    def slow():
        out.put("ran")
        time.sleep(0.2)
        return VALUES

    gate.wait()
    out.put(repr(shared("k", slow)))


def test_processes_asking_together_run_it_once(tmp_path):
    ctx = mp.get_context("spawn")
    gate, out = ctx.Event(), ctx.Queue()
    ps = [ctx.Process(target=_worker, args=(str(tmp_path), gate, out)) for _ in range(4)]
    for p in ps:
        p.start()
    time.sleep(1.0)
    gate.set()
    got = [out.get(timeout=30) for _ in range(5)]
    for p in ps:
        p.join(30)
    assert got.count("ran") == 1
    assert got.count(repr(VALUES)) == 4


class _FakeIRI:
    def __init__(self):
        self.calls = 0

    def IRI(self, time, altkmrange, glat, glon):  # noqa: N802
        self.calls += 1
        return {"hmF2": 300.0 + time.second, "hmF1": 200.0, "hmE": 110.0,
                "foF2": 8.0, "TEC": 12.5}


def _model(fake):
    m = IonosphericModel(enable_iri=False)
    m._iri_available, m._iri_module, m._iri_version = True, fake, "2020"
    return m


def test_two_models_share_a_point_but_not_another_second(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_DIR, str(tmp_path))
    fake = _FakeIRI()
    ts = datetime(2026, 12, 28, 16, 10, 0, tzinfo=timezone.utc)
    a = _model(fake)._get_iri_heights(ts, 40.0, -105.0)
    b = _model(fake)._get_iri_heights(ts, 40.0, -105.0)
    assert fake.calls == 1
    assert (a.hmF2, a.hmF1, a.hmE, a.foF2) == (b.hmF2, b.hmF1, b.hmE, b.foF2)
    c = _model(fake)._get_iri_heights(ts.replace(second=1), 40.0, -105.0)
    assert fake.calls == 2 and c.hmF2 == 301.0
