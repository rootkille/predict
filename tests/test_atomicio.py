"""Durable state I/O.

These tests exist because the bugs they cover were real, not hypothetical:
a torn write that read back as "no history" and then overwrote the real
history, and a shared mutable default that made the second update of a
session write state nobody had asked for. The property under test is the one
the whole project depends on — a state file is never silently replaced by an
empty one.
"""
import json
import multiprocessing
import os
from pathlib import Path

import pytest

from predict import atomicio


# ---------------------------------------------------------------- writes

def test_write_is_atomic_and_readable(tmp_path):
    p = tmp_path / "state.json"
    atomicio.write_json(p, {"a": 1})
    assert json.loads(p.read_text()) == {"a": 1}
    # no temp file or lock left behind on success
    assert sorted(x.name for x in tmp_path.iterdir()) == ["state.json"]


def test_write_survives_over_existing(tmp_path):
    p = tmp_path / "state.json"
    atomicio.write_json(p, {"n": 1})
    atomicio.write_json(p, {"n": 2})
    assert json.loads(p.read_text()) == {"n": 2}


# ---------------------------------------------------------------- corruption

def test_empty_file_is_not_read_as_empty_state(tmp_path):
    """A 0-byte file is the signature of a pre-atomicity truncated write.
    Returning the default would make "unreadable" indistinguishable from
    "no history", and the next save would erase the real state."""
    p = tmp_path / "state.json"
    p.write_text("")
    with pytest.raises(atomicio.CorruptState):
        atomicio.read_json(p, [])


def test_torn_write_is_quarantined_not_overwritten(tmp_path):
    p = tmp_path / "state.json"
    p.write_text('{"positions": [{"status": "open"', )   # truncated mid-value
    got = atomicio.read_json_or_default(p, {"positions": []})
    assert got == {"positions": []}                       # caller sees the default
    asides = list(tmp_path.glob("state.json.corrupt-*"))
    assert len(asides) == 1                              # ...but the bytes survive
    assert "status" in asides[0].read_text()
    assert atomicio.corruption_report()                   # and it is visible


def test_wrong_shape_is_quarantined(tmp_path):
    """Parses fine, wrong structure — the ledger loader's own guard."""
    p = tmp_path / "state.json"
    p.write_text('{"positions": "not a list"}')
    aside = atomicio.quarantine(p, "positions must be a list")
    assert aside and aside.exists() and not p.exists()
    assert "bad shape" in atomicio.corruption_report()[-1]["error"]


# ---------------------------------------------------------------- the default

def test_default_is_a_copy_not_the_callers_object(tmp_path):
    """update_json must never hand back the caller's own default object.

    Regression: a module-level EMPTY_LEDGER constant was returned by
    reference, so one caller's append became the next caller's starting
    state. Two different ledgers sharing that constant then saw each other's
    positions — the second one's duplicate check matched a position that was
    not on its own file, so it skipped the write and reported success.
    """
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    shared = {"positions": []}

    def add(state):
        state["positions"].append("x")
        return state

    atomicio.update_json(a, add, shared)
    assert shared == {"positions": []}          # caller's object untouched
    assert json.loads(a.read_text()) == {"positions": ["x"]}

    # a DIFFERENT file must start from an empty ledger, not from a's contents
    atomicio.update_json(b, add, shared)
    assert json.loads(b.read_text()) == {"positions": ["x"]}
    assert shared == {"positions": []}


def test_update_is_read_modify_write(tmp_path):
    p = tmp_path / "n.json"
    for _ in range(5):
        atomicio.update_json(p, lambda cur: cur + 1, 0)
    assert json.loads(p.read_text()) == 5


def test_update_on_missing_file_writes_the_default_plus_change(tmp_path):
    p = tmp_path / "missing.json"
    out = atomicio.update_json(p, lambda cur: {"positions": cur["positions"] + [1]},
                               {"positions": []})
    assert out == {"positions": [1]}
    assert json.loads(p.read_text()) == {"positions": [1]}


# ---------------------------------------------------------------- concurrency

def _hammer(path_str, counter, n):
    path = Path(path_str)
    for _ in range(n):
        atomicio.update_json(path, lambda cur: cur + 1, 0)
        counter.value += 1


def test_concurrent_updates_lose_nothing(tmp_path):
    """Two OS processes mutating one file must not drop each other's write.

    This is the exact race the paper ledger had: the FastAPI app and the
    score_pass subprocess both opened and settled positions, and each
    read-modify-write could land on top of the other's."""
    p = tmp_path / "race.json"
    procs = []
    for _ in range(4):
        c = multiprocessing.Value("i", 0)
        proc = multiprocessing.Process(target=_hammer, args=(str(p), c, 25))
        procs.append((proc, c))
        proc.start()
    for proc, _ in procs:
        proc.join(timeout=120)
        assert proc.exitcode == 0
    assert json.loads(p.read_text()) == 100    # 4 x 25, none lost


def test_lock_is_released_after_a_failed_write(tmp_path):
    """A writer that raises inside update_json must not leave the lock held,
    or every later process stalls until the lock goes stale."""
    p = tmp_path / "boom.json"

    def boom(cur):
        raise ValueError("nope")

    with pytest.raises(ValueError):
        atomicio.update_json(p, boom, 0)
    # the lock is gone, so a fresh writer gets straight in
    assert atomicio.update_json(p, lambda c: c + 1, 0) == 1
    assert not (tmp_path / "boom.json.lock").exists()


def test_stale_lock_is_broken_not_waited_on(tmp_path):
    p = tmp_path / "stuck.json"
    lp = tmp_path / "stuck.json.lock"
    lp.write_text("999999")
    old = os.path.getmtime(lp) - atomicio.LOCK_STALE_S - 5
    os.utime(lp, (old, old))
    assert atomicio.update_json(p, lambda c: c + 1, 0) == 1
    assert not lp.exists()