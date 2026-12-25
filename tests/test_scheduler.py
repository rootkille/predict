"""The container's batch-job scheduler (score / digest / brief).

The due-check is pure — no clock reads beyond its argument, no I/O — so the
whole schedule is testable without a running server or subprocess. Each job
must fire on its calendar slot and never twice in the same slot / day, which
is what makes a container restart safe (the scripts' own dedup markers are the
second line of defence)."""
from datetime import datetime
from zoneinfo import ZoneInfo

from predict.app import scheduler_due

ET = ZoneInfo("America/New_York")


def _t(y, mo, d, h, mi, s=0):
    return datetime(y, mo, d, h, mi, s, tzinfo=ET)


def test_score_fires_each_30min_slot_once():
    # first ever tick (last empty): score is due
    due = dict(scheduler_due(_t(2026, 12, 28, 10, 5), {}))
    assert "score" in due
    # same slot, already fired -> not due again
    last = {"score": _t(2026, 12, 28, 10, 0)}
    assert "score" not in dict(scheduler_due(_t(2026, 12, 28, 10, 29), last))
    # the next slot -> due again
    assert "score" in dict(scheduler_due(_t(2026, 12, 28, 10, 30), last))


def test_score_slot_boundaries():
    # 12:29:59 belongs to the 12:00 slot; 12:30:00 opens the 12:30 slot
    a = dict(scheduler_due(_t(2026, 12, 28, 12, 29, 59), {}))
    b = dict(scheduler_due(_t(2026, 12, 28, 12, 30, 0), {}))
    assert a["score"] == _t(2026, 12, 28, 12, 0)
    assert b["score"] == _t(2026, 12, 28, 12, 30)


def test_digest_and_brief_fire_once_on_a_weekday():
    # Mon Dec 28, 16:20 — past both 09:00 and 16:15, first tick of the day
    due = dict(scheduler_due(_t(2026, 12, 28, 16, 20), {}))
    assert {"score", "digest", "brief"} <= set(due)
    # all already fired today -> only a fresh score slot can be due
    last = {"score": _t(2026, 12, 28, 16, 0),
            "digest": datetime(2026, 12, 28).date(),
            "brief": datetime(2026, 12, 28).date()}
    due2 = dict(scheduler_due(_t(2026, 12, 28, 16, 25), last))
    assert "digest" not in due2 and "brief" not in due2


def test_digest_waits_until_1615_and_brief_until_0900():
    # 08:59 — brief not yet due, digest obviously not
    due = dict(scheduler_due(_t(2026, 12, 28, 8, 59), {}))
    assert "brief" not in due and "digest" not in due
    # 09:00 sharp — brief due
    assert "brief" in dict(scheduler_due(_t(2026, 12, 28, 9, 0), {}))
    # 14:00 — brief due (past 9), digest not yet (before 16:15)
    due = dict(scheduler_due(_t(2026, 12, 28, 14, 0), {}))
    assert "brief" in due and "digest" not in due


def test_weekend_runs_score_but_not_digest_or_brief():
    # Sat Dec 26 — score still ticks (idempotent no-op), no brief/digest
    due = dict(scheduler_due(_t(2026, 12, 26, 16, 30), {}))
    assert "score" in due
    assert "digest" not in due and "brief" not in due
