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


# ------------------------------------------------------- the broker mirror job

def test_sync_does_not_run_before_score_has():
    """The mirror copies the ledger score just graded. On the first tick of a
    slot — the one that spawns score — there is nothing new to mirror, and
    running anyway would race the pass that is writing it."""
    due = dict(scheduler_due(_t(2026, 12, 28, 10, 5), {}))
    assert "score" in due
    assert "sync" not in due


def test_sync_runs_once_score_has_fired_and_exited():
    """Score fired for the 10:00 slot and the process is gone: the mirror is
    now due for that same slot."""
    last = {"score": _t(2026, 12, 28, 10, 0)}
    due = dict(scheduler_due(_t(2026, 12, 28, 10, 5), last))
    assert "sync" in due
    assert due["sync"] == _t(2026, 12, 28, 10, 0)


def test_sync_waits_while_score_is_still_running():
    """The fired-marker alone is not enough: score is marked before it is
    spawned, so a tick 30s later would otherwise mirror a half-graded book."""
    last = {"score": _t(2026, 12, 28, 10, 0)}
    assert "sync" not in dict(
        scheduler_due(_t(2026, 12, 28, 10, 1), last, {"score": object()}))
    # and once it exits, the mirror is due
    assert "sync" in dict(
        scheduler_due(_t(2026, 12, 28, 10, 1), last, {}))


def test_sync_fires_at_most_once_per_slot():
    """Idempotent downstream, but re-spawning every 30s tick would still hammer
    the Alpaca API and fill the log with no-op lines."""
    last = {"score": _t(2026, 12, 28, 10, 0),
            "sync": _t(2026, 12, 28, 10, 0)}
    assert "sync" not in dict(scheduler_due(_t(2026, 12, 28, 10, 20), last))
    # the next slot opens a new mirror
    assert "sync" in dict(
        scheduler_due(_t(2026, 12, 28, 10, 31),
                      {**last, "score": _t(2026, 12, 28, 10, 30)}))


def test_sync_runs_on_a_weekend_too():
    """Score ticks 24/7 and so does the mirror — both are idempotent no-ops
    off-hours, and gating the mirror on the trading calendar would mean the
    first weekday pass has stale state to catch up on."""
    due = dict(scheduler_due(_t(2026, 12, 26, 10, 5),
                             {"score": _t(2026, 12, 26, 10, 0)}))
    assert "sync" in due
    assert "digest" not in due and "brief" not in due


def test_the_loop_hands_the_running_map_to_the_due_check():
    """Pins the WIRING, not the behaviour: every test above calls
    scheduler_due() directly and passes its own running map, so none of them
    would notice the loop forgetting to pass one. A loop that passed none would
    make sync fire while score is still writing the ledger — the exact race
    test_sync_waits_while_score_is_still_running guards against in isolation.

    It also pins that the loop passes the DAY-CALL time rather than letting
    scheduler_due fall back to its own default: two copies of "09:45" is how the
    schedule and the thing that claims the day come to disagree.

    This is a source assertion because _scheduler_loop is a 30s-sleep thread
    with no seam to drive; it proves the argument is passed, nothing about what
    happens to it."""
    import inspect
    from predict import app, autorefresh
    src = inspect.getsource(app._scheduler_loop)
    assert "scheduler_due(now, last, running," in src
    assert "DEFAULT_DAY_CALL_ET" in src
    # the day job is registered, or the due check would spawn a KeyError
    assert app._BATCH_JOBS["day"] == "scripts/day_call.py"
    assert autorefresh.DEFAULT_DAY_CALL_ET == "09:45"


# ------------------------------------------------------------- the day call

def test_the_day_call_fires_once_per_trading_day():
    """The daily direction call is the only prediction that can open a trade, so
    the schedule has to produce one every session. Until this job existed
    nothing did: the watchlist ran "30m", and the paper book was driven by slot
    calls whose verdicts were coin flips 11 times out of 12."""
    mon = _t(2026, 12, 28, 9, 45)
    due = dict(scheduler_due(mon, {}))
    assert due["day"] == _t(2026, 12, 28, 9, 45).date()
    # once fired, the rest of the session is quiet about it
    last = {"day": "2026-12-28"}
    assert "day" not in dict(scheduler_due(_t(2026, 12, 28, 12, 30), last))
    # the next session fires again
    assert "day" in dict(scheduler_due(_t(2026, 12, 29, 9, 45), last))


def test_the_day_call_waits_for_its_time_and_not_on_a_weekend():
    mon = _t(2026, 12, 28, 9, 44)
    assert "day" not in dict(scheduler_due(mon, {}))
    assert "day" in dict(scheduler_due(_t(2026, 12, 28, 9, 45), {}))
    # Saturday: no session, so no call — the script's own guard is the backstop
    assert "day" not in dict(scheduler_due(_t(2027, 1, 2, 10, 0), {}))


def test_the_day_call_time_is_configurable_and_the_default_is_safe():
    """A malformed setting must fall back rather than raise inside the scheduler
    loop, where an exception would stop every other job firing too."""
    mon = _t(2026, 12, 28, 10, 30)
    assert "day" in dict(scheduler_due(mon, {}, day_call_et="08:00"))
    assert "day" not in dict(scheduler_due(mon, {}, day_call_et="11:00"))
    for bad in ("", "nonsense", None, "99:99", "12:75", 1234):
        # every unusable value falls back to 09:45, which 10:30 is past —
        # so the day call still fires, instead of being silently cancelled
        assert "day" in dict(scheduler_due(mon, {}, day_call_et=bad)), bad
    from predict import autorefresh
    assert autorefresh.day_call_hhmm("99:99") == (9, 45)
    assert autorefresh.day_call_hhmm("07:15") == (7, 15)


def test_the_day_job_is_registered_with_a_script_that_exists():
    """A due job with no script is a FileNotFoundError in the scheduler thread
    every 30 seconds, and the only record of it is a log nobody reads."""
    import pathlib
    from predict.app import _BATCH_JOBS
    root = pathlib.Path(__file__).resolve().parents[1]
    for job, script in _BATCH_JOBS.items():
        assert (root / script).exists(), f"{job} -> {script} is missing"
