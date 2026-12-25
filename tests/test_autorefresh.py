"""Auto-refresh scheduler — the system's heartbeat: session guard, slot grid,
double-fire dedup (slot coverage + atomic claim), and failure retry.

The scheduling layer shipped without tests; these pin the behaviour the 30-min
cadence depends on: exactly one record per symbol per slot, half-day/holiday
awareness, and a failed analyze retried instead of voiding the slot.
"""
import json
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from predict import autorefresh, config

ET = ZoneInfo("America/New_York")


@pytest.fixture
def datadir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    autorefresh._alerted.clear()
    return tmp_path


# ---------------------------------------------------------------- session guard

def test_in_session_half_day_holidays_and_weekends():
    half = datetime(2026, 12, 24, tzinfo=ET)  # Thu, 13:00 ET close
    assert autorefresh.in_session(half.replace(hour=9, minute=30))
    assert autorefresh.in_session(half.replace(hour=12, minute=59))
    assert not autorefresh.in_session(half.replace(hour=13, minute=0))  # half-day close
    assert not autorefresh.in_session(half.replace(hour=9, minute=29))  # pre-open
    assert not autorefresh.in_session(datetime(2026, 12, 25, 10, 0, tzinfo=ET))  # Christmas
    assert not autorefresh.in_session(datetime(2026, 12, 26, 10, 0, tzinfo=ET))  # Saturday
    full = datetime(2026, 12, 28, tzinfo=ET)  # Mon, regular session
    assert autorefresh.in_session(full.replace(hour=15, minute=30))
    assert not autorefresh.in_session(full.replace(hour=16, minute=0))  # 16:00 close


def test_slot_start_on_30min_grid():
    t = datetime(2026, 12, 24, 12, 29, 59, tzinfo=ET)
    assert autorefresh.slot_start(t) == datetime(2026, 12, 24, 12, 0, tzinfo=ET)
    assert autorefresh.slot_key(t.replace(minute=30)) == "20261224T1230"


# ---------------------------------------------------------------- slot coverage

def test_slot_covered_needs_fresh_mtime_and_matching_horizon(datadir):
    ss = datetime(2026, 12, 24, 12, 30, tzinfo=ET)
    # a record from the previous slot does not cover this one
    stale = datadir / "^XSP_20261224_120500.json"
    stale.write_text(json.dumps({"horizon_input": "30m"}))
    os.utime(stale, (ss.timestamp() - 120,) * 2)
    assert not autorefresh.slot_covered("^XSP", "30m", ss)
    # a record written inside the slot with a matching horizon covers it
    fresh = datadir / "^XSP_20261224_123100.json"
    fresh.write_text(json.dumps({"horizon_input": "30m"}))
    os.utime(fresh, (ss.timestamp() + 60,) * 2)
    assert autorefresh.slot_covered("^XSP", "30m", ss)
    # a manual 'close' record must NOT cover the 30m slot
    assert not autorefresh.slot_covered("^XSP", "close", ss)


# ---------------------------------------------------------------- slot claim

def test_claim_slot_is_atomic_per_symbol_and_slot(datadir):
    assert autorefresh.claim_slot("^XSP", "20261224T1230")
    assert not autorefresh.claim_slot("^XSP", "20261224T1230")  # second scheduler loses
    assert autorefresh.claim_slot("^XSP", "20261224T1300")      # next slot is free
    assert autorefresh.claim_slot("SPY", "20261224T1230")       # other symbol is free


# ---------------------------------------------------------------- the tick

def _tick_env(monkeypatch, analyze_impl):
    from predict import analyze, telegram, watchlist
    monkeypatch.setattr(watchlist, "enabled",
                        lambda: [{"symbol": "^XSP", "horizon": "30m"}])
    monkeypatch.setattr(analyze, "analyze", analyze_impl)
    alerts = []
    monkeypatch.setattr(telegram, "send", lambda msg: alerts.append(msg) or True)
    monkeypatch.setattr(telegram, "fmt_system_alert", lambda t: t)
    return alerts


def test_run_due_retries_failed_slot_and_alerts_once(datadir, monkeypatch):
    calls = {"n": 0}

    def boom(symbol, horizon):
        calls["n"] += 1
        raise RuntimeError("llm down")

    alerts = _tick_env(monkeypatch, boom)
    now = datetime(2026, 12, 24, 12, 30, 10, tzinfo=ET)
    lines = autorefresh.run_due(now, source="app")
    assert any("FAILED" in l for l in lines) and len(alerts) == 1
    # the claim is released so the next tick retries — a transient failure
    # must not void the whole 30-min slot
    assert not autorefresh._lock_path("^XSP", "20261224T1230").exists()
    autorefresh.run_due(now + timedelta(seconds=30), source="app")
    assert calls["n"] == 2          # retried
    assert len(alerts) == 1         # but alerted once per slot, not per retry


def test_run_due_success_claims_slot_and_skips_second_tick(datadir, monkeypatch):
    calls = {"n": 0}

    def ok(symbol, horizon):
        calls["n"] += 1
        return {"prediction": {"point_prediction": 744.0, "direction": "up",
                               "prob_up": 0.62},
                "options_signal": {"action": "SKIP"}}

    _tick_env(monkeypatch, ok)
    now = datetime(2026, 12, 24, 12, 30, 10, tzinfo=ET)
    lines = autorefresh.run_due(now, source="app")
    assert any("744.0" in l and "[SKIP]" in l for l in lines)
    assert autorefresh._lock_path("^XSP", "20261224T1230").exists()
    # second tick in the same slot: no record on disk (analyze is mocked), but
    # the claim still blocks a double run
    autorefresh.run_due(now + timedelta(seconds=30), source="app")
    assert calls["n"] == 1
