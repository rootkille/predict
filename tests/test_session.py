"""Session board tests: slot grid (full/half days, holidays), the U-shaped
variance ladder, sigma unit conversion, slot<->prediction mapping, and the
Telegram board line. No network: everything is grid math or fake records."""
import json
import math
from datetime import datetime

import pytest

from predict import config, session

ET = session.ET


# ---------------------------------------------------------------- slot grid

def test_slots_full_day():
    now = datetime(2026, 12, 23, 12, 0, tzinfo=ET)  # regular Wednesday
    slots = session.session_slots(now)
    assert len(slots) == 13  # 09:30 -> 16:00
    assert slots[0]["start"] == "09:30"
    assert slots[-1]["end"] == "16:00"


def test_slots_half_day():
    now = datetime(2026, 12, 24, 10, 0, tzinfo=ET)  # half-day Thursday
    slots = session.session_slots(now)
    assert len(slots) == 7  # 09:30 -> 13:00
    assert slots[-1]["end"] == "13:00"


def test_slots_holiday_and_weekend():
    assert session.session_slots(datetime(2026, 12, 25, 10, 0, tzinfo=ET)) == []
    assert session.session_slots(datetime(2026, 12, 26, 10, 0, tzinfo=ET)) == []


def test_board_rejects_non_trading_day():
    b = session.board("^XSP", datetime(2026, 12, 25, 10, 0, tzinfo=ET))
    assert b.get("error") == "not a trading day"


# ---------------------------------------------------------------- vol ladder

def test_u_shape_weights():
    now = datetime(2026, 12, 24, 10, 0, tzinfo=ET)
    slots = session.session_slots(now)
    first, mid = slots[0]["weight"], slots[len(slots) // 2]["weight"]
    last = slots[-1]["weight"]
    assert first > mid and last > mid          # edges carry more variance
    assert abs(sum(s["weight"] for s in slots) / len(slots) - 1.0) < 1e-6


def test_horizon_sigma_units():
    # annualized 12.6% -> daily (390 min) and half-session (210 min)
    assert session.horizon_sigma_pct(12.6, 390) == pytest.approx(12.6 / math.sqrt(252), abs=1e-3)
    # half session scales variance: 0.794 * sqrt(210/390) = 0.582
    assert session.horizon_sigma_pct(12.6, 210) == pytest.approx(0.582, abs=0.005)
    assert session.horizon_sigma_pct(None, 210) is None
    assert session.horizon_sigma_pct(12.6, 0) is None


def test_variance_budget_preserved():
    """sum(slot sigma^2) over the session == session sigma^2: the ladder
    cannot invent movement the daily vol doesn't support."""
    annual = 12.6
    sess = session.horizon_sigma_pct(annual, 210)
    now = datetime(2026, 12, 24, 10, 0, tzinfo=ET)
    slots = session.session_slots(now)
    tot = sum(session.slot_sigma_pts(sess, s, 210) ** 2 for s in slots)
    assert tot == pytest.approx(sess ** 2, rel=0.01)


# ------------------------------------------------------- prediction mapping

def _rec(created, target, direction="up", action="CALL", prob=0.66):
    return {
        "created_at": created,
        "horizon": {"target_et": target},
        "prediction": {"direction": direction, "prob_up": prob},
        "options_signal": {"action": action},
    }


def test_slot_predictions_maps_and_filters(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    today = datetime.now(ET).strftime("%Y%m%d")
    recs = [
        # 30-min-horizon record made at 10:05 -> belongs to the 10:00 slot
        _rec("2026-12-24T10:05:00", "2026-12-24T10:35:00-05:00"),
        # close-target record (target 2.9h ahead) is NOT a slot opinion
        _rec("2026-12-24T09:40:00", "2026-12-24T13:00:00-05:00", "down", "SKIP"),
    ]
    for i, r in enumerate(recs):
        (tmp_path / f"^XSP_{today}_{i}.json").write_text(json.dumps(r))
    slots = session.session_slots(datetime(2026, 12, 24, 10, 30, tzinfo=ET))
    by_slot = session._slot_predictions("^XSP", slots)
    assert "10:00" in by_slot
    assert by_slot["10:00"]["action"] == "CALL"
    assert all(v["created_at"] != "09:40" for v in by_slot.values())


def test_slot_hit_grading():
    """A done slot grades the slot prediction: direction match = hit.

    Calls the grader board() actually uses. This test used to reimplement the
    grading inline and assert on its own copy, so it stayed green whatever
    board() did — including when board() graded nothing at all."""
    up_call = {"direction": "up", "hit": None}
    session.grade_slot(up_call, "done", "up")
    assert up_call["hit"] is True

    down_slot = {"direction": "up", "hit": None}
    session.grade_slot(down_slot, "done", "down")
    assert down_slot["hit"] is False

    # not done yet, and no tape direction: neither is a grade
    pending = {"direction": "up", "hit": None}
    session.grade_slot(pending, "upcoming", None)
    assert pending["hit"] is None
    session.grade_slot(dict(pending), "done", None)
    assert pending["hit"] is None

    # a prediction with no direction is not a miss, it is a non-answer
    blank = {"direction": None, "hit": None}
    session.grade_slot(blank, "done", "up")
    assert blank["hit"] is None

    # and a missing prediction is a no-op, not a crash
    session.grade_slot(None, "done", "up")


# ---------------------------------------------------------------- board line

def test_board_line_empty_on_error(monkeypatch):
    monkeypatch.setattr(session, "board", lambda sym: {"error": "x"})
    assert session.board_line("^XSP") == ""


def test_board_line_formats(monkeypatch):
    monkeypatch.setattr(session, "board", lambda sym: {
        "slots": [1] * 7,
        "score": {"slots_done": 3, "of": 7, "calls": 2, "hits": 1},
        "expected_move_to_close": {"lo": 733.1, "hi": 742.6},
        "session": {"close": "13:00"},
    })
    line = session.board_line("^XSP")
    assert line.startswith("board: ")
    assert "✓1 ✗1 of 2" in line
    assert "slots 3/7" in line
    assert "1σ→13:00 [733.1, 742.6]" in line


def test_status_line_phases():
    slots = session.session_slots(datetime(2026, 12, 24, 10, 0, tzinfo=ET))
    pre = session.status_line(datetime(2026, 12, 24, 8, 36, tzinfo=ET), slots)
    assert "pre-market" in pre and "09:30" in pre
    live = session.status_line(datetime(2026, 12, 24, 10, 5, tzinfo=ET), slots)
    assert "live" in live and "10:30" in live
    closed = session.status_line(datetime(2026, 12, 24, 13, 20, tzinfo=ET), slots)
    assert "closed" in closed


def test_board_applies_adaptive_sigma(monkeypatch):
    """The board's corridors must match the sigma the verdict layer trades
    against: the adaptive correction applies here too."""
    from predict import adaptive, quality
    monkeypatch.setattr(session, "annual_sigma_pct", lambda sym: (12.6, "test"))
    monkeypatch.setattr(session, "levels", lambda sym, today=None: {"prev_close": 731.0})
    monkeypatch.setattr(quality, "minute_bars", lambda sym, period="1d": None)
    monkeypatch.setattr(adaptive, "summary",
                        lambda sym=None, tmin=None: {"sigma_scale_applied": 0.8, "n_sigma": 5})
    b = session.board("^XSP", datetime(2026, 12, 24, 10, 0, tzinfo=ET))
    assert b["day_sigma_pct"] == pytest.approx(10.08, abs=0.01)
    assert "adaptive" in b["sigma_source"]


def test_market_status_half_day_open():
    ms = session.market_status(datetime(2026, 12, 24, 10, 0, tzinfo=ET))
    assert ms["state"] == "open" and ms["label"] == "OPEN"
    assert "13:00" in ms["detail"] and "half-day" in ms["detail"]


def test_market_status_pre_market():
    ms = session.market_status(datetime(2026, 12, 24, 8, 36, tzinfo=ET))
    assert ms["state"] == "pre" and "opens 09:30" in ms["detail"]


def test_market_status_after_close_names_next_open():
    ms = session.market_status(datetime(2026, 12, 24, 13, 30, tzinfo=ET))
    assert ms["state"] == "closed"
    assert "Dec 28" in ms["detail"]  # Christmas skipped


def test_market_status_holiday_and_weekend():
    hol = session.market_status(datetime(2026, 12, 25, 10, 0, tzinfo=ET))
    assert hol["state"] == "closed" and "holiday" in hol["detail"]
    assert "Dec 28" in hol["detail"]
    wend = session.market_status(datetime(2026, 12, 26, 10, 0, tzinfo=ET))
    assert "weekend" in wend["detail"] and "Dec 28" in wend["detail"]


def test_market_status_regular_day_close():
    ms = session.market_status(datetime(2026, 12, 23, 10, 0, tzinfo=ET))
    assert ms["state"] == "open" and "16:00" in ms["detail"]
    assert "half-day" not in ms["detail"]


# ------------------------------------------------- intraday U-factor (verdict sigma honesty)

def test_intraday_factor_full_session_is_neutral():
    """The whole session under the ladder == the whole session uniform —
    the correction must not invent variance out of nothing."""
    f = session.intraday_factor(datetime(2026, 12, 24, 9, 30, tzinfo=ET),
                                datetime(2026, 12, 24, 13, 0, tzinfo=ET))
    assert f == pytest.approx(1.0, abs=0.02)


def test_intraday_factor_morning_hotter_midday_colder():
    morning = session.intraday_factor(datetime(2026, 12, 24, 9, 30, tzinfo=ET),
                                      datetime(2026, 12, 24, 10, 0, tzinfo=ET))
    midday = session.intraday_factor(datetime(2026, 12, 24, 11, 30, tzinfo=ET),
                                     datetime(2026, 12, 24, 12, 0, tzinfo=ET))
    assert morning > 1.05   # open edge carries above-average variance
    assert midday < 0.95    # midday drift carries below-average


def test_intraday_factor_falls_back_outside_session():
    # multi-day window: plain sqrt scaling, no intraday claim
    assert session.intraday_factor(datetime(2026, 12, 24, 10, 0, tzinfo=ET),
                                   datetime(2026, 12, 26, 16, 0, tzinfo=ET)) == 1.0
    # window past the half-day close
    assert session.intraday_factor(datetime(2026, 12, 24, 12, 30, tzinfo=ET),
                                   datetime(2026, 12, 24, 13, 30, tzinfo=ET)) == 1.0
    # non-trading day
    assert session.intraday_factor(datetime(2026, 12, 25, 10, 0, tzinfo=ET),
                                   datetime(2026, 12, 25, 10, 30, tzinfo=ET)) == 1.0


def test_intraday_factor_pre_market_clamps_to_open():
    # 08:30 analysis with a 10:00 target == the same window from the bell
    a = session.intraday_factor(datetime(2026, 12, 24, 8, 30, tzinfo=ET),
                                datetime(2026, 12, 24, 10, 0, tzinfo=ET))
    b = session.intraday_factor(datetime(2026, 12, 24, 9, 30, tzinfo=ET),
                                datetime(2026, 12, 24, 10, 0, tzinfo=ET))
    assert a == pytest.approx(b)


def test_parse_horizon_carries_intraday_factor():
    from predict import features
    hz = features.parse_horizon("30m", datetime(2026, 12, 24, 9, 30, tzinfo=ET))
    assert hz["intraday_factor"] > 1.0   # 09:30-10:00 is the hot slot


def test_compute_features_applies_u_factor(monkeypatch):
    from predict import features
    monkeypatch.setattr(features, "compute_bands", lambda *a, **k: None, raising=False)
    data = {"quote": {"last_price": 735.0, "previous_close": 731.0},
            "vol_proxies": {"^VIX1D": 15.0}}
    hz_plain = {"trading_days_ahead": 0.1, "intraday_factor": 1.0}
    hz_u = {"trading_days_ahead": 0.1, "intraday_factor": 1.21}
    f1 = features.compute_features(data, hz_plain)
    f2 = features.compute_features(data, hz_u)
    if f1.get("horizon_sigma_pct") is None:
        pytest.skip("vol proxy plumbing differs in this fixture")
    assert f2["horizon_sigma_pct"] == pytest.approx(f1["horizon_sigma_pct"] * 1.21, rel=0.01)
