"""One test per item of the fix spec (see CHANGES.md)."""
import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from predict import (adaptive, analysis, atomicio, card, config, options, quality,
                     scoring, session, settings, telegram, ticket, tuning, validate)

ET = ZoneInfo("America/New_York")
NOON = datetime(2026, 12, 28, 12, 10, tzinfo=ET)


def rec(hm="09:30", spot=739.0, sigma=0.15, p=0.6, trigger="scheduled", point=739.5):
    h, m = map(int, hm.split(":"))
    c = datetime(2026, 12, 28, h, m, 20)
    return {"symbol": "^XSP", "created_at": c.isoformat(), "trigger": trigger,
            "horizon": {"target_et": (c + timedelta(minutes=30)).replace(tzinfo=ET).isoformat(),
                        "trading_minutes_ahead": 30},
            "snapshot_at_analysis": {"spot": spot, "sigma_pct": sigma},
            "prediction": {"prob_up": p, "direction": "up", "point_prediction": point}}


def grade(p=0.6, up=True, c="2026-12-28T10:00:05", tgt="2026-12-28T10:30:00-05:00", **k):
    return {"symbol": "^XSP", "created_at": c, "target_et": tgt, "horizon_tmin": 30,
            "prob_up": p, "spot_at_analysis": 740.0, "actual": 741.0 if up else 739.0,
            "actual_method": "direct feed", "in_85": True, "point_error_pct": 0.1,
            "naive_error_pct": 0.1, **k}


@pytest.fixture
def board(monkeypatch):
    def run(last, recs):
        monkeypatch.setattr(session, "annual_sigma_pct", lambda s: (10.0, "t"))
        monkeypatch.setattr(session, "levels", lambda s, today=None: {"last": last, "prev_close": 743.1})
        monkeypatch.setattr(session, "_today_records", lambda s: recs)
        monkeypatch.setattr(session, "_slot_moves", lambda *a: {})
        monkeypatch.setattr(adaptive, "summary", lambda s=None, t=None: {})
        return {s["start"]: s for s in session.board("^XSP", NOON)["slots"]}
    return run


# --- P0-1, P1-3, P1-4
def test_a_past_row_does_not_move_with_the_live_price(board):
    recs = [rec()]
    a, b = board(741.30, recs)["09:30"], board(750.00, recs)["09:30"]
    assert a["band"] == b["band"]
    assert sum(a["band"]) / 2 == pytest.approx(739.0, abs=0.01)


def test_a_past_slot_without_a_forecast_is_missed_not_invented(board):
    s = board(741.3, [rec()])["10:00"]
    assert s["band"] is None and s["band_source"] == "not recorded"
    assert s["missed"] == "the app was not running"


def test_a_missed_slot_gives_the_real_reason(board, monkeypatch, tmp_path):
    from predict import autorefresh
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    autorefresh.note_slot("^XSP", "20261228T1000")
    autorefresh.note_slot("^XSP", "20261228T1030", "The model does not fit")
    autorefresh.note_slot("^XSP", "20261228T1030")          # a later beat keeps it
    b = board(741.3, [rec()])
    assert b["10:00"]["missed"] == "no forecast was made"
    assert b["10:30"]["missed"] == "The model does not fit"
    assert b["11:00"]["missed"] == "the app was not running"


def test_an_unreadable_forecast_says_so(board):
    bad = rec("10:00"); bad["prediction"] = None
    assert "could not be read" in board(741.3, [bad])["10:00"]["missed"]


def test_a_rerun_does_not_replace_the_slots_forecast(board):
    again = rec("09:30", spot=745.0, trigger="manual"); again["created_at"] = "2026-12-28T09:45:00"
    assert board(741.3, [rec(), again])["09:30"]["prediction"]["spot"] == 739.0


# --- P0-2
@pytest.mark.parametrize("t,ok", [("2026-12-25T16:00:00-05:00", False),
                                  ("2026-12-24T13:00:00-05:00", True),
                                  ("2026-12-24T14:00:00-05:00", False),
                                  ("2026-12-26T12:00:00-05:00", False),
                                  ("2026-12-28T16:00:00-05:00", True)])
def test_only_open_market_targets_count(t, ok):
    assert scoring.target_was_open(t) is ok


def test_a_holiday_grade_leaves_the_record(monkeypatch):
    cards = [grade(), grade(c="2026-12-25T10:00:00", tgt="2026-12-25T10:30:00-05:00")]
    monkeypatch.setattr(scoring, "load_scorecard", lambda: cards)
    assert scoring.horizon_record("^XSP")[0]["n"] == 1


# --- P0-3
def test_no_output_contradicts_itself():
    for i in range(101):
        for gap in (-1.0, 0.0, 1.0):
            p = {"prob_up": i / 100, "point_prediction": 740 + gap, "direction": "up"}
            validate.resolve_direction(p, 740.0)
            assert p["point_prediction"] == 740 + gap          # never moved
            if p["direction"] == "up":
                assert p["prob_up"] >= 0.55 and gap >= 0
            elif p["direction"] == "down":
                assert p["prob_up"] <= 0.45 and gap <= 0
            else:
                assert p["direction"] == "none"


def test_the_exact_case_from_the_page():
    p = {"prob_up": 0.60, "point_prediction": 741.89, "direction": "up"}
    flags = validate.resolve_direction(p, 741.95)
    assert p["direction"] == "none" and p["direction_conflict"] and flags


def test_a_contradiction_cannot_trade():
    r = rec(p=0.9); r["prediction"]["direction_conflict"] = True
    assert options.evaluate(r)["action"] == "SKIP"


# --- P0-4
def chain(rows, at=NOON):
    return {"expiry": "2026-12-28", "fetched_at": at.isoformat(), "rows": rows, "source": "t"}


CALL = {"side": "call", "strike": 741.0, "bid": 0.85, "ask": 0.87, "iv": 3.6}


def test_market_iv_uses_the_trading_clock():
    m = options.market_iv(chain([CALL]), 741.30, 741, "CALL", minutes=125)
    assert m["iv_pct"] == pytest.approx(6.6, abs=0.2)


def test_market_iv_takes_the_index_level_from_the_option_pair():
    put = {"side": "put", "strike": 741.0, "bid": 0.55, "ask": 0.57}
    late = options.market_iv(chain([CALL, put]), 745.0, 741, "CALL", minutes=125)
    assert late["basis"] == "option quotes" and late["iv_pct"] == pytest.approx(6.6, abs=0.2)


def test_app_vol_respects_the_time_covered():
    assert analysis.annualize(0.5, 97.5) == pytest.approx(2 * analysis.annualize(0.5, 390), abs=0.02)


# --- P0-5
def test_max_loss_is_the_ask_plus_commission():
    assert options.max_loss_usd(0.87, 130) == 88.30
    assert options.max_loss_usd(None, 130) is None


def test_the_page_and_telegram_show_contract_dollars():
    t = {"symbol": "^XSP", "tradable": True, "reasons": [], "session_date": "2026-12-28",
         "generated_at": NOON.isoformat(),
         "direction": {"side": "CALL", "action": "CALL", "prob_up": .65},
         "bid": {"action": "quote", "limit_x100": 86, "mid_x100": 86, "never_above_x100": 87,
                 "spread_pct": 2, "strike": 741, "expiry": "2026-12-28", "quoted_at": None},
         "exit": {"action": "plan", "limit_x100": 86, "tp_value_x100": 200, "cut_value_x100": 40,
                  "take_profit": 745, "cut": 739, "out_by": "16:00", "profit_x100": 110,
                  "loss_x100": 48, "max_loss_x100": 88, "friction_x100": 3, "reward_risk": 2,
                  "breakeven_move": .1}}
    msg = telegram.fmt_ticket(t)
    assert "$88 per contract" in msg and "$0.88" not in msg
    page = (config._ROOT / "src/predict/static/index.html").read_text()
    assert "usdCt(x.max_loss_x100)" in page


def test_no_live_ask_means_no_paper_trade(monkeypatch, tmp_path):
    monkeypatch.setattr(options, "PAPER_FILE", tmp_path / "p.json")
    monkeypatch.setattr(options, "_is_day", lambda r: True)
    monkeypatch.setattr(options, "evaluate", lambda r, open_pos=None: {
        "action": "CALL", "side": "CALL", "premium": 0.3, "chain": None, "cost_pct": 20})
    assert options.maybe_open(rec()) is None


# --- P1-5
def test_paper_buys_at_the_ask_and_settles_on_the_strike(monkeypatch, tmp_path):
    monkeypatch.setattr(options, "PAPER_FILE", tmp_path / "p.json")
    monkeypatch.setattr(options, "_is_day", lambda r: True)
    tgt = "2026-12-28T16:00:00-05:00"
    monkeypatch.setattr(options, "evaluate", lambda r, open_pos=None: {
        "action": "CALL", "side": "CALL", "strike": 742, "spot": 741.6, "premium": .3,
        "cost_pct": 20, "target_et": tgt,
        "chain": {"bid_x100": 80, "ask_x100": 90, "mid_x100": 85, "expiry": "2026-12-28"}})
    pos = options.maybe_open(rec())
    assert pos["premium"] == 0.90
    monkeypatch.setattr(scoring, "actual_price_at", lambda s, t: (743.0, "direct feed"))
    done = options.grade_open(datetime(2026, 12, 28, 16, 5, tzinfo=ET))
    assert done[0]["settle"] == 1.0                       # 743 - 742, not 743 - 741.6
    assert done[0]["pnl"] == pytest.approx(1.0 - 0.90 - 0.013, abs=0.006)
    assert options.stats()["total_pnl_usd"] == pytest.approx(9, abs=1)


# --- P0-6
@pytest.fixture
def ctl(monkeypatch, tmp_path):
    monkeypatch.setattr(adaptive, "STATE", tmp_path / "a.json")
    monkeypatch.setattr(tuning, "STATE", tmp_path / "t.json")


def outcome(i, hit=False):
    return {"symbol": "^XSP", "target_et": f"t{i}", "created_at": f"c{i}", "horizon_tmin": 30,
            "in_85": hit, "spot_at_analysis": 740.0, "actual": 740.1, "_pred_sigma_pct": 0.2,
            "_prob_up": 0.7, "residual_pct": 0.0}


def test_the_same_outcome_counts_once(ctl):
    adaptive.update(outcome(1)); before = adaptive.STATE.read_text()
    assert "duplicate" in adaptive.update(outcome(1))
    assert adaptive.STATE.read_text() == before


def test_nothing_is_applied_before_fifty_then_five_percent_a_day(ctl):
    close = datetime(2026, 12, 28, 16, 5, tzinfo=ET)
    for i in range(49):
        adaptive.update(outcome(i))
    adaptive.roll_daily(close)
    assert adaptive.get_band_scale("^XSP") == adaptive.get_sigma_scale("^XSP") == 1.0
    adaptive.update(outcome(49))
    nxt = close + timedelta(days=1)
    adaptive.roll_daily(nxt.replace(hour=12))             # mid-session: no step
    assert adaptive.get_sigma_scale("^XSP") == 1.0
    adaptive.roll_daily(nxt); adaptive.roll_daily(nxt)    # twice, one step
    assert adaptive.get_sigma_scale("^XSP") == pytest.approx(0.95)
    assert adaptive.get_band_scale("^XSP") == pytest.approx(1.05)


def test_horizons_learn_separately(ctl):
    adaptive.update({**outcome(1), "horizon_tmin": 380})
    assert adaptive.load_state("^XSP")["n_band"] == 0
    assert adaptive.load_state("^XSP#DAY")["n_band"] == 1


def test_a_downward_drift_is_detected(ctl):
    for i in range(15):
        adaptive.update({**outcome(i), "residual_pct": -0.35 - 0.05 * i})
    assert adaptive.load_state("^XSP")["drift"]["triggers"] >= 1


def test_the_learned_band_scale_reaches_the_band(ctl):
    st = adaptive.load_state("^XSP"); st["n_band"] = 60; st["applied"]["band"] = 1.2
    adaptive.save_state(st, "^XSP")
    f = {"spot": 700.0, "horizon_sigma_pct": 1.0}
    adaptive.apply_to_feats(f, "^XSP")
    assert f["bands"]["eighty_five"][1] == pytest.approx(700 * (1 + 1.44 * 1.2 / 100), abs=.01)


# --- P1-1, P1-2, P1-3
def test_direction_uses_fifty_percent_as_a_fair_yardstick():
    tiny = {**grade(), "actual": 740.01}
    assert scoring.direction_call(tiny, (.55, .45)) is True
    assert scoring.direction_call(grade(p=0.5), (.55, .45)) is None


def test_horizons_are_not_pooled_and_reruns_not_counted(monkeypatch):
    cards = [grade(c="2026-12-28T13:30:10"), grade(c="2026-12-28T13:45:42", up=False),
             grade(c="2026-12-28T14:00:10", trigger="manual"),
             grade(c="2026-12-28T09:45:00", tgt="2026-12-28T16:00:00-05:00", horizon_tmin=375)]
    monkeypatch.setattr(scoring, "load_scorecard", lambda: cards)
    rows = {r["horizon"]: r for r in scoring.horizon_record("^XSP")}
    assert rows["intraday_short"]["n"] == 1 and rows["intraday_short"]["left_out"] == 2
    assert rows["intraday"]["n"] == 1
    assert all(r["label"] == "Not proven" for r in rows.values())


def test_wilson_matches_the_review():
    lo, hi = scoring.wilson(20, 35)
    assert lo < 0.42 and hi > 0.70


# --- P1-6
def test_an_old_price_blocks_the_trade(monkeypatch):
    import pandas as pd
    bars = pd.DataFrame({"Close": [1.0]}, index=[NOON - timedelta(minutes=16)])
    monkeypatch.setattr(quality, "effective_bars", lambda s: (bars, "native"))
    assert quality.price_age_sec("^XSP", NOON) == 900
    r = rec(p=0.8)
    r["features"] = {"horizon_sigma_pct": 0.6, "spot": 741.0}
    monkeypatch.setattr(ticket, "_day_record", lambda s, n: r)
    monkeypatch.setattr(ticket, "_slot_consensus", lambda s, n: {})
    monkeypatch.setattr(ticket, "_live_spot", lambda s, f, now=None: (741.0, "live"))
    monkeypatch.setattr(options, "open_position", lambda s, n=None: None)
    from predict import data
    monkeypatch.setattr(data, "fetch_chain_slice", lambda s, p, b=None: chain([CALL]))
    t = ticket.build("^XSP", now=NOON, cfg=settings.DEFAULTS["options"])
    assert not t["tradable"] and any("price delayed" in x for x in t["reasons"])
    fresh = pd.DataFrame({"Close": [1.0]}, index=[NOON - timedelta(seconds=80)])
    monkeypatch.setattr(quality, "effective_bars", lambda s: (fresh, "native"))
    t = ticket.build("^XSP", now=NOON, cfg=settings.DEFAULTS["options"])
    assert t["tradable"], t["reasons"]
    # P2: the card agrees with the ticket, and prices the ask
    monkeypatch.setattr(session, "board", lambda s, n=None: {"expected_move_to_close": {"lo": 739, "hi": 743}})
    c = card.build("^XSP", "day", NOON)
    assert c["verdict"] == "PAPER CALL"
    assert c["cost"]["cost_usd"] == 87.0 and c["cost"]["break_even"] == 741.87
    assert c["cost"]["max_loss_usd"] == 88.3


# --- Telegram switch
def test_telegram_off_opens_no_connection(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "s.json")
    atomicio.write_json(tmp_path / "s.json", {"telegram": {"enabled": True, "bot_token": "x"}})
    calls = []
    def deny(*a, **k):
        calls.append(a); raise OSError
    monkeypatch.setattr(telegram.urllib.request, "urlopen", deny)
    monkeypatch.setenv("TELEGRAM_ENABLED", "false")
    assert telegram.send("hi", chat_id="1") is False
    assert telegram.fetch_updates() == [] and telegram.discover_chats() == []
    assert telegram.get_chat_info("123456", refresh=True) is None
    assert calls == []
    monkeypatch.setenv("TELEGRAM_ENABLED", "true")
    telegram.send("hi", chat_id="1")
    assert len(calls) == 1


# --- P2
def test_card_reasons_are_plain_and_not_repeated():
    out = card.plain(["P(up) 0.51 sits in the coin-flip band (0.40–0.60) — no edge",
                      "coin flip (P(up) 0.51 inside 0.40–0.60)",
                      "move 0.14% < 0.15% cost floor"])
    assert out == ["The forecast is too close to 50/50",
                   "The expected move is too small to cover the costs"]


def test_health_is_not_ok_when_the_model_is_listed_but_cannot_answer(monkeypatch):
    import io, urllib.error
    from predict import app, llm
    monkeypatch.setattr(llm, "LAST_CHAT", {"ok": None, "error": None, "at": None})
    monkeypatch.setattr(llm, "detect_model", lambda: "m")
    monkeypatch.setattr(llm, "probe_model", lambda timeout=8: "m")
    monkeypatch.setattr(atomicio, "corruption_report", lambda: [])
    def full(*a, **k):
        raise urllib.error.HTTPError("u", 507, "x", {}, io.BytesIO(b"too large"))
    monkeypatch.setattr(llm.urllib.request, "urlopen", full)
    with pytest.raises(llm.ModelError, match="memory"):
        llm.chat("s", "u")
    r = app.health()
    assert r.status_code == 503 and b"memory" in r.body


def test_after_the_close_the_card_points_to_the_next_session(monkeypatch):
    from predict import data
    monkeypatch.setattr(ticket, "build", lambda *a, **k: {"spot": 741.4, "direction": {}, "reasons": []})
    monkeypatch.setattr(session, "board", lambda *a: {})
    c = card.build("^XSP", "day", datetime(2026, 12, 28, 16, 30, tzinfo=ET))
    assert c["verdict"] == "CLOSED" and c["day_label"] == "Tuesday's close"
    assert "Tuesday at 9:45 AM ET" in c["next_forecast"]
