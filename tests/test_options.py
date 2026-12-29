"""Options signal layer tests: CALL/PUT/SKIP verdicts, the BSM premium math,
the paper-position open/grade cycle, and the settings float whitelist."""
import json
from datetime import datetime, timedelta

import pytest

from predict import options, scoring, settings


@pytest.fixture(autouse=True)
def _no_network_rv(monkeypatch):
    """The 🎯 message's pre-trade vol line reads the 1-min tape; tests must not
    hit the network for it. RV presence is pinned in test_quality_bridge."""
    from predict import quality
    monkeypatch.setattr(quality, "realized_vol_pct", lambda s: (None, None))


@pytest.fixture
def settings_file(tmp_path, monkeypatch):
    p = tmp_path / "settings.json"
    monkeypatch.setattr(settings, "SETTINGS_FILE", p)
    return p


@pytest.fixture
def paper_file(tmp_path, monkeypatch):
    p = tmp_path / "paper_positions.json"
    monkeypatch.setattr(options, "PAPER_FILE", p)
    return p


def _rec(prob=0.62, spot=735.0, sigma=0.30, vix1d=15.0, burst=False,
         tmin=None, created="2026-12-24T10:00:00",
         target=None, burst_class=None,
         count=8, sources=5, day=False):
    """A prediction record. `day=False` (default) is a 30-minute slot; `day=True`
    is the session's daily call, which is the only kind options.maybe_open will
    trade. 2026-12-24 is a THURSDAY HALF DAY — the bell is 13:00 ET — so a day
    record from 10:00 has 180 trading minutes ahead, over
    features.DAY_TICKET_MINUTES. Writing 16:00 here would have produced a
    record no predicate accepts and every trading test would pass vacuously.

    An explicit target/tmin still wins over the day default, so a test can ask
    for a day record aimed at a far-future target and keep the day shape —
    which is what the hold/flip-guard test needs to hold a position open."""
    if target is None:
        target = "2026-12-24T13:00:00-05:00" if day else "2026-12-24T10:30:00-05:00"
    if tmin is None:
        tmin = 180 if day else 30
    rec = {
        "symbol": "^XSP",
        "created_at": created,
        "horizon": {"label": ("today's close (13:00 ET)" if day else "in 30 min"),
                    "target_et": target,
                    "trading_minutes_ahead": tmin},
        "snapshot_at_analysis": {"spot": spot, "sigma_pct": sigma},
        "prediction": {"point_prediction": round(spot * 1.001, 2),
                       "direction": "up", "prob_up": prob,
                       "range_85": [round(spot * 0.997, 2), round(spot * 1.003, 2)]},
        "features": {"vol_proxies": {"^VIX1D": vix1d, "^TNX": 4.3}},
        "news_velocity": {"burst": burst, "verdict": "burst" if burst else "calm",
                          "count_window": count, "burst_window_min": 60,
                          "burst_sources": sources},
    }
    if burst_class is not None:
        rec["prediction"]["news_burst_class"] = burst_class
    return rec


def _day(**kw):
    """A record that IS the day — the only kind options.maybe_open will trade.
    Verdict tests keep the 30-minute default, because the premium tenor and the
    slot semantics they assert on are the slot's."""
    r = _rec(day=True, **kw)
    return _quoted(r)


def _quoted(r):
    """Give the record a live quote at its model value. Paper trades need a
    real ask, so a record without one can no longer open a position."""
    snap = r["snapshot_at_analysis"]
    k, m = round(snap["spot"]), r["horizon"]["trading_minutes_ahead"]
    rows = []
    for side in ("call", "put"):
        # a little under model value, so the cost check passes
        px = round(options.est_premium(snap["spot"], snap["sigma_pct"], m, side) * .85, 2)
        rows.append({"side": side, "strike": float(k), "bid": round(px - .01, 2),
                     "ask": px, "volume": 10})
    r["chain_slice"] = {"expiry": r["horizon"]["target_et"][:10],
                        "source": "test", "rows": rows}
    return r


# ---------------------------------------------------------------- verdicts

def test_evaluate_call(settings_file):
    sig = options.evaluate(_rec(prob=0.62))
    assert sig["action"] == "CALL" and sig["side"] == "CALL"
    assert sig["premium"] > 0 and sig["strike"] == 735


def test_evaluate_put(settings_file):
    sig = options.evaluate(_rec(prob=0.35))
    assert sig["action"] == "PUT" and sig["side"] == "PUT"


def test_evaluate_skip_coinflip(settings_file):
    sig = options.evaluate(_rec(prob=0.50))
    assert sig["action"] == "SKIP"
    assert any("coin flip" in r for r in sig["reasons"])


def test_coinflip_lean_follows_prob(settings_file):
    """Inside the coin-flip band the stored lean must mean something: follow
    P(up), never the "call" default — a 0.45 labeled "lean CALL" contradicts
    the message's own coin-flip reason. (Refinement 1: the lean lives in the
    DATA for the scored counterfactual, but is never PRINTED as a lean — a
    side that flips within minutes is noise inviting an override.)"""
    assert options.evaluate(_rec(prob=0.45))["side"] == "PUT"
    assert options.evaluate(_rec(prob=0.55))["side"] == "CALL"
    assert options.evaluate(_rec(prob=0.62))["side"] == "CALL"
    assert options.evaluate(_rec(prob=0.35))["side"] == "PUT"
    # the message shows the PRICE OF OVERRIDING instead of a lean side
    line = options.verdict_line(_rec(prob=0.45))
    assert "lean" not in line.lower()
    assert "overriding" in line and "no live ask" in line


def test_evaluate_skip_small_move(settings_file):
    sig = options.evaluate(_rec(prob=0.70, sigma=0.05))
    assert sig["action"] == "SKIP"
    assert any("cost floor" in r for r in sig["reasons"])


def test_evaluate_skip_iv_spike(settings_file):
    sig = options.evaluate(_rec(prob=0.70, vix1d=40))
    assert sig["action"] == "SKIP"
    assert any("IV spike" in r for r in sig["reasons"])


def test_evaluate_skip_news_burst(settings_file):
    """An UNCLASSIFIED burst blocks. The gate fails closed by default: absent a
    composition read there is nothing to waive on, and a gate that opens on
    missing data is not a gate."""
    sig = options.evaluate(_rec(prob=0.70, burst=True))
    assert sig["action"] == "SKIP"
    assert any("burst" in r for r in sig["reasons"])
    assert any("unverified" in r for r in sig["reasons"])
    assert sig["waived"] == []


def test_burst_low_information_is_released(settings_file):
    """The digest read the headlines and called them columns and op-eds: there
    is no event, so there is no IV to crush, and the IV-crush gate stands down.
    The detector still fired, so the release is disclosed rather than silent."""
    sig = options.evaluate(_rec(prob=0.70, burst=True,
                                burst_class="low_information"))
    assert sig["action"] == "CALL"
    assert sig["reasons"] == [] or not any("burst" in r for r in sig["reasons"])
    assert len(sig["waived"]) == 1
    w = sig["waived"][0]
    assert "WAIVED" in w and "LOW-information" in w
    # the count and the source breadth travel with it — a waiver with no
    # numbers behind it is not auditable
    assert "8/60min" in w and "5 sources" in w


def test_low_information_release_can_be_switched_off(settings_file):
    settings.save({"options": {"burst_release_low_information": False}})
    sig = options.evaluate(_rec(prob=0.70, burst=True,
                                burst_class="low_information"))
    assert sig["action"] == "SKIP"
    assert any("switched off in settings" in r for r in sig["reasons"])
    assert sig["waived"] == []


def test_burst_informational_event_still_blocks(settings_file):
    """Earnings, CPI, a real release: this is the IV-inflate-then-crush entry
    the gate exists for. The setting that releases columns must not release
    this, in any configuration."""
    for off in (False, True):
        settings.save({"options": {"burst_release_low_information": off}})
        sig = options.evaluate(_rec(prob=0.70, burst=True,
                                    burst_class="informational"))
        assert sig["action"] == "SKIP", off
        assert any("informational event" in r and "gate holds" in r
                   for r in sig["reasons"]), off
        assert sig["waived"] == [], off


def test_a_waiver_never_decides_the_verdict(settings_file):
    """The release removes ONE gate. It cannot manufacture a trade: the coin
    flip still binds, and the waiver is still shown so the SKIP does not read
    as though the news detector never ran."""
    sig = options.evaluate(_rec(prob=0.50, burst=True,
                                burst_class="low_information"))
    assert sig["action"] == "SKIP"
    assert any("coin flip" in r for r in sig["reasons"])
    assert len(sig["waived"]) == 1
    line = options.verdict_line(_rec(prob=0.50, burst=True,
                                     burst_class="low_information"))
    assert "gate ✗ coin flip" in line
    assert "gate ~" in line and "WAIVED" in line


def test_waiver_is_disclosed_on_a_trade(settings_file):
    """A waived gate on a CALL is a risk the verdict is carrying. It goes out
    with the verdict — the same disclosure family as the ungated-calendar
    notice — because a waiver the trader cannot see is indistinguishable from
    a gate that never ran."""
    rec = _rec(prob=0.70, burst=True, burst_class="low_information")
    line = options.verdict_line(rec)
    assert "📈" in line and "CALL" in line
    assert "gate ~" in line and "WAIVED" in line
    # and the unwaived control carries no such line
    assert "gate ~" not in options.verdict_line(_rec(prob=0.70))


def test_burst_release_is_a_writable_setting(settings_file):
    """The default is on, and the trader can turn it off from the Settings
    page — a default the UI cannot reach is a default nobody chose."""
    assert settings.WRITABLE["options"]["burst_release_low_information"] is bool
    assert settings.load()["options"]["burst_release_low_information"] is True
    settings.save({"options": {"burst_release_low_information": False}})
    assert settings.load()["options"]["burst_release_low_information"] is False


def test_evaluate_disabled(settings_file):
    settings.save({"options": {"enabled": False}})
    assert options.evaluate(_rec(prob=0.70)) is None
    assert options.enabled() is False


def test_verdict_line_formats(settings_file):
    call = options.verdict_line(_rec(prob=0.62))
    assert "CALL" in call and "~$" in call
    skip = options.verdict_line(_rec(prob=0.50))
    assert "SKIP" in skip and "coin flip" in skip
    settings.save({"options": {"enabled": False}})
    assert options.verdict_line(_rec()) == ""


# ---------------------------------------------------------------- exit plan

def test_evaluate_exit_levels_call(settings_file):
    sig = options.evaluate(_rec(prob=0.62, spot=735.0, sigma=0.30))
    # take-profit = 1 sigma favorable (735 * 0.30% = 2.205 pts)
    assert sig["exit_target"] == pytest.approx(737.21, abs=0.01)
    # stop = 0.4 sigma adverse (~88% of premium at delta 0.5)
    assert sig["exit_stop"] == pytest.approx(734.12, abs=0.01)
    assert sig["exit_stop"] < 735.0 < sig["exit_target"]


def test_evaluate_exit_levels_put(settings_file):
    sig = options.evaluate(_rec(prob=0.35, spot=735.0, sigma=0.30))
    assert sig["exit_target"] == pytest.approx(732.79, abs=0.01)  # below spot
    assert sig["exit_stop"] == pytest.approx(735.88, abs=0.01)    # above spot
    assert sig["exit_stop"] > 735.0 > sig["exit_target"]


def test_verdict_line_has_exit_plan(settings_file):
    line = options.verdict_line(_rec(prob=0.62))
    assert "take-profit" in line and "cut" in line


def test_maybe_open_stores_exit_plan(settings_file, paper_file):
    pos = options.maybe_open(_day(prob=0.62))
    assert pos and pos["exit_target"] and pos["exit_stop"]
    # 180, not 30: the exit plan is priced off the DAILY call's tenor, which is
    # the whole session left, not a slot. This is what a position held to the
    # bell actually has to work with.
    assert pos["sigma_pct"] == 0.30 and pos["minutes_ahead"] == 180


def _open_call(monkeypatch, exit_price, method="direct feed"):
    """Open a CALL paper position and stub the live-price feed."""
    options.maybe_open(_day(prob=0.62))
    monkeypatch.setattr(scoring, "actual_price_at",
                        lambda sym, target: (exit_price, method))
    return datetime(2026, 12, 24, 10, 15, tzinfo=options.ET)  # 15m before target


def test_check_exits_take_profit(settings_file, paper_file, monkeypatch):
    now = _open_call(monkeypatch, 737.5)  # >= TP 737.21
    closed = options.check_exits(now)
    assert len(closed) == 1
    c = closed[0]
    assert c["status"] == "closed" and c["exit_reason"] == "TAKE_PROFIT"
    assert c["actual"] == 737.5 and c["mark"] > 0
    assert c["ret_pct"] > 50  # 1-sigma favorable move, friction only


def test_check_exits_stopped(settings_file, paper_file, monkeypatch):
    now = _open_call(monkeypatch, 734.0)  # <= stop 734.12
    closed = options.check_exits(now)
    assert len(closed) == 1
    c = closed[0]
    assert c["exit_reason"] == "STOPPED"
    assert c["mark"] < c["premium"]      # thesis gone: worth far less
    assert c["ret_pct"] < -40       # no flat 20% friction on top of the ask any more


def test_check_exits_holds_between_levels(settings_file, paper_file, monkeypatch):
    now = _open_call(monkeypatch, 735.5)  # between stop and TP
    assert options.check_exits(now) == []
    assert options.stats()["open"] == 1


def test_check_exits_rejects_stale_print(settings_file, paper_file, monkeypatch):
    # price above TP but the feed is a stale last-resort print -> do not act
    now = _open_call(monkeypatch, 738.0, method="latest available (approximate)")
    assert options.check_exits(now) == []
    assert options.stats()["open"] == 1


# ------------------------------------------------- position-aware guards
# (the Dec-23 flip-flop: CALL 12:14 -> PUT 12:36 -> CALL 12:37 on a tape
#  that only ever went up. P(up) wobbled 0.62 -> 0.40(low conf) -> 0.70 on
#  identical information — noise must not reverse a live bet.)

_FAR = "2099-01-02T16:00:00-05:00"  # time-proof: position never "matured"


def _call_pos(created="2026-12-23T12:14:36"):
    return {"symbol": "^XSP", "side": "CALL", "status": "open",
            "created_at": created, "target_et": _FAR}


def test_flip_guard_blocks_borderline_reversal(settings_file):
    # the exact 12:36 case: P(up) 0.40 sits ON the PUT threshold while a
    # CALL is open — reversal needs 0.40 - 0.10 = 0.30
    sig = options.evaluate(_rec(prob=0.40), open_pos=_call_pos())
    assert sig["action"] == "SKIP"
    assert any("flip guard" in r and "0.30" in r for r in sig["reasons"])


def test_flip_guard_allows_decisive_reversal(settings_file):
    sig = options.evaluate(_rec(prob=0.25), open_pos=_call_pos())
    assert sig["action"] == "PUT" and not sig.get("hold_since")


def test_flip_guard_call_reversal_needs_margin(settings_file):
    put_pos = {"symbol": "^XSP", "side": "PUT", "status": "open",
               "created_at": "2026-12-23T12:00:00", "target_et": _FAR}
    weak = options.evaluate(_rec(prob=0.65), open_pos=put_pos)
    assert weak["action"] == "SKIP"       # needs >= 0.60 + 0.10 = 0.70
    strong = options.evaluate(_rec(prob=0.75), open_pos=put_pos)
    assert strong["action"] == "CALL"


def test_same_direction_is_hold(settings_file):
    sig = options.evaluate(_rec(prob=0.70), open_pos=_call_pos())
    assert sig["action"] == "CALL" and sig["hold_since"] == "12:14"
    assert "hold" in options.verdict_line(
        {**_rec(prob=0.70), "options_signal": sig})


def test_maybe_open_no_duplicate_and_no_borderline_flip(settings_file,
                                                        paper_file):
    # open CALL on disk (far-future target so it stays "open" for the test)
    first = options.maybe_open(_day(prob=0.62, created="2026-12-23T12:14:36",
                                    target=_FAR))
    assert first and options.stats()["open"] == 1
    # same-direction repeat -> hold, no second position
    assert options.maybe_open(_day(prob=0.70, created="2026-12-23T12:37:46",
                                   target=_FAR)) is None
    # borderline opposite -> flip guard, no position
    assert options.maybe_open(_day(prob=0.40, created="2026-12-23T12:36:52",
                                   target=_FAR)) is None
    assert options.stats()["open"] == 1
    # decisive opposite -> reversal allowed
    assert options.maybe_open(_day(prob=0.25, created="2026-12-23T13:00:00",
                                   target=_FAR)) is not None
    assert options.stats()["open"] == 2


def test_open_position_ignores_matured(settings_file, paper_file):
    # a position past its target must not veto new signals (late grade)
    options.maybe_open(_day(prob=0.62, created="2026-12-23T12:14:36",
                            target="2026-12-23T16:00:00-05:00"))
    assert options._open_position("^XSP") is None


def test_fmt_prediction_shows_expected_move(settings_file):
    """The options-relevant number (1-sigma move, % AND points) must be in
    the 🎯 message — the 85% band alone is a containment bound, not a
    tradeable range."""
    from predict import telegram
    msg = telegram.fmt_prediction(_rec(prob=0.62))
    # spot 735.0, sigma 0.30% -> corridor [732.8, 737.2] ±2.2 pts
    assert "1σ" in msg and "±2.2" in msg and "tradeable" in msg
    # direction promoted to its own line with the prob
    assert "UP" in msg and "P(up)" in msg


def test_a_record_with_no_prediction_is_not_pushed_as_a_prediction(settings_file):
    """2026-12-25 12:28 ET the pipeline stored and pushed a record whose
    prediction had failed to parse. fmt_prediction rendered it as "→ —",
    "point None" and a 1σ corridor of ±0.0 pts — a message shaped exactly like
    a verdict carrying none of one, and it reached the chat (message 53).
    An unparseable prediction must say so, not dress it up."""
    from predict import telegram
    rec = _rec(prob=0.62)
    rec["prediction"] = None
    rec["validation_flags"] = ["prediction JSON missing or unparseable"]
    rec["report_markdown"] = "## Snapshot\nthe tape is stale ..."
    msg = telegram.fmt_prediction(rec)

    assert "NO PREDICTION" in msg
    assert "prediction JSON missing or unparseable" in msg
    # the shape of a verdict must be gone
    assert "None" not in msg
    assert "1σ" not in msg
    assert "tradeable" not in msg
    # and the trader is told where the surviving prose went
    assert "dashboard" in msg


def test_tradeable_tag_follows_verdict(settings_file):
    """The 1σ corridor is a bound, not advice: the tag must follow the verdict,
    or SKIP sits under its own contradiction (observed in the field)."""
    from predict import telegram
    assert "← tradeable" in telegram.fmt_prediction(_rec(prob=0.62), stats={})
    assert "tradeable" not in telegram.fmt_prediction(_rec(prob=0.50), stats={})


def test_verdict_line_theta_and_cost_dollars(settings_file):
    """Options-legibility: theta burn in $/ct/hr (the 30-min tenor killer),
    cost in dollars not an abstract percent, and the model-prem caveat."""
    line = options.verdict_line(_rec(prob=0.62))
    assert "θ" in line and "$/ct/hr" in line
    assert "cost ~$" in line and "model — verify bid/ask" in line


def test_the_message_carries_the_action_and_no_analyst_dump(settings_file):
    """The trader's paste of the 13:56 run had fifteen lines between "what should
    I do" and the answer. The annualized-vol read, the 85%/max bands and the
    session board changed no action on any line of it, so they are cut rather
    than pushed down: a line in a Telegram alert is a line read.

    What must SURVIVE the cut is the one thing the ticket cannot be read
    without — the 1σ corridor its exit levels are quoted against."""
    from predict import telegram
    msg = telegram.fmt_prediction(_rec(prob=0.62, sigma=0.30), stats={})
    assert "vol (ann)" not in msg, msg
    assert "85%:" not in msg and "max:" not in msg, msg
    assert "📋" not in msg, msg
    assert "1σ" in msg and "±2.2" in msg  # still there: the exit levels need it


def test_the_action_is_the_first_line(settings_file):
    """Line one answers "should I trade this?", before the symbol, the clock and
    the calibration. The reply was a data dump that made the trader read the
    whole message to find the verdict on line three."""
    from predict import telegram
    call = telegram.fmt_prediction(_rec(prob=0.62), stats={}).splitlines()
    assert call[0].startswith("📈") and "TRADE CALL" in call[0] and "^XSP" in call[0]
    put = telegram.fmt_prediction(_rec(prob=0.35), stats={}).splitlines()
    assert put[0].startswith("📉") and "TRADE PUT" in put[0]
    skip = telegram.fmt_prediction(_rec(prob=0.50), stats={}).splitlines()
    assert skip[0].startswith("⏸") and "DO NOTHING" in skip[0]
    # the symbol/clock header is demoted to line two, not deleted
    assert "in 30 min" in skip[1] and "→ 10:30 ET" in skip[1]


def test_a_skip_does_not_say_no_trade_twice(settings_file):
    """The action line says "DO NOTHING"; the ticket's own "NO TRADE · SKIP"
    headline used to repeat it four lines later. The gates and the price of
    overriding are the part of a SKIP worth printing."""
    from predict import telegram
    msg = telegram.fmt_prediction(_rec(prob=0.50), stats={})
    assert msg.count("NO TRADE") == 0 and "DO NOTHING" in msg
    assert "gate ✗" in msg  # the reason survives the headline
    # and the gates are not then explained a second time: "why:" carried the same
    # news burst the gate line above it already named
    assert "why:" not in msg


def test_direction_and_ticket_come_before_the_context(settings_file):
    """Which way, then the contract, then the exit — all of it above the analyst
    context (the point forecast), which is where the direction read used to sit
    relative to the corridor it was justified by."""
    from predict import telegram
    lines = telegram.fmt_prediction(_rec(prob=0.62), stats={}).splitlines()
    idx = {k: next(i for i, l in enumerate(lines) if k in l)
           for k in ("P(up)", "@735", "take-profit", "point ")}
    assert idx["P(up)"] < idx["@735"] < idx["take-profit"] < idx["point "]


def test_the_ticket_answers_the_bid_before_the_exit(settings_file, monkeypatch):
    """The trader asks "what number do I bid" before "when do I sell". On a real
    chain the ticket printed them the other way round."""
    from predict import telegram
    rec = _rec(prob=0.62)
    rec["options_signal"] = {
        "action": "CALL", "side": "CALL", "strike": 735, "spot": 735.0,
        "premium": 2.10, "premium_x100": 210, "cost_pct": 20.0,
        "est_move_pct": 0.30, "minutes_ahead": 30,
        "chain": {"bid_x100": 200, "ask_x100": 220, "mid_x100": 210,
                  "spread_pct": 9.5, "expiry": "2026-12-24"},
        "bid_line": "limit $2.10 (mid)",
        "exit_target": 737.21, "exit_stop": 734.12,
        "reasons": [], "waived": [],
    }
    lines = telegram.fmt_prediction(rec, stats={}).splitlines()
    idx = {k: next(i for i, l in enumerate(lines) if k in l)
           for k in ("bid:", "take-profit")}
    assert idx["bid:"] < idx["take-profit"], lines


def test_a_news_burst_is_named_once(settings_file):
    """The 12:01 run named the same burst twice — once as the ticket's waived
    gate ("news burst 19/60min · 14 sources") and again under why:. A gate that
    fired and was let go already tells the reader the news fired."""
    from predict import telegram
    rec = _rec(prob=0.62, burst=True)
    # the field wording, not a placeholder: the waived gate and the news verdict
    # have to share a token for the duplication to be measurable
    rec["news_velocity"]["verdict"] = "BURST: 19 headlines in 60 min across 14 sources"
    rec["options_signal"] = {
        "action": "CALL", "side": "CALL", "strike": 735, "spot": 735.0,
        "premium": 2.10, "premium_x100": 210, "cost_pct": 20.0,
        "est_move_pct": 0.30, "minutes_ahead": 30,
        "exit_target": 737.21, "exit_stop": 734.12,
        "reasons": [], "waived": ["news burst 19/60min · 14 sources"],
    }
    msg = telegram.fmt_prediction(rec, stats={})
    assert msg.count("14 sources") == 1, msg
    # the rest of why: survives — the futures anchor is not in any gate
    rec["signals"] = {"futures_anchor": "ES futures +0.101%"}
    assert "futures +0.101%" in telegram.fmt_prediction(rec, stats={})


def test_a_record_with_no_verdict_still_says_it_is_not_a_trade(settings_file,
                                                              monkeypatch):
    """`fmt_prediction` catches everything around options.evaluate and carries on
    with sig=None, so there is a path where the message has a direction and no
    verdict at all. It must say so on line one — the alternative is a message
    that reads like a trade recommendation and is not one."""
    from predict import options, telegram

    def boom(*a, **k):
        raise RuntimeError("chain fetch died")

    monkeypatch.setattr(options, "evaluate", boom)
    monkeypatch.setattr(options, "_open_position", lambda s: None)
    lines = telegram.fmt_prediction(_rec(prob=0.62), stats={}).splitlines()
    assert lines[0].startswith("❓") and "NO VERDICT" in lines[0]
    assert "no options trade" in lines[0], lines[0]
    # the direction still goes out — the read survived even if the gate did not
    assert "P(up)" in telegram.fmt_prediction(_rec(prob=0.62), stats={})


def test_the_action_line_does_not_repeat_the_contract(settings_file):
    """Line 0 says TRADE CALL; line 3 names the contract. A strike on both reads
    as two different recommendations for the same trade."""
    from predict import telegram
    first = telegram.fmt_prediction(_rec(prob=0.62), stats={}).splitlines()[0]
    assert "@" not in first and "735" not in first, first


def test_the_record_line_does_not_repeat_the_calibration_warning(settings_file):
    """`record: … skill -2% vs naive` restated the warning above it figure for
    figure. One of the two, never both."""
    from predict import telegram
    losing = telegram.fmt_prediction(_rec(prob=0.62),
                                     stats={"n": 35, "skill_vs_naive": -0.02})
    assert "below naive" in losing and "record:" not in losing
    good = telegram.fmt_prediction(_rec(prob=0.62),
                                   stats={"n": 35, "skill_vs_naive": 0.12})
    assert "below naive" not in good and "record:" in good


def test_fmt_prediction_header_says_clock_once(settings_file):
    """Close labels already name the clock ("today's close (13:00 ET)") — the
    header must not repeat it; intraday labels get the target appended and no
    countdown (label "in 30 min" + "(in 28m)" reads as noise)."""
    from predict import telegram
    rec = _rec(prob=0.62)
    rec["horizon"]["label"] = "today's close (13:00 ET)"
    rec["horizon"]["target_et"] = "2026-12-24T13:00:00-05:00"
    # line 1, not line 0 — the action line is above it now
    head = telegram.fmt_prediction(rec, stats={}).splitlines()[1]
    assert head.count("13:00") == 1 and "—" not in head
    head2 = telegram.fmt_prediction(_rec(prob=0.62), stats={}).splitlines()[1]
    assert "in 30 min" in head2 and "→ 10:30 ET" in head2


def test_fmt_prediction_dollar_per_contract(settings_file):
    """Small-account contract: verdict line must print the exit plan in
    $/contract (points x100), CALL side positive from spot to TP."""
    from predict import telegram
    msg = telegram.fmt_prediction(_rec(prob=0.62, spot=735.0, sigma=0.30))
    # TP = 737.21 (+2.21 pts -> +$221/ct), stop 734.12 (-0.88 -> -$88/ct).
    # Was `"+$2" in msg`, which "+$221" satisfies — so the assertion passed on
    # the take-profit alone and would still pass with no stop loss printed at
    # all. Check the stop's own number. Note the message uses U+2212, not "-".
    assert "+$221/ct" in msg and "\u2212$88/ct" in msg and "/ct" in msg
    assert "take-profit" in msg and "cut" in msg


# ---------------------------------------------------------------- premium math

def test_bsm_atm_identity_and_parity():
    # ATM identity: premium ~ 0.4 x S x sigma_period for short horizons
    spot, sigma_pct, tmin = 735.0, 0.30, 30
    prem = options.est_premium(spot, sigma_pct, tmin, "call")
    assert abs(prem - 0.4 * spot * sigma_pct / 100) < 0.15 * prem
    # put-call parity: C - P = S - K e^{-rT}
    t_years = tmin / (390 * 252)
    sigma_annual = (sigma_pct / 100) / (t_years ** 0.5)
    c = options.bsm(spot, spot, t_years, sigma_annual, 0.043, "call")
    p = options.bsm(spot, spot, t_years, sigma_annual, 0.043, "put")
    assert abs((c - p) - (spot - spot * 2.718281828 ** (-0.043 * t_years))) < 0.01


def test_est_premium_guards():
    assert options.est_premium(0, 0.3, 30, "call") == 0.0
    assert options.est_premium(735, None, 30, "call") == 0.0
    assert options.est_premium(735, 0.3, 0, "call") == 0.0


# ---------------------------------------------------------------- paper loop

def test_paper_open_idempotent_and_grade_cycle(settings_file, paper_file,
                                               monkeypatch):
    rec = _day(prob=0.65)
    pos = options.maybe_open(rec, "predictions/x.json")
    assert pos and pos["status"] == "open" and pos["side"] == "CALL"
    # same prediction again -> no duplicate
    assert options.maybe_open(rec, "predictions/x.json") is None
    # SKIP verdicts never open
    assert options.maybe_open(_day(prob=0.50), "predictions/y.json") is None

    # grade when the target passes: fake actuals
    monkeypatch.setattr(scoring, "actual_price_at",
                        lambda sym, tgt: (737.5, "test"))
    future = datetime.fromisoformat(rec["horizon"]["target_et"]) + timedelta(minutes=1)
    closed = options.grade_open(now=future)
    assert len(closed) == 1
    c = closed[0]
    assert c["status"] == "closed" and c["actual"] == 737.5
    # settle = 737.5 - 735 = 2.5; cost = prem * 1.2; pnl > 0 on this move
    assert c["settle"] == 2.5 and c["pnl"] > 0 and c["ret_pct"] > 0
    st = options.stats()
    assert st["closed"] == 1 and st["wins"] == 1 and st["win_rate"] == 1.0

    # losing side: PUT that goes the wrong way -> total premium loss
    rec2 = _day(prob=0.30, created="2026-12-24T09:45:00")
    pos2 = options.maybe_open(rec2, "predictions/z.json")
    assert pos2["side"] == "PUT"
    monkeypatch.setattr(scoring, "actual_price_at", lambda sym, tgt: (737.5, "test"))
    future2 = datetime.fromisoformat(rec2["horizon"]["target_et"]) + timedelta(minutes=1)
    closed2 = options.grade_open(now=future2)
    assert len(closed2) == 1 and closed2[0]["ret_pct"] == -100.0

    # not yet matured -> nothing closes
    monkeypatch.setattr(scoring, "actual_price_at", lambda sym, tgt: (737.5, "test"))
    early = datetime(2026, 12, 24, 9, 0, tzinfo=options.ET)
    assert options.grade_open(now=early) == []

    # actual unavailable -> position stays open for a later pass.
    # Dec 23 is a FULL day (bell 16:00), so a record aimed at the bell has both
    # matured by 16:30 and still be a day call. Dec 24's bell is 13:00, which is
    # why the slot-shaped target this used to pass (12:30) is not one.
    options.maybe_open(_day(prob=0.65, created="2026-12-23T09:45:00",
                            target="2026-12-23T16:00:00-05:00", tmin=375),
                       "predictions/w.json")
    monkeypatch.setattr(scoring, "actual_price_at", lambda sym, tgt: (None, "no bar"))
    future3 = datetime.fromisoformat("2026-12-23T16:30:00-05:00")
    assert options.grade_open(now=future3) == []
    assert options.stats()["open"] >= 1


def test_paper_reset(settings_file, paper_file):
    options.maybe_open(_day(prob=0.65), "predictions/x.json")
    assert options.stats()["open"] == 1
    options.reset_paper()
    assert options.stats()["open"] == 0


# ---------------------------------------------------------------- settings floats

def test_options_float_whitelist(settings_file):
    settings.save({"options": {"min_move_pct": 0.2, "call_min_prob": 1,
                               "enabled": False, "bogus": 1}})
    st = settings.load()
    assert st["options"]["min_move_pct"] == 0.2
    assert st["options"]["call_min_prob"] == 1.0  # int coerced to float
    assert st["options"]["enabled"] is False
    assert "bogus" not in st["options"]
    # wrong types ignored
    settings.save({"options": {"min_move_pct": "abc", "enabled": 1.5}})
    st2 = settings.load()
    assert st2["options"]["min_move_pct"] == 0.2  # unchanged
    assert st2["options"]["enabled"] is False     # 1.5 is not a bool -> ignored


# ------------------------------------------------- scheduled-event gate (CPI/NFP/FOMC)

def _cpi_rec(prob=0.70, created="2027-01-13T08:00:00",
             target="2027-01-13T08:30:00-05:00"):
    """A confident CALL sitting inside the CPI IV window."""
    return _rec(prob=prob, created=created, target=target, tmin=30)


def test_evaluate_skip_scheduled_event(settings_file):
    sig = options.evaluate(_cpi_rec())
    assert sig["action"] == "SKIP"
    assert any("scheduled CPI" in r for r in sig["reasons"])
    assert sig["event"] and sig["event"]["kind"] == "data"


def test_evaluate_same_side_hold_survives_event_window(settings_file):
    # a position already on keeps being managed — the gate blocks NEW risk
    open_pos = {"side": "CALL", "created_at": "2027-01-13T07:30:00"}
    sig = options.evaluate(_cpi_rec(), open_pos=open_pos)
    assert sig["action"] == "CALL"
    assert sig["hold_since"] == "07:30"


def test_evaluate_flip_blocked_inside_event_window(settings_file):
    # reversal = new entry: even a decisive read cannot open it into the print
    open_pos = {"side": "PUT", "created_at": "2027-01-13T07:00:00"}
    sig = options.evaluate(_cpi_rec(prob=0.85), open_pos=open_pos)
    assert sig["action"] == "SKIP"
    assert any("scheduled CPI" in r for r in sig["reasons"])


def test_evaluate_clear_horizon_unaffected(settings_file):
    sig = options.evaluate(_rec())  # default 10:00 -> 10:30, no event
    assert sig["action"] == "CALL"
    assert sig["event"] is None


# ------------------------------------------------------- settlement honesty
#
# The paper log is the evidence base that gates real money, so a settlement
# computed from a MISSING field is worse than no settlement: it reads as a
# real loss and drags avg_ret_pct down with data the system never had.

def _ledger(settings_file, paper_file, positions):
    paper_file.write_text(json.dumps({"positions": positions}))
    return paper_file


def test_grade_skips_position_with_no_entry_spot(settings_file, paper_file,
                                                 monkeypatch):
    """No entry spot means nothing to grade against. The old code defaulted
    the move to 0.0, called it a miss, and booked a clean -100%."""
    _ledger(settings_file, paper_file, [{
        "symbol": "^XSP", "side": "CALL", "premium": 2.0, "cost_pct": 20.0,
        "spot": None, "target_et": "2026-12-24T10:30:00-05:00",
        "created_at": "c1", "status": "open",
    }])
    monkeypatch.setattr(scoring, "actual_price_at", lambda s, t: (740.0, "test"))
    assert options.grade_open(
        now=datetime.fromisoformat("2026-12-24T11:00:00-05:00")) == []
    assert options.stats()["open"] == 1        # left open, not settled at a loss
    assert options.stats()["closed"] == 0


def test_grade_skips_position_with_no_premium(settings_file, paper_file,
                                              monkeypatch):
    _ledger(settings_file, paper_file, [{
        "symbol": "^XSP", "side": "CALL", "premium": 0, "cost_pct": 20.0,
        "spot": 735.0, "target_et": "2026-12-24T10:30:00-05:00",
        "created_at": "c1", "status": "open",
    }])
    monkeypatch.setattr(scoring, "actual_price_at", lambda s, t: (740.0, "test"))
    assert options.grade_open(
        now=datetime.fromisoformat("2026-12-24T11:00:00-05:00")) == []


def test_grade_records_the_price_method(settings_file, paper_file, monkeypatch):
    """An approximate print must be labelled, so the UI cannot render a
    stale-price settlement as a clean settled win."""
    _ledger(settings_file, paper_file, [{
        "symbol": "^XSP", "side": "CALL", "premium": 1.0, "cost_pct": 20.0,
        "spot": 735.0, "target_et": "2026-12-24T10:30:00-05:00",
        "created_at": "c1", "status": "open",
    }])
    monkeypatch.setattr(
        scoring, "actual_price_at",
        lambda s, t: (740.0, "latest available (approximate, 90 min from target)"))
    closed = options.grade_open(
        now=datetime.fromisoformat("2026-12-24T11:00:00-05:00"))
    assert closed[0]["actual_method"].startswith("latest available")


def test_grade_does_not_resettle_a_closed_position(settings_file, paper_file,
                                                   monkeypatch):
    """The app thread and score_pass.py settle the same matured position; the
    second pass must find it closed, not book the same P&L twice."""
    _ledger(settings_file, paper_file, [{
        "symbol": "^XSP", "side": "CALL", "premium": 1.0, "cost_pct": 20.0,
        "spot": 735.0, "target_et": "2026-12-24T10:30:00-05:00",
        "created_at": "c1", "status": "closed", "ret_pct": 5.0, "pnl": 1.2,
    }])
    monkeypatch.setattr(scoring, "actual_price_at", lambda s, t: (740.0, "test"))
    assert options.grade_open(
        now=datetime.fromisoformat("2026-12-24T11:00:00-05:00")) == []
    assert options.stats()["closed"] == 1      # the original, counted once


def test_check_exits_skips_position_with_no_sigma(settings_file, paper_file,
                                                  monkeypatch):
    """Without the entry sigma there is no defensible mark. Leaving mark at 0
    booked a fabricated -100% on every position opened before that field."""
    _ledger(settings_file, paper_file, [{
        "symbol": "^XSP", "side": "CALL", "premium": 2.0, "cost_pct": 20.0,
        "spot": 735.0, "strike": 735, "sigma_pct": None, "minutes_ahead": 30,
        "exit_target": 737.2, "exit_stop": 734.1,
        "target_et": "2026-12-24T16:00:00-05:00", "created_at": "c1",
        "status": "open",
    }])
    monkeypatch.setattr(scoring, "actual_price_at", lambda s, t: (738.0, "test"))
    closed = options.check_exits(
        now=datetime.fromisoformat("2026-12-24T11:00:00-05:00"))
    assert closed == []
    assert options.stats()["open"] == 1


def test_check_exits_put_side_marks_and_pays(settings_file, paper_file,
                                             monkeypatch):
    """The PUT exit path: spot falls to the take-profit, the position closes
    at a BSM mark, and the return is positive. (No test covered a PUT exit.)"""
    _ledger(settings_file, paper_file, [{
        "symbol": "^XSP", "side": "PUT", "premium": 2.0, "cost_pct": 20.0,
        "spot": 735.0, "strike": 735, "sigma_pct": 0.30, "minutes_ahead": 30,
        "exit_target": 732.8, "exit_stop": 735.9,
        "target_et": "2026-12-24T16:00:00-05:00", "created_at": "c1",
        "status": "open",
    }])
    monkeypatch.setattr(scoring, "actual_price_at", lambda s, t: (732.0, "test"))
    closed = options.check_exits(
        now=datetime.fromisoformat("2026-12-24T11:00:00-05:00"))
    assert len(closed) == 1
    c = closed[0]
    assert c["exit_reason"] == "TAKE_PROFIT"
    assert c["mark"] > 0 and c["ret_pct"] > 0


def test_open_stores_the_chain_premium_not_the_model_one(settings_file,
                                                         paper_file,
                                                         monkeypatch):
    """The model premium prices a 30-minute tenor no chain sells — roughly 7x
    below the real contract. Settling on it graded real money at risk against
    a notional, so avg_ret_pct measured nothing. The ASK is the basis: that is
    what a buyer pays."""
    # sigma wide enough that the 1-sigma gain clears the real contract's cost,
    # so the verdict is not SKIP and a position is actually opened
    rec = _day(prob=0.65, sigma=1.20)
    rec["chain_slice"] = {"expiry": "2026-12-28", "source": "yahoo",
                          "rows": [{"side": "call", "strike": 735.0,
                                    "bid": 2.02, "ask": 2.13, "volume": 10}]}
    assert options.evaluate(rec)["action"] == "CALL"
    pos = options.maybe_open(rec, "predictions/x.json")
    assert pos is not None
    assert pos["premium_source"] == "chain"
    assert abs(pos["premium"] - 2.13) < 1e-6       # the ask, per share
    # the tenor estimate is kept alongside for the chain-vs-model comparison,
    # but it is no longer what the position is graded against
    assert pos["model_premium"] == options.evaluate(rec)["premium"]
    assert pos["chain"]["bid_x100"] == 202
    assert pos["chain"]["mid_x100"] == 208


def test_no_position_opens_without_a_live_ask(settings_file,
                                                              paper_file):
    rec = _day(prob=0.65)
    del rec["chain_slice"]
    assert options.maybe_open(rec, "predictions/x.json") is None


def test_open_does_not_duplicate_under_concurrent_writers(settings_file,
                                                          paper_file):
    """Duplicate check and append happen in one locked transaction, so two
    processes opening the same prediction cannot both pass the check."""
    rec = _day(prob=0.65)
    assert options.maybe_open(rec, "predictions/x.json") is not None
    assert options.maybe_open(rec, "predictions/x.json") is None
    assert options.stats()["open"] == 1


def test_corrupt_ledger_is_quarantined_not_replaced(settings_file, paper_file):
    """A torn ledger must survive: the loader returns the empty default so the
    app keeps running, but the bytes are moved aside and the next save cannot
    overwrite them."""
    paper_file.write_text('{"positions": [{"symbol": "^XS')
    assert options._paper_load() == {"positions": []}
    assert list(paper_file.parent.glob("paper_positions.json.corrupt-*"))
    assert options.maybe_open(_day(prob=0.65), "predictions/x.json") is not None


# ---------------------------------------------------------------- IV solving
# _solve_iv is a bisection over [0.5%, 500%]. Bisection cannot distinguish "no
# solution" from "solution at the top of the bracket", so an unreachable target
# used to come back as 5.0 — a 500%-vol contract whose delta was then solved
# from a price the model cannot actually produce.

def test_solve_iv_returns_none_when_the_price_is_unreachable():
    """A call cannot be worth more than the index itself.

    As vol goes to infinity a call's price approaches spot, so a target above
    that is unreachable at ANY vol. Bisection walked lo up to hi and returned
    5.0 — reporting a 500%-vol contract for a quote that is simply not a
    price, and then solving a delta from it."""
    assert options._solve_iv(800.0, 700.0, 700.0, 1 / 252, 0.04, "call") is None


def test_solve_iv_bracket_actually_contains_the_test_prices():
    """The positive control for the cap above: 284% vol on a 1-day ATM call is
    inside the bracket and must still solve, not be refused."""
    px = options.bsm(700.0, 700.0, 1 / 252, 2.84, 0.04, "call")
    assert options._solve_iv(px, 700.0, 700.0, 1 / 252, 0.04, "call") \
        == pytest.approx(2.84, abs=1e-3)


def test_solve_iv_rejects_non_positive_targets():
    assert options._solve_iv(0.0, 700.0, 700.0, 1 / 252, 0.04, "call") is None
    assert options._solve_iv(-1.0, 700.0, 700.0, 1 / 252, 0.04, "call") is None


def test_solve_iv_guards_degenerate_inputs():
    for spot, strike, t in ((0.0, 700.0, 1 / 252), (700.0, 0.0, 1 / 252),
                            (700.0, 700.0, 0.0), (700.0, 700.0, -1.0)):
        assert options._solve_iv(5.0, spot, strike, t, 0.04, "call") is None


def test_solve_iv_round_trips_a_real_quote():
    """The positive control: a vol the bracket contains comes back as itself."""
    iv = 0.25
    px = options.bsm(700.0, 705.0, 1 / 252, iv, 0.04, "call")
    assert options._solve_iv(px, 700.0, 705.0, 1 / 252, 0.04, "call") \
        == pytest.approx(iv, abs=1e-4)


def test_strike_delta_refuses_an_unpriceable_row():
    """A wide or corrupt quote must yield no delta, not a 500%-vol delta."""
    chain = {"expiry": (datetime.now(options.ET) + timedelta(days=1)).strftime("%Y-%m-%d"),
             "rows": [{"side": "call", "strike": 700.0,
                       "bid": 90.0, "ask": 110.0, "iv": None}]}
    assert options.strike_delta(chain, 700.0, "call", 700.0) is None


# ---------------------------------------------------------------- scoreboard

def test_stats_survives_a_position_with_no_pnl(settings_file, paper_file):
    """One position missing the pnl key must not erase the whole scoreboard.

    Indexing p["pnl"] raised KeyError inside the try, and the except returned
    "paper state unreadable" — a perfectly good scoreboard reporting itself
    broken because one old row lacked a field."""
    paper_file.write_text(json.dumps({"positions": [
        {"symbol": "^XSP", "side": "CALL", "status": "closed",
         "ret_pct": 12.5},                       # no pnl: written earlier
        {"symbol": "^XSP", "side": "PUT", "status": "closed",
         "ret_pct": -8.0, "pnl": -120.0},
        {"symbol": "^XSP", "side": "CALL", "status": "open"},
    ]}))
    s = options.stats()
    assert s["open"] == 1
    assert s["closed"] == 1 and s["wins"] == 0
    assert s["avg_ret_pct"] == -8.0
    assert s["total_pnl"] == -120.0
    assert "unreadable" not in s["note"]


# ---------------------------------------------------------------- event calendar
# The IV-crush gate reads a hand-maintained table. "No event found" and "no
# event possible" both returned None, so a calendar that stopped at 2027-01-08
# meant the gate never fired once — and nothing distinguished that from a
# genuinely clear horizon.

def test_event_gap_is_reported_when_the_horizon_is_outside_the_calendar(settings_file):
    rec = _rec(target="2026-12-30T15:00:00-05:00")   # before the table starts
    sig = options.evaluate(rec)
    assert sig.get("event_gap")
    assert "IV-crush gate did not run" in sig["event_gap"]
    # and it is printed, not just stored
    assert "IV-crush gate did not run" in options.verdict_line(rec)


def test_no_event_gap_inside_the_calendar(settings_file):
    from predict import events
    span = events.coverage()
    assert span and span[0] <= span[1]
    mid = span[0] + "T10:00:00-05:00"
    sig = options.evaluate(_rec(created=mid, target=mid))
    assert not sig.get("event_gap")


def test_is_covered_boundaries():
    from predict import events
    first, last = events.coverage()
    assert events.is_covered(first + "T12:00:00-05:00")
    assert events.is_covered(last + "T12:00:00-05:00")
    assert not events.is_covered("2020-01-01T12:00:00-05:00")
    assert not events.is_covered("2099-01-01T12:00:00-05:00")
    assert not events.is_covered(None)
    assert not events.is_covered("not a date")


def test_blocking_event_still_fires_inside_the_calendar():
    """The positive control: the gap disclosure must not have switched the
    gate off for the dates it does cover."""
    from predict import events
    nfp = next(e for e in events.EVENTS if e[2].endswith("(NFP)"))
    y, m, d = (int(x) for x in nfp[0].split("-"))
    hit = events.blocking_event(f"{nfp[0]}T08:15:00-05:00",
                                f"{nfp[0]}T15:00:00-05:00")
    assert hit and hit["name"] == nfp[2]
    # a horizon weeks away that merely CONTAINS the event is not an entry trap
    assert events.blocking_event(f"{y - 1}-01-01T09:00:00-05:00",
                                 f"{y + 1}-01-01T09:00:00-05:00") is None


# ------------------------------------------------- only the daily call trades

def _slot_rec(**kw):
    """A 30-minute slot record with the same confidence as a day call."""
    return _rec(**kw)


def test_a_thirty_minute_call_never_opens_a_position(settings_file, paper_file):
    """THE change. Until now evaluate() ran on whatever horizon had just been
    analysed, and that was the 30-minute one, because the watchlist is set to
    "30m" and auto-refresh fires every slot. Over the 12 verdicts stored, 11
    were coin flips and the ledger sat at 0 open / 4 closed: the near-unanswerable
    question was what traded, and the daily call the trader asked for never
    reached the book.

    A confident slot verdict must still be COMPUTED — it is real information and
    the session board shows it — it must simply not become a position."""
    slot = _slot_rec(prob=0.88, sigma=0.20)
    sig = options.evaluate(slot)
    assert sig["action"] == "CALL" and sig["is_day"] is False
    assert options.maybe_open(slot, "predictions/slot.json") is None
    assert options.stats()["open"] == 0

    day = _day(prob=0.88, sigma=0.20)
    assert options.maybe_open(day, "predictions/day.json") is not None
    assert options.stats()["open"] == 1


def test_the_day_flag_is_the_one_the_trading_gate_uses(settings_file, paper_file):
    """The label the UI shows and the gate that trades must not disagree: a
    verdict printed as tradeable that cannot open a position is worse than no
    verdict, because the trader acts on the print."""
    for kw, want in ((dict(day=True), True), (dict(day=False), False)):
        rec = _quoted(_rec(prob=0.62, **kw))
        assert options.evaluate(rec)["is_day"] is want
        opened = options.maybe_open(rec, "predictions/x.json") is not None
        assert opened is want, f"day={want}: flag and gate disagree"
        options.reset_paper()


def test_a_close_horizon_asked_late_in_the_day_is_not_a_day_call(settings_file,
                                                                 paper_file):
    """2026-12-24 at 12:48 had 14 trading minutes left and a label reading
    "today's close (13:00 ET)" — the words of the day ticket. That 14-minute
    forecast became THE day thesis for the trade ticket. The bell alone is not
    enough: a 30-min slot fired near the close is clamped to the same bell, so
    the record has to SPAN the session."""
    late = _rec(prob=0.70, day=True, created="2026-12-24T12:48:00",
                tmin=14)
    assert options.evaluate(late)["is_day"] is False
    assert options.maybe_open(late, "predictions/late.json") is None
    assert options.stats()["open"] == 0


def test_a_day_aimed_at_tomorrow_is_still_a_day_call(settings_file, paper_file):
    """features.is_day_horizon deliberately does not ask when the record was
    created. An evening run aiming at the next session's bell is a day call for
    that session — which is what ticket.session_of resolves to after the close.
    Putting the created-date test in the predicate would have made the trading
    gate reject exactly the records it exists to trade."""
    tonight = _quoted(_rec(prob=0.68, day=True, created="2026-12-24T17:30:00",
                           target="2026-12-28T16:00:00-05:00", tmin=390))
    assert options.evaluate(tonight)["is_day"] is True
    # ...but it opens no trade: nobody could fill that quote after the bell
    assert options.maybe_open(tonight, "predictions/tonight.json") is None


def test_no_paper_trade_on_a_contract_that_expires_before_the_target(settings_file, paper_file):
    r = _day(prob=0.68)
    r["chain_slice"]["expiry"] = "2026-12-23"
    assert options.maybe_open(r, "predictions/x.json") is None


# ------------------------------------------------------------- HTML safety
# verdict_line() emits HTML for Telegram's parse_mode. A single literal "<" in
# interpolated DATA makes the server reject the entire message, and _post()
# swallows the 400 — so the prediction is stored, the verdict is computed, and
# the group never hears about it. That is how the 13:45 run on 2026-12-28 went
# out unread: its gate line was "move 0.14% < 0.15% cost floor".
#
# These assert a PROPERTY over the finished string rather than one field at a
# time, so a field added later without escaping fails here too.

import re

_TAG = re.compile(r"</?(?:b|i|u|s|em|strong|a|code|pre|blockquote|"
                  r"tg-spoiler|span|br)\b[^>]*>", re.IGNORECASE)


def _stray_angles(text: str) -> list[int]:
    """Offsets of every '<' that does not open a tag Telegram accepts."""
    return [m.start() for m in re.finditer(r"<(?![A-Za-z/])", _TAG.sub("", text))]


_HOSTILE = "move < 0.15% & VIX1D > 15 cap"


def _sig(**over):
    sig = {"action": "SKIP", "reasons": [], "waived": [], "side": "call"}
    sig.update(over)
    return sig


def test_a_gate_reason_cannot_break_the_message(settings_file):
    """The bug as it happened: the cost-floor gate's own wording carries a
    '<', and the whole 🎯 message died on it."""
    rec = _rec(prob=0.50)
    rec["options_signal"] = _sig(reasons=[_HOSTILE])

    line = options.verdict_line(rec)

    assert _HOSTILE not in line                      # escaped, not passed through
    assert "&lt;" in line and "&gt;" in line and "&amp;" in line
    assert _stray_angles(line) == []
    # escaping the ampersands FIRST is the order that matters: escape "<" after
    # "&" and the "&" inside "&lt;" gets escaped again, so the trader reads
    # "&amp;lt;" where the message meant "<". No stray angle, so the check
    # above passes — this is the only thing that catches it.
    assert "&amp;lt;" not in line and "&amp;gt;" not in line


def test_a_waiver_note_cannot_break_the_message(settings_file):
    """Waivers render on BOTH branches — under a SKIP and beside a trade — and
    both were interpolating raw."""
    skip = _rec(prob=0.50)
    skip["options_signal"] = _sig(waived=[_HOSTILE])
    assert _stray_angles(options.verdict_line(skip)) == []

    trade = _rec(prob=0.62)
    trade["options_signal"] = _sig(action="CALL", side="call", waived=[_HOSTILE])
    assert _stray_angles(options.verdict_line(trade)) == []


def test_the_prose_fields_cannot_break_the_message(settings_file):
    """bid_line and event_gap are free text too. One property, every site."""
    rec = _rec(prob=0.62)
    rec["options_signal"] = _sig(
        action="CALL", side="call", bid_line=_HOSTILE, event_gap=_HOSTILE)

    line = options.verdict_line(rec)

    assert _HOSTILE not in line
    assert _stray_angles(line) == []


def test_an_already_escaped_value_is_not_escaped_twice(settings_file):
    """The other half. Reasons are also stored raw in the record and read back
    as plain text, so a value that arrives pre-escaped must come out readable —
    double escaping would show the trader '&amp;lt;'."""
    rec = _rec(prob=0.50)
    rec["options_signal"] = _sig(reasons=["plain & simple"])

    line = options.verdict_line(rec)

    assert "&amp;" in line          # the bare & is escaped once...
    assert "&amp;amp;" not in line  # ...and never twice


def test_the_cost_gate_proof_line_cannot_break_the_message(settings_file):
    """real_check.note is prose written by the cost maths, not a number."""
    rec = _rec(prob=0.62)
    rec["options_signal"] = _sig(
        action="CALL", side="call",
        real_check={"passes": True, "gain_x100": 12, "delta": 0.5,
                    "required_x100": 8, "note": _HOSTILE})

    line = options.verdict_line(rec)

    assert _HOSTILE not in line
    assert _stray_angles(line) == []


def test_the_in_budget_verdict_cannot_break_the_message(settings_file):
    """The failing in-budget branch spells the comparison as a literal '<',
    which is the same character that killed the 13:45 message — here baked
    into the template rather than the data."""
    rec = _rec(prob=0.62)
    rec["options_signal"] = _sig(
        action="CALL", side="call",
        budget={"in_budget": True, "side": "call", "strike": 740.0,
                "unit": 1.10, "mid_x100": 110, "delta": 0.5,
                "gain_x100": 12, "required_x100": 130, "sell_x100": 122,
                "passes": False, "volume": 100})

    line = options.verdict_line(rec)

    assert "cost gate" in line
    assert _stray_angles(line) == []
