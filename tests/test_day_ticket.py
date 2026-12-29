"""The day ticket: direction → bid → exit.

These tests are about the numbers being right and about the ticket refusing
to invent numbers. A trading ticket that silently substitutes a guess for a
missing quote is worse than no ticket, so most of what is checked here is
what the ticket does NOT say.
"""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from predict import ticket

ET = ZoneInfo("America/New_York")

CFG = {"enabled": True, "call_min_prob": 0.60, "put_max_prob": 0.40,
       "flip_margin": 0.10, "min_move_pct": 0.15, "max_vix1d": 30.0,
       "cost_pct": 20.0, "commission_rt_x100": 0.0}

# A trading Wednesday, mid-session, with the session's 1σ already known.
NOON = datetime(2026, 12, 23, 13, 0, tzinfo=ET)


def rec(prob_up=0.80, sigma_pct=0.50, spot=740.0, day="2026-12-23", tmin=300):
    """A day-horizon record: 2026-12-23 is a full day, bell 16:00 ET, so a
    record created at 11:00 has 300 trading minutes ahead. `trading_minutes_ahead`
    is not decoration — features.is_day_horizon refuses a record that does not
    SPAN the session, which is what stops a 14-minute forecast from becoming
    the day thesis."""
    return {
        "symbol": "^XSP",
        "created_at": f"{day}T11:00:00",
        "horizon": {"label": "close", "target_et": f"{day}T16:00:00",
                    "trading_minutes_ahead": tmin},
        "snapshot_at_analysis": {"spot": spot, "sigma_pct": sigma_pct},
        "features": {"spot": spot, "horizon_sigma_pct": sigma_pct,
                     "vol_proxies": {"^VIX1D": 12.0}},
        "prediction": {"prob_up": prob_up, "prob_up_raw": prob_up,
                       "confidence": "medium"},
    }


CHAIN = {"symbol": "^XSP", "expiry": "2026-12-28", "fetched_at": "2026-12-23T18:00:00+00:00",
         "source": "yahoo-chain", "rows": [
             {"strike": 739.0, "side": "call", "bid": 6.00, "ask": 6.40, "volume": 10},
             {"strike": 740.0, "side": "call", "bid": 5.00, "ask": 5.40, "volume": 10},
             {"strike": 741.0, "side": "call", "bid": 4.20, "ask": 4.60, "volume": 10},
             {"strike": 739.0, "side": "put", "bid": 3.90, "ask": 4.10, "volume": 10},
             {"strike": 740.0, "side": "put", "bid": 4.60, "ask": 5.00, "volume": 10},
         ]}


# ---------------------------------------------------------------- direction

def test_a_high_prob_day_becomes_a_call():
    d = ticket.direction("^XSP", rec(0.80), {"done": 0}, CFG, NOON)
    assert d["action"] == "CALL" and d["side"] == "CALL"
    assert d["prob_up"] == 0.80
    assert d["reasons"] == []


def test_a_low_prob_day_becomes_a_put():
    d = ticket.direction("^XSP", rec(0.20), {"done": 0}, CFG, NOON)
    assert d["action"] == "PUT" and d["side"] == "PUT"


def test_the_coin_flip_band_is_not_a_direction():
    d = ticket.direction("^XSP", rec(0.52), {"done": 0}, CFG, NOON)
    assert d["action"] == "SKIP" and d["side"] is None
    assert any("coin-flip" in r for r in d["reasons"])


def test_no_day_record_says_so_instead_of_guessing():
    d = ticket.direction("^XSP", None, {"done": 0}, CFG, NOON)
    assert d["action"] == "SKIP" and d["prob_up"] is None
    assert any("day-horizon" in r for r in d["reasons"])


def test_disabled_options_produce_no_direction():
    cfg = dict(CFG, enabled=False)
    d = ticket.direction("^XSP", rec(0.90), {"done": 0}, cfg, NOON)
    assert d["action"] == "SKIP"
    assert d["reasons"] == ["options layer disabled in settings"]


def test_a_day_thesis_the_tape_contradicts_is_demoted():
    """The slots are evidence, not signal — but a clear majority against the
    lean means the day thesis is being contradicted, and that is a SKIP."""
    cons = {"done": 4, "up": 1, "down": 3, "flat": 0, "calls": [], "as_of": "12:30"}
    d = ticket.direction("^XSP", rec(0.80), cons, CFG, NOON)
    assert d["action"] == "SKIP"
    assert any("DOWN against a CALL lean" in r for r in d["reasons"])


def test_an_agreeing_tape_does_not_block_the_call():
    cons = {"done": 4, "up": 3, "down": 1, "flat": 0, "calls": [], "as_of": "12:30"}
    d = ticket.direction("^XSP", rec(0.80), cons, CFG, NOON)
    assert d["action"] == "CALL"


def test_a_model_that_is_wrong_every_slot_is_not_believed():
    cons = {"done": 3, "up": 0, "down": 0, "flat": 3,
            "calls": [{"hit": False}, {"hit": False}, {"hit": False}],
            "as_of": "12:30"}
    d = ticket.direction("^XSP", rec(0.80), cons, CFG, NOON)
    assert d["action"] == "SKIP"
    assert any("been wrong" in r for r in d["reasons"])


def test_a_move_too_small_to_trade_is_rejected():
    d = ticket.direction("^XSP", rec(0.80, sigma_pct=0.05), {"done": 0}, CFG, NOON)
    assert d["action"] == "SKIP"
    assert any("floor" in r for r in d["reasons"])


def test_a_volatility_veto_is_respected():
    r = rec(0.80)
    r["features"]["vol_proxies"]["^VIX1D"] = 45.0
    d = ticket.direction("^XSP", r, {"done": 0}, CFG, NOON)
    assert d["action"] == "SKIP"
    assert any("veto" in r for r in d["reasons"])


# ---------------------------------------------------------------------- bid

def test_the_bid_is_the_chain_mid_not_a_model_number():
    b = ticket.bid("CALL", CHAIN, 740.0, CFG, 0.50)
    assert b["action"] == "quote"
    assert b["bid_x100"] == 500 and b["ask_x100"] == 540
    assert b["mid_x100"] == 520
    # work the mid; never cross to the ask on a trade thinner than the spread
    assert b["limit_x100"] == 520
    assert b["never_above_x100"] == 540
    assert b["walk_up_x100"] == 20
    assert b["expiry"] == "2026-12-28" and b["strike"] == 740.0


def test_no_chain_means_no_bid_rather_than_a_model_price():
    b = ticket.bid("CALL", None, 740.0, CFG, 0.50)
    assert b["action"] == "no-quote"
    assert any("blind" in r for r in b["reasons"])
    assert "limit_x100" not in b


def test_the_nearest_strike_is_used_when_the_round_one_is_not_quoted():
    """XSP quotes 1-wide, SPX 5-wide. A ticket that only matches an exact
    strike would refuse every SPX ticket in existence."""
    chain = {"expiry": "x", "rows": [
        {"strike": 740.0, "side": "call", "bid": 5.0, "ask": 5.4},
        {"strike": 745.0, "side": "call", "bid": 3.0, "ask": 3.4},
    ]}
    b = ticket.bid("CALL", chain, 742.4, CFG, 0.5)
    assert b["action"] == "quote" and b["strike"] == 740.0
    chain["rows"].append({"strike": 742.0, "side": "call", "bid": 4.0, "ask": 4.4})
    assert ticket.bid("CALL", chain, 742.4, CFG, 0.5)["strike"] == 742.0


def test_a_one_sided_quote_is_not_tradeable():
    chain = {"expiry": "x", "rows": [
        {"strike": 740.0, "side": "call", "bid": 5.0, "ask": None}]}
    b = ticket.bid("CALL", chain, 740.0, CFG, 0.5)
    assert b["action"] == "no-quote"
    assert any("one-sided" in r for r in b["reasons"])


def test_the_put_side_reads_puts_not_calls():
    b = ticket.bid("PUT", CHAIN, 740.0, CFG, 0.50)
    assert b["action"] == "quote"
    assert b["bid_x100"] == 460 and b["ask_x100"] == 500


def test_no_direction_means_nothing_to_bid():
    assert ticket.bid(None, CHAIN, 740.0, CFG, 0.5)["action"] == "no-quote"


# --------------------------------------------------------------------- exit

def test_the_exit_levels_are_the_sigma_levels_in_both_units():
    b = ticket.bid("CALL", CHAIN, 740.0, CFG, 0.50)
    x = ticket.exit_plan("CALL", 740.0, 0.50, b, CFG, NOON)
    assert x["action"] == "plan"
    assert x["sigma_pts"] == pytest.approx(3.70, abs=0.01)
    assert x["take_profit"] == pytest.approx(743.70, abs=0.01)
    assert x["cut"] == pytest.approx(738.52, abs=0.01)
    # and in dollars, because an account does not think in index points
    assert x["tp_value_x100"] > x["limit_x100"] > x["cut_value_x100"]


def test_a_put_exits_downwards():
    b = ticket.bid("PUT", CHAIN, 740.0, CFG, 0.50)
    x = ticket.exit_plan("PUT", 740.0, 0.50, b, CFG, NOON)
    assert x["take_profit"] < 740.0 < x["cut"]


def test_the_time_stop_is_the_session_close():
    b = ticket.bid("CALL", CHAIN, 740.0, CFG, 0.50)
    x = ticket.exit_plan("CALL", 740.0, 0.50, b, CFG, NOON)
    assert x["out_by"] == "16:00" and x["out_by_date"] == "2026-12-23"


def test_after_the_bell_the_time_stop_rolls_to_the_next_session():
    b = ticket.bid("CALL", CHAIN, 740.0, CFG, 0.50)
    late = datetime(2026, 12, 23, 16, 30, tzinfo=ET)
    x = ticket.exit_plan("CALL", 740.0, 0.50, b, CFG, late)
    assert x["out_by_date"] == "2026-12-24"


def test_a_half_day_closes_at_the_early_bell():
    b = ticket.bid("CALL", CHAIN, 740.0, CFG, 0.50)
    half = datetime(2026, 11, 27, 10, 0, tzinfo=ET)   # day after Thanksgiving
    x = ticket.exit_plan("CALL", 740.0, 0.50, b, CFG, half)
    assert x["out_by"] == "13:00"


def test_no_sigma_means_no_invented_levels():
    b = ticket.bid("CALL", CHAIN, 740.0, CFG, 0.50)
    x = ticket.exit_plan("CALL", 740.0, None, b, CFG, NOON)
    assert x["action"] == "none"
    assert any("invented" in r for r in x["reasons"])


def test_the_worst_case_is_the_ask_plus_commission():
    """Not the cut level. A gap through the stop loses the whole contract,
    and a ticket that only prices the cut is lying about the risk."""
    b = ticket.bid("CALL", CHAIN, 740.0, CFG, 0.50)
    x = ticket.exit_plan("CALL", 740.0, 0.50, b, CFG, NOON)
    assert x["max_loss_x100"] == b["ask_x100"]        # commission is 0 here
    assert x["max_loss_x100"] > x["loss_x100"]


def test_friction_is_the_measured_spread_plus_the_configured_commission():
    """The setting is cents per CONTRACT, the spread is cents per SHARE, so the
    two only meet after a division by 100. Reading the setting as per-share made
    the default 130 land as $130 of friction on a ~$165 contract, and the cost
    floor rejected every ticket — the trade was untradeable on its own terms.
    $1.30 of commission on a 40c spread is 41c, not $170."""
    cfg = dict(CFG, commission_rt_x100=130.0)
    b = ticket.bid("CALL", CHAIN, 740.0, CFG, 0.50)
    x = ticket.exit_plan("CALL", 740.0, 0.50, b, cfg, NOON)
    assert x["friction_x100"] == round(40 + 130 / 100)   # 40c + $1.30/100 sh

    zero = dict(cfg, commission_rt_x100=0.0)
    x2 = ticket.exit_plan("CALL", 740.0, 0.50, b, zero, NOON)
    assert x2["friction_x100"] == 40


def test_the_commission_setting_is_scaled_by_the_contract_multiplier():
    """Pin the conversion directly: a 100x commission is a 100x friction
    contribution, never a 10000x one. Written against the constant so the test
    follows the code if CONTRACT_MULT ever changes."""
    b = ticket.bid("CALL", CHAIN, 740.0, CFG, 0.50)
    for cents in (0.0, 65.0, 130.0, 650.0):
        x = ticket.exit_plan("CALL", 740.0, 0.50, b,
                             dict(CFG, commission_rt_x100=cents), NOON)
        assert x["friction_x100"] == pytest.approx(
            round(40 + cents / ticket.CONTRACT_MULT), abs=1)


def test_breakeven_is_the_friction_in_index_points():
    cfg = dict(CFG, commission_rt_x100=0.0)
    b = ticket.bid("CALL", CHAIN, 740.0, CFG, 0.50)
    x = ticket.exit_plan("CALL", 740.0, 0.50, b, cfg, NOON)
    # 40c of spread at 0.5 delta x 100 = 0.8 index points to get back to level
    assert x["breakeven_move"] == pytest.approx(0.8, abs=0.01)


# ------------------------------------------------------------------ assemble

def test_build_never_raises_on_an_empty_world(monkeypatch, tmp_path):
    from predict import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(ticket, "_live_spot", lambda s, f: (None, "none"))
    t = ticket.build("^XSP", NOON, cfg=CFG)
    assert t["tradable"] is False
    assert t["direction"]["action"] == "SKIP"
    assert t["bid"]["action"] == "no-quote"
    assert t["reasons"]


def test_a_holiday_ticket_says_the_market_is_closed(monkeypatch, tmp_path):
    from predict import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    t = ticket.build("^XSP", datetime(2026, 12, 25, 10, 0, tzinfo=ET), cfg=CFG)
    assert t["market"] == "closed"
    assert any("not a trading day" in r for r in t["reasons"])


def test_after_the_close_the_ticket_says_it_cannot_be_entered(monkeypatch, tmp_path):
    from predict import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    t = ticket.build("^XSP", datetime(2026, 12, 23, 16, 30, tzinfo=ET), cfg=CFG)
    assert t["market"] == "after-hours"
    assert any("cannot be entered" in r for r in t["reasons"])


def test_a_stale_model_price_blocks_the_ticket(monkeypatch, tmp_path):
    """The chain is fetched at the LIVE price. If the model last spoke at a
    price that has since moved, the ticket says so rather than trading the
    old thesis at the new price."""
    from predict import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    (tmp_path / "^XSP_20261223_110000.json").write_text(
        __import__("json").dumps(rec(0.80, 0.50, spot=700.0)))
    monkeypatch.setattr(ticket, "_live_spot", lambda s, f: (740.0, "live"))
    monkeypatch.setattr(ticket, "_slot_consensus", lambda s, n: {"done": 0})
    t = ticket.build("^XSP", NOON, cfg=CFG)
    assert t["spot_drift_pct"] == pytest.approx(5.71, abs=0.02)
    assert any("re-run the analysis" in r for r in t["reasons"])


def test_the_edge_gate_asks_the_right_question(monkeypatch, tmp_path):
    """The old gate demanded the 1σ move be worth more than the WHOLE
    contract — unreachable at any horizon under a week, which is why this
    system has never once fired. The question is whether the move pays the
    friction, not whether it pays the premium."""
    from predict import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    (tmp_path / "^XSP_20261223_110000.json").write_text(
        __import__("json").dumps(rec(0.80, 0.50, spot=740.0)))
    monkeypatch.setattr(ticket, "_live_spot", lambda s, f: (740.0, "live"))
    monkeypatch.setattr(ticket, "_slot_consensus", lambda s, n: {"done": 0})

    import predict.data as data_mod
    monkeypatch.setattr(data_mod, "fetch_chain_slice", lambda *a, **k: CHAIN)

    from predict import quality
    monkeypatch.setattr(quality, "price_age_sec", lambda s, n=None: 5.0)
    cfg = dict(CFG, commission_rt_x100=0.0)
    t = ticket.build("^XSP", NOON, cfg=cfg)
    assert t["tradable"] is True
    assert t["edge_check"]["passes"] is True
    # 1σ = 3.70 pts x 0.5 delta x 100 = $185 of move against $40 of spread
    assert t["edge_check"]["gain_x100"] == 185
    assert t["edge_check"]["friction_x100"] == 40

    # The shipped default must survive the gate: $1.30 round trip against a
    # $185 1σ move is noise, and a ticket that rejects it is mis-scaled.
    t1 = ticket.build("^XSP", NOON, cfg=dict(CFG, commission_rt_x100=130.0))
    assert t1["tradable"] is True

    # A commission that eats the move does block it — $400 a contract, which no
    # retail broker charges. The lever is deliberately absurd because the point
    # is that the gate is live, not that friction can realistically do this.
    t2 = ticket.build("^XSP", NOON, cfg=dict(cfg, commission_rt_x100=40000.0))
    assert t2["tradable"] is False
    assert any("does not pay for itself" in r for r in t2["reasons"])


def test_a_ticket_with_no_chain_is_never_marked_tradable(monkeypatch, tmp_path):
    from predict import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    (tmp_path / "^XSP_20261223_110000.json").write_text(
        __import__("json").dumps(rec(0.80, 0.50, spot=740.0)))
    monkeypatch.setattr(ticket, "_live_spot", lambda s, f: (740.0, "live"))
    monkeypatch.setattr(ticket, "_slot_consensus", lambda s, n: {"done": 0})
    import predict.data as data_mod
    monkeypatch.setattr(data_mod, "fetch_chain_slice", lambda *a, **k: None)
    t = ticket.build("^XSP", NOON, cfg=CFG)
    assert t["tradable"] is False
    assert t["direction"]["action"] == "CALL"   # the thesis still stands


# ------------------------------------------------------------------ rendering

def test_the_ticket_line_never_prints_a_missing_number():
    """`$None` in a trading alert is the failure mode that loses money — the
    trader reads a placeholder as a price."""
    from predict import config
    import json as _json
    import pathlib
    tmp = pathlib.Path("/tmp/_ticket_render_test")
    tmp.mkdir(exist_ok=True)
    old = config.DATA_DIR
    config.DATA_DIR = tmp
    try:
        (tmp / "^XSP_20261223_110000.json").write_text(
            _json.dumps(rec(0.80, 0.50, spot=740.0)))
        _live = ticket._live_spot
        _cons = ticket._slot_consensus
        ticket._live_spot = lambda s, f: (740.0, "live")
        ticket._slot_consensus = lambda s, n: {"done": 0}
        try:
            import predict.data as data_mod
            _chain = data_mod.fetch_chain_slice
            data_mod.fetch_chain_slice = lambda *a, **k: None
            try:
                line = ticket.ticket_line(ticket.build("^XSP", NOON, cfg=CFG))
            finally:
                data_mod.fetch_chain_slice = _chain
        finally:
            ticket._live_spot = _live
            ticket._slot_consensus = _cons
    finally:
        config.DATA_DIR = old
    assert "None" not in line
    assert "no live chain quote" in line


def test_a_priced_ticket_renders_the_dollars():
    b = ticket.bid("CALL", CHAIN, 740.0, CFG, 0.50)
    x = ticket.exit_plan("CALL", 740.0, 0.50, b, CFG, NOON)
    t = {"symbol": "^XSP", "generated_at": "2026-12-23T13:00:00",
         "direction": {"side": "CALL", "prob_up": 0.8, "source": "day-horizon"},
         "bid": b, "exit": x, "tradable": True, "reasons": []}
    line = ticket.ticket_line(t)
    assert "CALL" in line and "P(up) 0.80" in line
    assert "$5" in line and "OUT BY 16:00" in line
    assert "worst case" in line
    assert "None" not in line

# ------------------------------------------------------- telegram rendering

def _priced_ticket():
    from predict import ticket as tk
    b = tk.bid("CALL", CHAIN, 740.0, CFG, 0.50)
    x = tk.exit_plan("CALL", 740.0, 0.50, b, CFG, NOON)
    return {"symbol": "^XSP", "generated_at": "2026-12-23T13:00:00",
            "tradable": True, "reasons": [],
            "direction": {"side": "CALL", "prob_up": 0.80,
                          "source": "day-horizon prediction", "slots": {}},
            "bid": b, "exit": x}


def test_the_telegram_ticket_names_the_three_answers():
    from predict import telegram
    m = telegram.fmt_ticket(_priced_ticket())
    assert "DAY TICKET" in m and "CALL" in m
    assert "BID" in m and "SELL" in m          # the bid, then the exit
    assert m.index("BID") < m.index("SELL")    # in the trader's order


def test_the_telegram_ticket_states_the_worst_case_and_says_it_is_not_risk_free():
    from predict import telegram
    m = telegram.fmt_ticket(_priced_ticket())
    assert "worst case" in m and "not risk free" in m


def test_an_unpriceable_ticket_renders_words_not_placeholders():
    from predict import telegram
    t = _priced_ticket()
    t["tradable"] = False
    t["reasons"] = ["the chain is down"]
    t["bid"] = {"action": "no-quote", "reasons": ["no live chain quote"]}
    t["exit"] = {"action": "plan", "reasons": [], "take_profit": 743.7,
                 "cut": 738.5, "out_by": "16:00"}
    m = telegram.fmt_ticket(t)
    assert "None" not in m and "$0.00" not in m
    assert "no live chain quote" in m
    assert "NOT TRADEABLE" in m


def test_a_html_metacharacter_in_the_reason_cannot_break_the_message():
    """Telegram renders in HTML mode and rejects a malformed entity, which
    drops the WHOLE message — one bad LLM string would silence the alert."""
    from predict import telegram
    t = _priced_ticket()
    t["tradable"] = False
    t["reasons"] = ["<script>alert(1)</script> & <b>x</b>"]
    m = telegram.fmt_ticket(t)
    assert "<script>" not in m
    assert "&lt;script&gt;" in m
    assert "&amp;" in m


def test_the_quote_timestamp_is_shown_in_new_york():
    from predict import telegram
    m = telegram.fmt_ticket(_priced_ticket())
    assert "quoted 13:00 ET" in m     # 18:00 UTC == 13:00 EST


# ------------------------------------------------------ which records qualify

def test_only_a_record_aimed_at_the_close_is_a_day_ticket():
    from predict import telegram

    def mk(label, target, mins, created=None):
        created = created or f"{target[:10]}T13:00:00"
        return {"horizon": {"label": label, "target_et": target,
                            "trading_minutes_ahead": mins},
                "created_at": created}

    assert telegram._is_day_horizon(
        mk("today's close (16:00 ET)", "2026-12-23T16:00:00", 180.0))
    # a 30-min slot clamped to the bell is still a 30-min slot
    assert not telegram._is_day_horizon(
        mk("in 30 min (clamped to 16:00 close)", "2026-12-23T16:00:00", 27.0))
    # a slot two hours out is not the day
    assert not telegram._is_day_horizon(
        mk("15:30 ET", "2026-12-23T15:30:00", 122.9))
    # an evening run aimed at tomorrow is not today's ticket
    assert not telegram._is_day_horizon(
        mk("tomorrow's close", "2026-12-24T16:00:00", 210.0))
    # a half day's bell is 13:00, not 16:00
    assert telegram._is_day_horizon(
        mk("today's close (13:00 ET)", "2026-11-27T13:00:00", 180.0))
    assert not telegram._is_day_horizon(
        mk("today's close (13:00 ET)", "2026-11-27T16:00:00", 180.0))
    # garbage degrades to "not a day ticket", never to a crash
    for bad in ({}, {"horizon": {}}, {"horizon": {"target_et": "banana"}}):
        assert not telegram._is_day_horizon(bad)


# ------------------------------------------------- the bet already on the table


def _seed_position(tmp_path, monkeypatch, side="PUT", strike=740.0,
                   created="2026-12-23T11:00:00",
                   target="2026-12-23T16:00:00"):
    """Write one open paper position and point the ledger at a temp file."""
    import json

    from predict import options
    p = tmp_path / "paper_positions.json"
    p.write_text(json.dumps({"positions": [{
        "symbol": "^XSP", "side": side, "action": "TRADE", "strike": strike,
        "spot": 740.0, "premium": 4.80, "premium_source": "chain",
        "target_et": target, "created_at": created,
        "opened_at": "2026-12-23T11:05:00", "exit_target": 743.70,
        "exit_stop": 736.30, "sigma_pct": 0.5, "minutes_ahead": 300,
        "status": "open", "chain": {"expiry": "2026-12-28"},
    }]}))
    monkeypatch.setattr(options, "PAPER_FILE", p)
    return p


def test_the_ticket_names_the_bet_already_on_the_table(monkeypatch, tmp_path):
    """A ticket is an instruction. One that says "buy a PUT" while a PUT is
    open is telling the trader to double up without saying so."""
    import json

    from predict import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    (tmp_path / "^XSP_20261223_110000.json").write_text(
        json.dumps(rec(0.20, 0.50, spot=740.0)))
    monkeypatch.setattr(ticket, "_live_spot", lambda s, f: (740.0, "live"))
    monkeypatch.setattr(ticket, "_slot_consensus", lambda s, n: {"done": 0})
    _seed_position(tmp_path, monkeypatch, side="put")

    t = ticket.build("^XSP", NOON, cfg=CFG)
    assert t["position"]["side"] == "put"
    assert t["position"]["exit_target"] == 743.70
    assert t["position"]["exit_stop"] == 736.30
    assert any("already open" in r for r in t["reasons"])


def test_a_ticket_with_no_open_position_has_no_position_field(monkeypatch, tmp_path):
    from predict import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(ticket, "_live_spot", lambda s, f: (740.0, "live"))
    t = ticket.build("^XSP", NOON, cfg=CFG)
    assert "position" not in t


def test_a_position_past_its_target_is_not_on_the_table(monkeypatch, tmp_path):
    """A settled position must not veto or qualify a new ticket — that is the
    same rule _open_position applies to the flip guard, and the ticket has to
    agree with it."""
    import json

    from predict import config, options
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(ticket, "_live_spot", lambda s, f: (740.0, "live"))
    _seed_position(tmp_path, monkeypatch, side="put",
                   created="2026-12-22T11:00:00",
                   target="2026-12-22T16:00:00")
    t = ticket.build("^XSP", NOON, cfg=CFG)
    assert options.open_position("^XSP", NOON) is None
    assert "position" not in t


def test_the_public_accessor_and_the_flip_guard_see_the_same_position(
        monkeypatch, tmp_path):
    """options.open_position is the ticket's window onto _open_position. If
    the two ever diverge, the ticket reports one bet and evaluate() guards a
    different one."""
    from predict import config, options
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    _seed_position(tmp_path, monkeypatch, side="call", strike=741.0)
    assert options.open_position("^XSP", NOON) == options._open_position(
        "^XSP", NOON)
    assert options.open_position("^XSP", NOON)["strike"] == 741.0
    assert options.open_position("SPY", NOON) is None


# --------------------------------------------------- where the spot came from


def _stub_quality(monkeypatch, *, lagging=True, no_intraday=False, bridge=(None, None)):
    """_live_spot consults TWO feeds — the native quote and the quality layer's
    bridge. A test that pins one and not the other reaches the network, and then
    passes or fails on whether SPY happened to be trading. Pin both."""
    from predict import quality
    monkeypatch.setattr(quality, "check_feed",
                        lambda s: {"lagging": lagging, "no_intraday": no_intraday})
    monkeypatch.setattr(quality, "bridged_price", lambda s, now=None: bridge)


def test_a_repaired_index_feed_is_reported_as_a_daily_close(monkeypatch):
    """Yahoo does not stream indices intraday. data.fetch_quote repairs the
    frozen fast_info with the latest DAILY bar and marks it price_source
    "daily" — and _live_spot used to flatten that to "live", so a day ticket
    struck off yesterday's close claimed a live quote."""
    from predict import data
    _stub_quality(monkeypatch, lagging=False)
    monkeypatch.setattr(data, "fetch_quote",
                        lambda s: {"last_price": 738.11,
                                   "price_source": "daily"})
    assert ticket._live_spot("^XSP", 740.0) == (738.11, "daily_close")


def test_a_real_live_quote_still_reads_as_live(monkeypatch):
    from predict import data
    _stub_quality(monkeypatch, lagging=False)
    monkeypatch.setattr(data, "fetch_quote", lambda s: {"last_price": 738.11})
    assert ticket._live_spot("^XSP", 740.0) == (738.11, "live")


def test_a_lagging_feed_is_replaced_by_the_bridge_and_says_so(monkeypatch):
    """THE BUG THE TRADER FOUND. On 2026-12-28 at 09:46 the ^XSP 1-min feed was
    15.8 minutes old, quality.check_feed said so, and quality.bridged_price had
    a guarded estimate off SPY — but _live_spot called neither, so the headline
    printed a 16-minute-old price labelled "live quote" while the session panel
    two cards down printed the bridge. Two numbers for one symbol on one screen,
    and the wrong one was the bigger one."""
    from predict import data
    _stub_quality(monkeypatch, lagging=True, bridge=(738.56, "bridged via SPY"))
    monkeypatch.setattr(data, "fetch_quote", lambda s: {"last_price": 740.28})
    assert ticket._live_spot("^XSP", 740.0) == (738.56, "bridged")


def test_a_bridge_that_is_unavailable_leaves_the_native_price(monkeypatch):
    """The bridge is a fallback. When the proxy feed is dead too — bridged_price
    returns None by design — the native print is still the best number there is,
    and it must keep its own label rather than inherit "bridged"."""
    from predict import data
    _stub_quality(monkeypatch, lagging=True, bridge=(None, None))
    monkeypatch.setattr(data, "fetch_quote", lambda s: {"last_price": 740.28})
    assert ticket._live_spot("^XSP", 740.0) == (740.28, "live")


def test_a_prior_session_close_is_never_called_live(monkeypatch):
    """Yahoo publishes a session's DAILY bar some minutes into the session. At
    09:45 on 2026-12-28 the newest bar was still 2026-12-24's 743.09, the frozen
    -feed repair did not fire because fast_info matched the NEWEST close rather
    than the second-newest, and 743.09 reached the headline labelled "live
    quote" — three and a half points from the market, on the day the trade would
    have been taken. The DATE of the bar is what tells the two apart."""
    from predict import config, data
    monkeypatch.setattr(config, "is_trading_day", lambda d: True)
    _stub_quality(monkeypatch, lagging=False)
    monkeypatch.setattr(data, "fetch_quote",
                        lambda s: {"last_price": 743.09,
                                   "last_bar_date": "2026-12-24"})
    got = ticket._live_spot("^XSP", 740.0,
                            datetime(2026, 12, 28, 9, 45, tzinfo=ET))
    assert got == (743.09, "prior_close")


def test_a_prior_close_on_a_day_the_market_is_shut_is_simply_the_close(monkeypatch):
    """The same numbers on a Sunday are not a bug: the last official close IS
    the right price when nothing trades. Labelling it stale every weekend would
    train the trader to ignore the warning."""
    from predict import config, data
    monkeypatch.setattr(config, "is_trading_day", lambda d: False)
    _stub_quality(monkeypatch, lagging=False)
    monkeypatch.setattr(data, "fetch_quote",
                        lambda s: {"last_price": 743.09,
                                   "last_bar_date": "2026-12-24"})
    got = ticket._live_spot("^XSP", 740.0,
                            datetime(2026, 12, 27, 9, 45, tzinfo=ET))
    assert got == (743.09, "live")


def test_a_bar_from_today_is_not_a_prior_close(monkeypatch):
    """The date test must stay out of the way once today's bar exists — that is
    the normal case for most of the session."""
    from predict import config, data
    monkeypatch.setattr(config, "is_trading_day", lambda d: True)
    _stub_quality(monkeypatch, lagging=False)
    monkeypatch.setattr(data, "fetch_quote",
                        lambda s: {"last_price": 739.68,
                                   "last_bar_date": "2026-12-28"})
    got = ticket._live_spot("^XSP", 740.0,
                            datetime(2026, 12, 28, 15, 5, tzinfo=ET))
    assert got == (739.68, "live")


def test_a_daily_close_still_triggers_the_stale_thesis_check(monkeypatch,
                                                           tmp_path):
    """The drift warning used to be gated on spot_src == "live" alone, so the
    repaired index feed — the common case for ^XSP — never got it."""
    import json

    from predict import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    (tmp_path / "^XSP_20261223_110000.json").write_text(
        json.dumps(rec(0.80, 0.50, spot=700.0)))
    monkeypatch.setattr(ticket, "_live_spot",
                        lambda s, f: (740.0, "daily_close"))
    monkeypatch.setattr(ticket, "_slot_consensus", lambda s, n: {"done": 0})
    t = ticket.build("^XSP", NOON, cfg=CFG)
    assert t["spot_source"] == "daily_close"
    assert any("re-run the analysis" in r for r in t["reasons"])


# ------------------------------------------------- account size and position sizing

_SIZING_CFG = {"enabled": True, "call_min_prob": 0.60, "put_max_prob": 0.40,
               "flip_margin": 0.10, "min_move_pct": 0.15, "max_vix1d": 30.0,
               "cost_pct": 20.0, "commission_rt_x100": 0.0}


def _build_ticket_for_acct(tmp_path, monkeypatch, acct_size):
    """A full build() against a stubbed chain, for a given account size.

    One call side at 1.60/1.70 gives mid 165, so limit_x100 == 165: cents per
    share, i.e. $165 per contract. Nothing here is about the trade's economics
    (commission is zeroed so the cost floor stays out of the way) — it is about
    what the ticket says about SIZE.
    """
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from predict import config, ticket, settings, data as data_mod, options

    monkeypatch.setattr(config, "ACCOUNT_SIZE", float(acct_size))
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(config, "is_trading_day", lambda d: True)
    monkeypatch.setattr(config, "session_close_min", lambda d: 16 * 60)
    chain = {"expiry": "2026-12-26", "source": "test",
             "rows": [{"side": "call", "strike": 743, "bid": 1.60,
                       "ask": 1.70, "volume": 100}]}
    monkeypatch.setattr(data_mod, "fetch_chain_slice", lambda sym, spot: chain)
    monkeypatch.setattr(data_mod, "fetch_quote",
                        lambda sym: {"last_price": 742.0, "sigma_pct": 0.30})
    monkeypatch.setattr(options, "open_position", lambda sym, now=None: None)

    def _fake_day_record(sym, n):
        return {"symbol": "^XSP",
                "prediction": {"prob_up": 0.65, "confidence": "medium"},
                "horizon": {"target_et": "2026-12-26T16:00:00-05:00"},
                "created_at": "2026-12-26T09:00:00",
                "features": {"spot": 742.0, "horizon_sigma_pct": 0.30},
                "snapshot_at_analysis": {"spot": 742.0, "sigma_pct": 0.30}}
    monkeypatch.setattr(ticket, "_day_record", _fake_day_record)

    now = datetime(2026, 12, 26, 10, 0, tzinfo=ZoneInfo("America/New_York"))
    return ticket.build("^XSP", now=now, cfg=dict(_SIZING_CFG))


def test_ticket_shows_affordable_quantity(tmp_path, monkeypatch):
    """A $200 account and a $165/ct premium: one contract, and the worst case
    (ask plus commission) is 85% of the account. Both have to reach the
    rendered line, because on an account this size the count IS the position
    and the concentration IS the risk."""
    from predict import ticket
    t = _build_ticket_for_acct(tmp_path, monkeypatch, 200.0)
    # limit_x100=165 is CENTS PER SHARE, so one contract costs $165; $200
    # affords exactly 1. max_loss_x100 is the $170 ask, 85% of $200.
    assert t["bid"]["limit_x100"] == 165
    assert t["exit"]["max_loss_x100"] == 170
    assert t.get("qty_affordable") == 1
    assert t.get("max_loss_pct_of_account") == 85
    line = ticket.ticket_line(t)
    assert "1 contract" in line
    assert "85% of account" in line


def test_ticket_scales_quantity_with_the_account(tmp_path, monkeypatch):
    """$330 at $165/ct is exactly 2. This is the test that stops the count
    being hardcoded or clamped: the number has to track the account."""
    from predict import ticket
    t = _build_ticket_for_acct(tmp_path, monkeypatch, 330.0)
    assert t.get("qty_affordable") == 2
    assert "2 contracts" in ticket.ticket_line(t)


def test_ticket_reports_zero_when_nothing_is_affordable(tmp_path, monkeypatch):
    """A $100 account cannot buy a $165 contract. build() must report 0, not
    clamp up to 1 — clamping would tell the trader to buy something the
    account cannot pay for, and the rendered line must say so out loud."""
    from predict import ticket
    t = _build_ticket_for_acct(tmp_path, monkeypatch, 100.0)
    assert t.get("qty_affordable") == 0
    assert "0 contracts affordable" in ticket.ticket_line(t)


def test_ticket_qty_plural_when_affordable():
    """$500 at $165/ct is 3 contracts, and the line must pluralise. The
    quantity is stated by build(), so this feeds the renderer the count it
    would have produced and pins the wording."""
    from predict import ticket
    t = {"symbol": "^XSP", "tradable": True, "reasons": [],
         "direction": {"side": "CALL", "prob_up": 0.65, "source": "model"},
         "bid": {"action": "quote", "limit_x100": 165, "mid_x100": 160,
                 "never_above_x100": 175, "spread_pct": 6.1,
                 "expiry": "2026-12-26", "strike": 743},
         "exit": {"action": "plan", "limit_x100": 165, "tp_value_x100": 372,
                  "cut_value_x100": 120, "take_profit": 748, "cut": 739,
                  "out_by": "16:00", "profit_x100": 207, "loss_x100": 45,
                  "reward_risk": 4.6, "max_loss_x100": 178, "friction_x100": 13,
                  "breakeven_move": 1.3},
         "qty_affordable": int(500.0 / (165 * 100.0 / 100.0))}
    assert t["qty_affordable"] == 3
    line = ticket.ticket_line(t)
    assert "3 contracts" in line


def test_ticket_says_so_when_nothing_is_affordable():
    """A $100 account cannot buy a $165 contract. The ticket must not quietly
    drop the sizing note and imply it can — it has to say it cannot."""
    from predict import ticket
    t = {"symbol": "^XSP", "tradable": False, "reasons": ["no budget"],
         "direction": {"side": "CALL", "prob_up": 0.65, "source": "model"},
         "bid": {"action": "quote", "limit_x100": 165, "mid_x100": 160,
                 "never_above_x100": 175, "spread_pct": 6.1,
                 "expiry": "2026-12-26", "strike": 743},
         "exit": {"action": "no_plan", "reasons": ["no bid"]},
         "qty_affordable": int(100.0 / 165.0)}
    assert t["qty_affordable"] == 0
    assert "0 contracts affordable" in ticket.ticket_line(t)


def test_max_loss_pct_absent_when_no_quote(monkeypatch):
    """A SKIP or a missing bid has no limit_x100, so there's no sizing or
    max-loss to render — and the ticket should omit the notes rather than
    print "0% of account"."""
    from predict import config, ticket
    monkeypatch.setattr(config, "ACCOUNT_SIZE", 200.0)
    t = {"symbol": "^XSP", "tradable": False, "reasons": ["coin flip"],
         "direction": {"side": "CALL", "prob_up": 0.50, "source": "model"},
         "bid": {"action": "no_quote", "reasons": ["no chain"]},
         "exit": {"action": "no_plan", "reasons": ["no bid"]}}
    line = ticket.ticket_line(t)
    assert "% of account" not in line
    assert "contract" not in line


def test_account_size_setting_readable(tmp_path, monkeypatch):
    """The setting defaults from config but the Settings page can override it
    without a restart."""
    from predict import settings
    p = tmp_path / "settings.json"
    monkeypatch.setattr(settings, "SETTINGS_FILE", p)
    settings.save({"predict": {"account_size": 500.0}})
    assert settings.load()["predict"]["account_size"] == 500.0


# ------------------------------------------------ the date the daily bar carries


def test_fetch_quote_dates_its_newest_daily_bar(monkeypatch):
    """The prior_close check in _live_spot compares last_bar_date against today.
    If fetch_quote never sets it the check silently never fires and Thursday's
    close goes back to being printed as a live quote — every test above stubs
    fetch_quote, so none of them would notice."""
    import pandas as pd

    from predict import data

    # stamped at midnight in the exchange zone, which is how yfinance serves a
    # daily bar — the raw .date() is the session date and must survive untouched
    idx = pd.date_range("2026-12-21", periods=6, freq="D",
                        tz="America/New_York")
    hist = pd.DataFrame({"Close": [730.0, 731.0, 734.92, 731.81, 737.84, 743.09]},
                        index=idx)

    class _FI:
        last_price = 743.09
        previous_close = 743.09
        open = None
        day_high = None
        day_low = None
        year_high = 784.45
        year_low = 631.69
        market_state = None
        currency = "USD"

    class _T:
        fast_info = _FI()

        def history(self, period=None, interval=None):
            return hist

    monkeypatch.setattr(data.yf, "Ticker", lambda s: _T())
    q = data.fetch_quote("^XSP")
    assert q["last_bar_date"] == "2026-12-26"
    assert q["recent_closes_1mo"][-1] == 743.09


def test_the_ticket_reports_how_far_a_sigma_day_moves_the_premium():
    """THE SPREAD IS NOT THE RISK, and the ticket was showing only the spread.

    Massive's real daily bars for O:XSP261228C00743000 on 2026-12-24 put the
    743 call's high at 2.28 and its low at 0.84 on 1,098 contracts — a range of
    90% of the 1.60 close, and 76% to 115% across five sessions. The chain that
    produced the ticket quoted a 5% spread beside that. So the instruction
    "limit at the mid, never above the ask" has an outcome that varies by most
    of the premium, and a trader shown only the spread cannot see it.

    The 1-sigma move of the option is the honest scale for it, and the ticket
    already computes one: ATM_DELTA times 1 sigma of spot, in dollars."""
    b = ticket.bid("CALL", CHAIN, 740.0, CFG, 0.50)
    assert b["action"] == "quote"
    gain = ticket.ATM_DELTA * (0.50 / 100.0 * 740.0) * 100      # 1-sigma, $/ct
    assert b["gain_x100"] == round(gain)
    assert b["swing_pct"] == round(gain / b["limit_x100"] * 100)
    # the spread is still reported — it is the cost of crossing, a different
    # question — but it is no longer the only uncertainty on the line
    assert b["spread_pct"] == pytest.approx(7.7)


def test_a_premium_the_sigma_move_exceeds_is_flagged_in_the_numbers():
    """At the levels actually quoted on 2026-12-28 the 1-sigma move of the
    contract was larger than the contract costs, which means the take-profit and
    cut levels in step 3 sit inside the noise. The number has to say so rather
    than the ticket quietly presenting both as achievable."""
    tight = {"symbol": "^XSP", "expiry": "2026-12-28", "source": "yahoo-chain",
             "fetched_at": "2026-12-28T14:30:00+00:00", "rows": [
                 {"strike": 743.0, "side": "call", "bid": 0.60, "ask": 0.61,
                  "volume": 2262}]}
    b = ticket.bid("CALL", tight, 743.09, CFG, 0.688)
    assert b["action"] == "quote"
    assert b["limit_x100"] == 60                       # the mid, in cents
    assert b["swing_pct"] > 100                        # 1 sigma > the premium
    # and the same contract's quoted spread is tiny beside that
    assert b["spread_pct"] < 2.0


def test_no_sigma_means_no_swing_figure_rather_than_a_zero():
    """Without a vol there is no 1-sigma move, and printing "0% of the premium"
    would read as a statement that the contract cannot move."""
    b = ticket.bid("CALL", CHAIN, 740.0, CFG, None)
    assert b["action"] == "quote"
    assert b["gain_x100"] is None
    assert b["swing_pct"] is None
