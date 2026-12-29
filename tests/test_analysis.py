"""The market-charge panel.

The ticket answers *how*; this answers *should*, and the honest answer to
*should* is that no edge has been demonstrated. So most of what is pinned here
is what the panel refuses to claim: that it never upgrades to a recommendation,
that it quotes both sides even on a SKIP day, and that a favourable number is
not dressed up as an edge.
"""
from __future__ import annotations

import pytest

from predict import analysis


def tk(*, action="SKIP", side=None, spot=740.0, sigma_pct=0.677,
       prob_up=0.52):
    return {
        "symbol": "^XSP",
        "generated_at": "2026-12-28T10:05:26-05:00",
        "session_date": "2026-12-28",
        "tradable": action != "SKIP",
        "spot": spot,
        "sigma_pct": sigma_pct,
        "direction": {"action": action, "side": side, "prob_up": prob_up,
                      "confidence": "medium", "expected_move_pct": sigma_pct,
                      "vix1d": 11.19, "reasons": []},
        "bid": {"action": "no-quote", "reasons": []},
    }


def rows(call_bid=1.08, call_ask=1.11, put_bid=1.24, put_ask=1.26,
         call_iv=8.19, put_iv=7.08):
    return {
        "expiry": "2026-12-28", "spot_ref": 740.0, "source": "yahoo-chain",
        "fetched_at": "2026-12-28T15:05:21+00:00",
        "rows": [
            {"side": "call", "strike": 739.0, "bid": call_bid,
             "ask": call_ask, "iv": call_iv, "volume": 1261},
            {"side": "put", "strike": 739.0, "bid": put_bid,
             "ask": put_ask, "iv": put_iv, "volume": 2081},
        ],
    }


@pytest.fixture
def wired(monkeypatch):
    """Pin the ticket and the chain. analysis imports both inside build(), so
    patching the modules is what reaches it."""
    from predict import data, options, ticket

    state = {"tk": tk(), "chain": rows()}
    monkeypatch.setattr(ticket, "build", lambda s: state["tk"])
    monkeypatch.setattr(data, "fetch_chain_slice",
                        lambda s, spot: state["chain"])
    monkeypatch.setattr(options, "_cfg", lambda: {"cost_pct": 20.0})
    return state


def test_the_sigma_is_annualized_so_it_can_sit_beside_the_quoted_iv(wired):
    # 0.677% per session, 252 sessions a year. Without this the app's number
    # and the exchange's are different units and the gap is meaningless.
    assert analysis.annualize(0.677) == round(0.677 * 252 ** 0.5, 2)
    assert analysis.annualize(None) is None


def test_it_never_claims_an_edge(wired):
    out = analysis.build("^XSP")
    assert out["edge_proven"] is False
    # and not merely false on a bad day — the chain here is one where every
    # number looks favourable, and the claim still does not appear
    assert out["charge"]["CALL"]["covers"] is True
    assert out["edge_proven"] is False


def test_both_sides_are_quoted_even_when_the_day_is_a_skip(wired):
    """The whole point of the panel. A SKIP day is when the trader most needs
    to know what the market is charging, so the charge cannot be gated on the
    direction the ticket already refused to give."""
    wired["tk"] = tk(action="SKIP", side=None)
    out = analysis.build("^XSP")
    assert out["tradable"] is False
    assert out["charge"]["CALL"]["mid_x100"] == 110
    assert out["charge"]["PUT"]["mid_x100"] == 125
    assert out["stance"] == "priced_no_edge"


def test_the_charge_is_the_mid_grossed_up_by_the_friction_allowance(wired):
    wired["tk"] = tk(action="CALL", side="CALL", sigma_pct=0.0)
    out = analysis.build("^XSP")
    c = out["charge"]["CALL"]
    # 108 and 111 average to 109.5; the display rounds to 110 but the cost
    # basis keeps the unrounded mid, so the two must not be confused.
    assert c["mid_x100"] == 110
    assert c["required_x100"] == round(109.5 * 1.2)
    assert c["friction_pct"] == 20.0


def test_a_contract_the_sigma_move_cannot_pay_for_is_flagged(wired):
    """A wide, expensive quote against a tiny sigma: the shortfall must show
    as a number, not as a verdict the reader has to reconstruct."""
    wired["tk"] = tk(action="CALL", side="CALL", sigma_pct=0.01)
    out = analysis.build("^XSP")
    c = out["charge"]["CALL"]
    assert c["covers"] is False
    assert c["shortfall_x100"] > 0
    assert c["sigma_gain_x100"] < c["required_x100"]


def test_no_sigma_means_no_cover_claim_rather_than_a_zero(wired):
    """gain of 0 would make every contract 'uncoverable' and read as a
    measurement. Absent sigma is absent information."""
    wired["tk"] = tk(action="CALL", side="CALL", sigma_pct=None)
    out = analysis.build("^XSP")
    c = out["charge"]["CALL"]
    assert c["sigma_gain_x100"] is None
    assert c["covers"] is False


def test_the_market_iv_comes_from_the_quote_not_from_the_model(wired, monkeypatch):
    """Solved from the bid and ask, never copied from the chain's IV column."""
    from predict import options
    monkeypatch.setattr(options, "market_iv", lambda *a, **k: {"iv_pct": 6.6})
    wired["tk"] = tk(action="CALL", side="CALL")
    out = analysis.build("^XSP")
    assert out["charge"]["CALL"]["market_iv_pct"] == 6.6
    assert out["vol"]["sides"]["CALL"]["market_iv_pct"] == 6.6


def test_an_app_forecast_above_the_market_is_not_offered_as_a_discount(wired):
    """The tempting misreading. The app says 10.75% annualized, the market
    charges 8.19%: the conclusion is NOT 'buy the cheap contract', because the
    trader pays the market's number and only profits if IV then rises."""
    wired["tk"] = tk(action="CALL", side="CALL", sigma_pct=0.677)
    out = analysis.build("^XSP")
    note = out["vol"]["note"]
    assert "MORE vol" in note
    assert "you pay the market's IV" in note


def test_a_forecast_within_a_point_of_the_market_is_called_what_it_is(wired, monkeypatch):
    from predict import options
    monkeypatch.setattr(options, "market_iv", lambda *a, **k: {"iv_pct": 8.19})
    # 0.1588% x sqrt(252) = 2.52 ... pick sigma so the annualized figure
    # lands within 1pp of the 8.19 the fixture quotes.
    wired["tk"] = tk(action="CALL", side="CALL", sigma_pct=0.52)
    out = analysis.build("^XSP")
    assert abs(out["vol"]["gap_pp"]) < 1.0
    assert "restating the market's vol" in out["vol"]["note"]


def test_a_market_charging_more_than_the_model_says_is_named(wired):
    wired["tk"] = tk(action="CALL", side="CALL", sigma_pct=0.20)
    out = analysis.build("^XSP")
    assert out["vol"]["gap_pp"] < 0
    assert "richer than this app's model expects" in out["vol"]["note"]


def test_no_chain_leaves_the_panel_saying_so_rather_than_inventing_a_price(
        wired):
    wired["chain"] = None
    out = analysis.build("^XSP")
    assert out["charge"] is None
    assert out["stance"] == "unpriceable"
    assert "read it there" in out["stance_note"]
    assert out["vol"]["gap_pp"] is None


def test_a_one_sided_quote_is_not_a_price(wired):
    wired["chain"] = rows(call_bid=None, call_ask=None)
    out = analysis.build("^XSP")
    assert out["charge"]["CALL"] is None
    assert out["charge"]["PUT"] is not None
    assert out["stance"] == "priced_no_edge"


def test_the_strike_taken_is_the_nearest_to_spot_on_each_side(wired):
    wired["chain"] = {
        "expiry": "2026-12-28", "spot_ref": 740.0, "source": "x",
        "fetched_at": "x",
        "rows": [
            {"side": "call", "strike": 735.0, "bid": 3.0, "ask": 3.2,
             "iv": 9.0, "volume": 1},
            {"side": "call", "strike": 741.0, "bid": 1.0, "ask": 1.1,
             "iv": 8.0, "volume": 1},
            {"side": "put", "strike": 739.0, "bid": 1.2, "ask": 1.3,
             "iv": 7.0, "volume": 1},
        ],
    }
    out = analysis.build("^XSP")
    assert out["charge"]["CALL"]["strike"] == 741.0
    assert out["charge"]["PUT"]["strike"] == 739.0


def test_the_evidence_cited_is_static_and_sourced(wired):
    """These come from investigations, not from a live call. They must not
    appear to move with the market, and each must name where it came from."""
    a, b = analysis.build("^XSP"), analysis.build("^XSP")
    assert a["evidence"] == b["evidence"]
    # non-empty and covering all three findings — an empty list would pass a
    # bare "every item is well formed" loop, which is not what is being checked
    assert len(a["evidence"]) == 3
    for e in a["evidence"]:
        assert e["claim"] and e["detail"] and e["source"]
    joined = " ".join(e["claim"] for e in a["evidence"])
    assert "Buying index vol has not paid" in joined
    assert "The quoted spread is not the fill risk" in joined
    assert "not calibrated to this account" in joined


def test_the_ticket_carries_the_iv_it_is_charging_for():
    """The analysis panel reads the IV off the chain row. The ticket is where
    that row is turned into a number, so the field has to survive the trip."""
    from predict import ticket
    import inspect
    src = inspect.getsource(ticket.bid)
    assert '"iv": row.get("iv")' in src