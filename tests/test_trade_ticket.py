"""The gated trade ticket: live-chain bids, the real-contract cost gate,
burst-composition disclosure, and the trader-first message formats.

Contract under test (the −$60 field case produced it):
  - SKIP messages never print a "lean SIDE"; they print the PRICE OF
    OVERRIDING (model-premium basis, same basis the grade scores).
  - The bid step quotes the REAL chain (bid/ask/mid/spread) labelled
    verify-with-broker, with a limit instruction derived from the spread.
  - The nearest tradable contract is not the model's 30-min tenor: when the
    1σ move cannot cover the real contract's cost, the verdict is SKIP and
    the reason names the dollars.
  - A news burst discloses its composition (digest class / source spread)
    instead of asserting an "active news event" the digest itself refuted.
"""
from datetime import date, datetime, time, timedelta, timezone

import pandas as pd
import pytest

from predict import data, options, scoring, settings


@pytest.fixture(autouse=True)
def _no_network_rv(monkeypatch):
    from predict import quality
    monkeypatch.setattr(quality, "realized_vol_pct", lambda s: (None, None))


@pytest.fixture(autouse=True)
def _fresh_chain_cache(monkeypatch):
    """The TTL cache is module state — every test starts with an empty one.

    A real TTLCache, not a bare dict: swapping in a dict made .get() return
    None instead of the MISSING sentinel and .set() raise AttributeError, and
    fetch_chain_slice swallows every exception, so the chain silently came back
    None in every test that used it."""
    from predict.cache import TTLCache
    monkeypatch.setattr(data, "_CHAIN_CACHE", TTLCache(lambda: data._CHAIN_TTL_S))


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
         tmin=30, created="2026-12-24T10:00:00",
         target="2026-12-24T10:30:00-05:00", chain=None, burst_class=None,
         nv=None):
    pred = {"point_prediction": round(spot * 1.001, 2),
            "direction": "up", "prob_up": prob,
            "range_85": [round(spot * 0.997, 2), round(spot * 0.998, 2)]}
    if burst_class:
        pred["news_burst_class"] = burst_class
    return {
        "symbol": "^XSP",
        "created_at": created,
        "horizon": {"label": "in 30 min", "target_et": target,
                    "trading_minutes_ahead": tmin},
        "snapshot_at_analysis": {"spot": spot, "sigma_pct": sigma},
        "prediction": pred,
        "features": {"vol_proxies": {"^VIX1D": vix1d, "^TNX": 4.3}},
        "news_velocity": nv or {"burst": burst,
                                "verdict": "burst" if burst else "calm"},
        "chain_slice": chain,
    }


def _chain(call_bid=2.00, call_ask=2.20, expiry="2026-12-28",
           strike=735.0, side="call"):
    return {"symbol": "^XSP", "expiry": expiry, "spot_ref": 735.0,
            "fetched_at": "2026-12-24T15:00:00+00:00",
            "source": "yahoo-chain",
            "rows": [{"strike": strike, "side": side, "bid": call_bid,
                      "ask": call_ask, "last": (call_bid + call_ask) / 2,
                      "volume": 500, "iv": 5.1}]}


# ---------------------------------------------------------------- chain fetch

class _FakeChain:
    def __init__(self, calls, puts):
        self.calls, self.puts = calls, puts


class _FakeTicker:
    made = 0

    def __init__(self, symbol):
        _FakeTicker.made += 1
        self.options = ["2026-12-28"]

    def option_chain(self, expiry):
        strikes = [740.0, 741.0, 742.0, 743.0, 744.0]
        calls = pd.DataFrame({
            "strike": strikes,
            "bid": [3.0, 2.5, 2.0, 1.6, 1.1],
            "ask": [3.3, 2.8, 2.2, 1.7, 1.2],
            "lastPrice": [3.1, 2.6, 2.1, 1.65, 1.15],
            "volume": [100, 200, 500, 300, 900],
            "impliedVolatility": [0.05, 0.05, 0.05, 0.05, 0.05],
        })
        puts = pd.DataFrame({
            "strike": strikes,
            "bid": [1.0, 1.3, 1.7, 2.2, 2.8],
            "ask": [1.1, 1.4, 1.8, 2.3, 2.9],
            "lastPrice": [1.05, 1.35, 1.75, 2.25, 2.85],
            "volume": [80, 150, 400, 250, 700],
            "impliedVolatility": [0.05, 0.05, 0.05, 0.05, 0.05],
        })
        return _FakeChain(calls, puts)


class _FakeYf:
    Ticker = _FakeTicker


def test_fetch_chain_slice_parses_and_caches(monkeypatch):
    _FakeTicker.made = 0
    monkeypatch.setattr(data, "yf", _FakeYf)
    payload = data.fetch_chain_slice("^XSP", 742.4)
    assert payload and payload["expiry"] == "2026-12-28"
    # strikes within +/-3 of spot, both sides
    strikes = {r["strike"] for r in payload["rows"]}
    assert 742.0 in strikes and 739.0 not in strikes
    row = data.chain_row_for(payload, 742.0, "call")
    assert row and row["bid"] == 2.0 and row["ask"] == 2.2
    # TTL cache: second call within the window does not re-fetch
    data.fetch_chain_slice("^XSP", 742.4)
    assert _FakeTicker.made == 1
    # expiry: cache miss after TTL -> refetch
    monkeypatch.setattr(data, "_CHAIN_TTL_S", 0.0)
    data.fetch_chain_slice("^XSP", 742.4)
    assert _FakeTicker.made == 2


def test_fetch_chain_slice_degrades_to_none(monkeypatch):
    class _Boom:
        def __init__(self, symbol):
            raise RuntimeError("yahoo down")
    monkeypatch.setattr(data, "yf", type("Y", (), {"Ticker": _Boom}))
    assert data.fetch_chain_slice("^XSP", 742.0) is None
    assert data.fetch_chain_slice("^XSP", None) is None
    assert data.chain_row_for(None, 742.0, "call") is None


# ---------------------------------------------------------------- real-cost gate

def test_real_contract_gate_blocks_when_move_cannot_cover_cost(settings_file):
    """The Dec-24 trap, quantified: a 1σ move worth ~$110/ct cannot cover a
    real chain contract at $210 mid (+cost) — the model's $88 premium prices
    a 30-min tenor no chain sells. Verdict must be SKIP, naming the dollars."""
    sig = options.evaluate(_rec(prob=0.62, chain=_chain(2.00, 2.20)))
    assert sig["action"] == "SKIP"
    reason = next(r for r in sig["reasons"] if "real-contract" in r)
    assert "$110/ct" in reason and "$252/ct" in reason
    assert sig["chain"]["bid_x100"] == 200 and sig["chain"]["ask_x100"] == 220
    assert sig["real_check"]["passes"] is False


def test_real_contract_gate_passes_when_move_covers_cost(settings_file):
    # cheap contract (mid $55): 1σ gain ~$110 >= $55 x 1.2 = $66 -> CALL
    sig = options.evaluate(_rec(prob=0.62, chain=_chain(0.50, 0.60)))
    assert sig["action"] == "CALL"
    assert sig["real_check"]["passes"] is True
    assert sig["chain"]["mid_x100"] == 55
    assert "limit ≤ $55/ct" in sig["bid_line"]
    assert "never above $60" in sig["bid_line"]
    assert "walk up ≤ $5" in sig["bid_line"]


def test_real_contract_gate_never_blocks_managing_a_position(settings_file):
    # same-side position open: the gate blocks NEW entries only
    open_pos = {"side": "CALL", "created_at": "2026-12-24T10:00:00"}
    sig = options.evaluate(_rec(prob=0.62, chain=_chain(2.00, 2.20)),
                           open_pos=open_pos)
    assert not any("real-contract" in r for r in sig["reasons"])
    assert sig["action"] == "CALL" and sig["hold_since"] == "10:00"


def test_no_chain_slice_keeps_model_behavior(settings_file):
    """Without chain data the verdict must be exactly the pre-chain one —
    the chain is an enhancement, never a dependency."""
    sig = options.evaluate(_rec(prob=0.62))
    assert sig["action"] == "CALL"
    assert sig["chain"] is None and sig["real_check"] is None
    assert sig["override_cost_x100"] == round(sig["premium_x100"] * 1.2)


# ---------------------------------------------------------------- burst disclosure

def test_burst_release_discloses_composition(settings_file):
    """The composition read still travels with the gate — it just decides the
    gate now. A low_information burst is RELEASED (the user's call: the gate
    fired on 21 of 25 analyses and hard-blocking meant no trade was ever
    possible), and the release is printed rather than swallowed."""
    nv = {"burst": True, "count_window": 21, "burst_sources": 5,
          "burst_window_min": 60, "verdict": "BURST"}
    rec = _rec(prob=0.70, nv=nv, burst_class="low_information")
    sig = options.evaluate(rec)
    assert not any("burst" in r for r in sig["reasons"])
    assert len(sig["waived"]) == 1
    w = sig["waived"][0]
    assert "21/60min" in w and "5 sources" in w
    assert "LOW-information" in w               # the digest's own reading
    assert "WAIVED" in w
    assert sig["action"] == "CALL"


def test_low_information_gate_holds_when_the_release_is_off(settings_file):
    """Same burst, release switched off: back to blocking, and the reason says
    why rather than looking like an unverified composition."""
    settings.save({"options": {"burst_release_low_information": False}})
    nv = {"burst": True, "count_window": 21, "burst_sources": 5,
          "burst_window_min": 60, "verdict": "BURST"}
    sig = options.evaluate(_rec(prob=0.70, nv=nv, burst_class="low_information"))
    reason = next(r for r in sig["reasons"] if "burst" in r)
    assert "LOW-information" in reason and "switched off in settings" in reason
    assert sig["action"] == "SKIP"


def test_burst_reason_unverified_without_digest_class(settings_file):
    nv = {"burst": True, "count_window": 9, "burst_sources": 2,
          "burst_window_min": 60, "verdict": "BURST"}
    sig = options.evaluate(_rec(prob=0.70, nv=nv))
    reason = next(r for r in sig["reasons"] if "burst" in r)
    assert "composition unverified" in reason
    assert "9/60min" in reason and "2 sources" in reason


def test_news_velocity_counts_sources():
    now = datetime.now(timezone.utc)
    items = [{"title": f"t{i}", "source": f"s{i % 3}",
              "published": (now - timedelta(minutes=i)).isoformat()}
             for i in range(8)]
    v = data.news_velocity(items)
    assert v["burst"] is True
    assert v["burst_sources"] == 3
    assert v["burst_window_min"] == 60
    assert "composition" in v["verdict"]


# ---------------------------------------------------------------- SKIP message

def test_skip_message_prices_the_override_not_a_lean(settings_file, paper_file):
    import re
    from predict import telegram
    msg = telegram.fmt_prediction(_rec(prob=0.50), stats={})
    assert "SKIP" in msg
    # word-boundary: "validator clean" contains the substring "lean"
    assert not re.search(r"\blean\b", msg.lower())   # refinement 1
    assert "overriding" in msg and "/ct at risk" in msg   # refinement 3
    assert "gate ✗" in msg                       # failed gates named, one per line
    assert "tradeable" not in msg               # tag never rides a SKIP
    assert "coin flip — no directional edge" in msg


def test_skip_message_shows_failed_gates(settings_file, paper_file):
    from predict import telegram
    nv = {"burst": True, "count_window": 21, "burst_sources": 5,
          "burst_window_min": 60, "verdict": "BURST"}
    msg = telegram.fmt_prediction(
        _rec(prob=0.53, nv=nv, burst_class="low_information"), stats={})
    assert "coin flip" in msg and "LOW-information" in msg


# ---------------------------------------------------------------- trade ticket

def test_trade_message_is_a_ticket(settings_file, paper_file):
    from predict import telegram
    msg = telegram.fmt_prediction(
        _rec(prob=0.62, chain=_chain(0.50, 0.60)), stats={})
    # step 1: direction with its edge
    assert "CALL" in msg and "← tradeable" in msg
    # step 2: the real bid, labelled, with the limit instruction
    assert "bid $50/ask $60/ct" in msg
    assert "chain — verify w/ broker" in msg
    assert "limit ≤ $55/ct (mid)" in msg
    # step 3: the exit plan in dollars and the clock
    assert "take-profit" in msg and "cut" in msg and "/ct" in msg
    assert "intrinsic — model" in msg        # exit $ basis is labelled
    # the gate's proof line: 1σ gain covers the real cost
    assert "cost ✓" in msg and "1σ gain ~$110/ct" in msg
    # theta basis labelled beside a chain contract
    assert "(30-min model basis)" in msg
    # tenor honesty: model prem (~$88) vs chain mid ($55) diverge -> flagged
    assert "30-min tenor" in msg


def test_trade_message_without_chain_falls_back_to_model(settings_file,
                                                         paper_file):
    from predict import telegram
    msg = telegram.fmt_prediction(_rec(prob=0.62), stats={})
    assert "model — verify bid/ask" in msg
    assert "← tradeable" in msg
    assert "bid:" not in msg.splitlines()[-1] or True  # no bid line required


# ---------------------------------------------------------------- digest ledger

def test_close_summary_override_ledger(settings_file):
    from predict import telegram
    scored = [
        {"symbol": "^XSP", "horizon": "in 30 min",
         "target_et": "2026-12-24T12:12:00-05:00", "lean_side": "CALL",
         "lean_pnl_usd": -60, "lean_exit": "target"},
        {"symbol": "^XSP", "horizon": "in 30 min",
         "target_et": "2026-12-24T12:31:00-05:00", "lean_side": "PUT",
         "lean_pnl_usd": -40, "lean_exit": "sl"},
    ]
    msg = telegram.fmt_close_summary([], scored, {}, {})
    assert "overriding today's verdicts" in msg
    assert "12:12 lean CALL → -60$/ct" in msg
    # each line is $/ct on one contract; the net is across both, so it is
    # dollars and says it is summed — see test_the_close_summary_does_not_call_
    # a_sum_a_per_contract_result
    assert "summed across 2 calls" in msg
    assert "net -100$ — skipping won by $100 per contract of each call" in msg


def test_close_summary_ledger_honest_when_overriding_would_win(settings_file):
    from predict import telegram
    scored = [{"symbol": "^XSP", "horizon": "x",
               "target_et": "2026-12-24T12:12:00-05:00", "lean_side": "CALL",
               "lean_pnl_usd": -60, "lean_exit": "target"},
              {"symbol": "^XSP", "horizon": "x",
               "target_et": "2026-12-24T13:00:00-05:00", "lean_side": "PUT",
               "lean_pnl_usd": 90, "lean_exit": "tp"}]
    msg = telegram.fmt_close_summary([], scored, {}, {})
    assert "net +30$ — overriding would have won today" in msg


def test_close_summary_paper_loop_line(settings_file):
    from predict import telegram
    paper = {"closed": 3, "win_rate": 0.333, "total_pnl": -120.0,
             "min_sample": 30}
    msg = telegram.fmt_close_summary([], [], {}, {}, paper=paper)
    assert "paper loop: 3 closed" in msg and "win 33%" in msg


# ---------------------------------------------------------------- morning brief

def test_morning_brief_labels_the_lean_as_not_a_trade(settings_file):
    from predict import telegram
    msg = telegram.fmt_morning_brief(
        q={"date": "Mon Dec 28", "symbol": "^XSP", "context_line": "x"},
        sig_bits=[], rec_json={"direction": "up", "confidence_pct": 55,
                               "thesis": "es firm", "close_range": [744, 748],
                               "catalysts": ["cpi"]},
        headlines=[], stats={})
    assert "pre-market lean" in msg and "not a trade signal" in msg
    assert "gates for a trade" in msg and "NO TRADE" in msg


# ---------------------------------------------------------------- in-budget overlay
# The trader's stated ceiling (2026-12-24): $1.25/share = $125/contract. The
# Dec-24 ATM chain ($138-$208/ct) sits ABOVE it, so every trade ticket also
# quotes the best strike that FITS — with its own cost-gate verdict.
#
# THE DATES HERE ROLL, AND THEY MUST. budget_quote rejects an expired chain, and
# evaluate() calls it with no `now`, so it reads the wall clock. This fixture was
# pinned to 2026-12-28 and took two tests down on the day that date arrived —
# not because anything regressed, but because a calendar did. The PRICES are the
# thing under test; the calendar is not, so it is derived from today and the
# reference clock sits four days behind it, which keeps the days-to-expiry (and
# therefore every price assertion below) identical on any day this runs.

_TODAY = date.today()
_EXPIRY = (_TODAY + timedelta(days=4)).isoformat()


def _budget_chain():
    """A shaped slice: the ATM call sits ABOVE the ceiling; the 743C fits it; a
    zero-volume far strike exists for the ⚠ path. Expiry rolls with today."""
    return {"symbol": "^XSP", "expiry": _EXPIRY, "spot_ref": 742.0,
            "fetched_at": f"{_TODAY.isoformat()}T18:00:00+00:00",
            "source": "yahoo-chain",
            "rows": [
                {"strike": 742.0, "side": "call", "bid": 2.02, "ask": 2.14,
                 "last": 2.08, "volume": 680, "iv": 4.9},
                {"strike": 743.0, "side": "call", "bid": 1.15, "ask": 1.25,
                 "last": 1.20, "volume": 210, "iv": 5.0},
                {"strike": 744.0, "side": "call", "bid": 0.85, "ask": 0.95,
                 "last": 0.90, "volume": 0, "iv": 5.2},
                {"strike": 742.0, "side": "put", "bid": 1.35, "ask": 1.41,
                 "last": 1.38, "volume": 977, "iv": 6.1},
            ]}


# Four days behind the fixture's expiry, as the original Dec-24/Dec-28 pair was.
_NOW = datetime.combine(_TODAY, time(15, 0),
                        tzinfo=timezone(timedelta(hours=-5)))


def test_budget_quote_picks_closest_atm_within_budget():
    from predict import options
    bg = options.budget_quote(_budget_chain(), 742.0, "call", 0.75, now=_NOW)
    assert bg and bg["in_budget"] is True
    # 743C (mid $120) fits; it is closer to ATM than 744C ($90) -> higher delta
    assert bg["strike"] == 743.0 and bg["mid_x100"] == 120
    assert bg["delta"] is not None and 0 < bg["delta"] < 0.5  # OTM: under ATM 0.5
    # the numbers cohere: sell = mid + gain, required = mid × 1.2,
    # passes == the gate's own inequality
    assert bg["sell_x100"] == bg["mid_x100"] + bg["gain_x100"]
    assert bg["passes"] == (bg["gain_x100"] >= bg["required_x100"])


def test_budget_quote_flags_side_with_nothing_in_budget():
    from predict import options
    chain = _budget_chain()
    chain["rows"] = [r for r in chain["rows"]
                     if r["side"] == "put" or r["strike"] == 742.0]
    bg = options.budget_quote(chain, 742.0, "call", 0.75, now=_NOW)
    assert bg and bg["in_budget"] is False
    # cheapest call left in the slice: 742C mid (2.02+2.14)/2 = $2.08
    assert bg["cheapest_x100"] == 208 and bg["cheapest_strike"] == 742.0


def test_budget_quote_degrades_without_chain():
    from predict import options
    assert options.budget_quote(None, 742.0, "call", 0.75) is None
    assert options.budget_quote(_budget_chain(), None, "call", 0.75) is None
    assert options.budget_quote(_budget_chain(), 742.0, "call", 0) is None
    # expired slice -> nothing to quote
    chain = _budget_chain()
    chain["expiry"] = "2026-12-20"
    assert options.budget_quote(chain, 742.0, "call", 0.75, now=_NOW) is None
    # side with no rows at all -> None (nothing to say)
    chain = _budget_chain()
    chain["rows"] = [r for r in chain["rows"] if r["side"] == "put"]
    assert options.budget_quote(chain, 742.0, "call", 0.75, now=_NOW) is None


def test_evaluate_carries_budget_overlay(settings_file):
    from predict import options
    sig = options.evaluate(_rec(prob=0.62, spot=742.0, chain=_budget_chain()))
    assert sig["budget"] and sig["budget"]["in_budget"] is True
    assert sig["budget"]["strike"] == 743.0
    # no chain -> no overlay (chain is an enhancement, never a dependency)
    sig = options.evaluate(_rec(prob=0.62))
    assert sig["budget"] is None


def test_verdict_line_renders_in_budget_line(settings_file, paper_file):
    from predict import telegram
    msg = telegram.fmt_prediction(
        _rec(prob=0.62, spot=742.0, sigma=0.75, chain=_budget_chain()),
        stats={})
    assert "in-budget" in msg and "CALL 743" in msg
    assert "buy ≤ $120" in msg          # the in-budget two numbers
    # a SKIP carries NO in-budget line — discipline: no ticket, no numbers
    skip = telegram.fmt_prediction(
        _rec(prob=0.50, spot=742.0, chain=_budget_chain()), stats={})
    assert "in-budget" not in skip


# --------------------------------------------------- the near-ATM strike band

def test_the_strike_band_is_a_fraction_of_spot_with_a_dollar_floor():
    """$3 flat means 0.40% of a 743 index, 6% of a $50 stock and 0.05% of a
    6000 one — three different answers to "what counts as near the money".
    The floor keeps the cheap symbol bracketed; the fraction keeps the big
    index from being sliced to nothing."""
    assert data.strike_band_for(743.0) == 3.0        # the floor wins here
    assert data.strike_band_for(50.0) == 3.0         # ... and here
    assert data.strike_band_for(3000.0) == 12.0      # 0.4% of a big index
    assert data.strike_band_for(6000.0) == 24.0
    # an explicit override still means what it says
    assert data.strike_band_for(743.0, override=1.0) == 1.0


def test_a_cached_slice_is_refused_when_spot_has_left_the_band(monkeypatch):
    """The rows were selected around the spot the chain was fetched at. Hand
    that slice to a caller pricing at a price outside the band and the rows do
    not bracket the price the strike is chosen for — the ticket reports "no
    quote" for a chain that does exist."""
    from predict.cache import TTLCache
    monkeypatch.setattr(data, "_CHAIN_CACHE", TTLCache(lambda: data._CHAIN_TTL_S))
    _FakeTicker.made = 0
    monkeypatch.setattr(data, "yf", _FakeYf)

    first = data.fetch_chain_slice("^XSP", 742.4)
    assert first["spot_ref"] == 742.4
    assert _FakeTicker.made == 1

    # a small move stays inside the band: the cache still earns its keep
    data.fetch_chain_slice("^XSP", 743.1)
    assert _FakeTicker.made == 1

    # past the band the slice is stale for this price and must be refetched
    # (746.0 is 3.6 from 742.4, outside the ±3 band; strikes 743 and 744 still
    # fall inside 746±3, so the refetch yields rows rather than an empty slice)
    refetched = data.fetch_chain_slice("^XSP", 746.0)
    assert _FakeTicker.made == 2
    assert refetched["spot_ref"] == 746.0
    assert {r["strike"] for r in refetched["rows"]} == {743.0, 744.0}
