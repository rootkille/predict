"""Tests for scripts/backtest_vol_premium.py — the implied-vs-realized test.

Two failures shaped this file, and both were in the script rather than the idea.

The first priced the straddle with a DAILY sigma handed to a function that
expects an ANNUAL one. bsm applies sqrt(t) itself, so the vol index had to go in
exactly as published. Dividing by sqrt(252) as well shrank the premium by about
a factor of 16 and made every straddle look free — a report that would have
concluded the market gives away one-day volatility.

The second compared a mean ABSOLUTE move against an implied SIGMA. For a normal
E|X| = 0.798 sigma, so that comparison reads 0.80 as a 20% variance risk
premium that is nothing but the constant. The sigma-scale quantity is the
root-mean-square.

The test that matters most is the look-ahead guard. A vol index for day t is
published at t's close, so a trade entered on day t must be priced on day t-1's
figure. Reading the trading day's own vol would make the whole report about
information the trader could not have had.
"""
from __future__ import annotations

import importlib.util
import math
import pathlib
import re
import sys
from datetime import date

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def vp():
    path = ROOT / "scripts" / "backtest_vol_premium.py"
    spec = importlib.util.spec_from_file_location("vp_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- the tenor

def test_the_straddle_is_priced_off_an_annual_vol(vp):
    """The factor-of-16 bug, pinned on magnitude as well as on agreement.

    Two independent routes to the same number: bsm, and the 0.8 x S x period
    sigma identity written out by hand. Their agreeing is evidence; either one
    agreeing with itself is not.
    """
    spot, vix, hold = 7430.0, 17.0, vp.SESSION_MIN
    cost = vp.straddle_cost(spot, vix, hold)
    ident = vp.atm_identity(spot, vix, hold)
    # A 1% band, measured: over spot 500-7430, VIX 9-70 and every holding period
    # the two routes agree to within 0.06%, and the residual is the drift and
    # discounting term. A band loose enough to admit the textbook 0.8 in place of
    # 2 x phi(0) also admitted a 25% error in the constant.
    assert 0.99 < cost / ident < 1.01

    # and the absolute size, which is what the ratio alone cannot catch: a
    # daily sigma in place of an annual one lands near $4 a share here
    period_sigma = (vix / 100.0) * math.sqrt(hold / (vp.TRADING_DAYS * vp.SESSION_MIN))
    assert period_sigma == pytest.approx(0.0107, abs=0.0005)
    assert cost > 50.0, f"straddle costs only ${cost:.2f}/sh — the vol basis is wrong"


def test_the_tenor_matches_the_hold(vp):
    """A longer hold costs more, and the cost must scale with sqrt(t)."""
    one = vp.straddle_cost(7430.0, 17.0, vp.SESSION_MIN)
    two = vp.straddle_cost(7430.0, 17.0, 2 * vp.SESSION_MIN)
    assert two / one == pytest.approx(math.sqrt(2.0), rel=0.02)


def test_a_richer_vol_index_costs_more(vp):
    assert (vp.straddle_cost(7430.0, 30.0, vp.SESSION_MIN)
            > vp.straddle_cost(7430.0, 17.0, vp.SESSION_MIN))


# ---------------------------------------------------------------- look-ahead

def test_the_trade_is_priced_on_yesterday_s_vol(vp):
    """THE LOOK-AHEAD GUARD.

    Each synthetic day carries a distinct vol index, so a trade that reads the
    wrong day's figure is caught by the implied sigma it produces rather than by
    a crash. Every day after the first can trade, and each must be priced on the
    index published the day before — never its own.
    """
    rows = [
        {"date": date(2026, 1, 5), "open": 100.0, "close": 100.0, "^VIX1D": 10.0},
        {"date": date(2026, 1, 6), "open": 101.0, "close": 103.0, "^VIX1D": 20.0},
        {"date": date(2026, 1, 7), "open": 104.0, "close": 102.0, "^VIX1D": 30.0},
    ]
    out = vp.build(rows, "^VIX1D", "intraday")
    # day 1 cannot trade (nothing precedes it); days 2 and 3 can
    assert [r["date"] for r in out] == [date(2026, 1, 6), date(2026, 1, 7)]

    t = vp.INTRADAY_MIN / (vp.TRADING_DAYS * vp.SESSION_MIN)
    # (trade, vol published the day before, that day's own vol, entry open,
    #  exit close, the PRIOR day's close)
    cases = (
        (out[0], 10.0, 20.0, 101.0, 103.0, 100.0),
        (out[1], 20.0, 30.0, 104.0, 102.0, 103.0),
    )
    for trade, published, own_day, entry, exit_, prior_close in cases:
        assert trade["implied"] == pytest.approx((published / 100.0) * math.sqrt(t))
        # and the guard earns its place: the same day's own index is a visibly
        # different number, so the assertion above is not vacuous
        assert trade["implied"] != pytest.approx((own_day / 100.0) * math.sqrt(t))
        assert trade["v_level"] == published
        # The entry price too, not only the vol. Pricing off the prior close
        # instead of today's open is a different trade, and both rows separate
        # the two readings — so an intraday entry cannot drift into the
        # overnight one without this failing.
        assert trade["move"] == pytest.approx(abs(exit_ / entry - 1.0))
        assert trade["move"] != pytest.approx(abs(exit_ / prior_close - 1.0))


def test_load_drops_a_day_rather_than_carrying_the_vol_forward(vp, monkeypatch):
    """The guarantee build() relies on, pinned where it lives.

    A vol index that did not print for a date is not the previous day's figure.
    Forward-filling would price a trade on an index published days earlier while
    the report still claimed it used the prior close — and because the gap is
    usually one quiet session, the two numbers are close enough that nothing in
    the output would look wrong.
    """
    d = [date(2026, 1, 5), date(2026, 1, 6), date(2026, 1, 7)]
    bars = [(d[0], 100.0, 101.0), (d[1], 101.0, 102.0), (d[2], 102.0, 103.0)]
    monkeypatch.setattr(vp, "_price_history", lambda s, y: bars)
    monkeypatch.setattr(vp, "_history", lambda s, y: {d[0]: 15.0, d[2]: 17.0})

    out = vp.load("^SPX", ["^VIX1D"], 1)
    # 2026-01-06 printed no index, so it is gone — not present with 15.0
    assert [r["date"] for r in out] == [d[0], d[2]]
    assert [r["^VIX1D"] for r in out] == [15.0, 17.0]


def test_a_vanishing_index_is_an_abstention_not_a_crash(vp):
    """The backstop inside build(): a row that somehow lacks the figure is
    skipped. load() should prevent this; the guard is what makes the invariant
    local instead of an untested assumption about a caller."""
    rows = [
        {"date": date(2026, 1, 5), "open": 100.0, "close": 100.0},
        {"date": date(2026, 1, 6), "open": 101.0, "close": 103.0},
    ]
    assert vp.build(rows, "^VIX1D", "intraday") == []
    assert vp.build(rows, "^VIX1D", "overnight") == []


def test_the_overnight_hold_is_priced_on_the_prior_close(vp):
    """Same guard for the other holding period: entry is the PRIOR close."""
    rows = [
        {"date": date(2026, 1, 5), "open": 100.0, "close": 100.0, "^VIX1D": 10.0},
        {"date": date(2026, 1, 6), "open": 105.0, "close": 103.0, "^VIX1D": 20.0},
    ]
    out = vp.build(rows, "^VIX1D", "overnight")
    assert len(out) == 1
    # the move is close-to-close (100 -> 103), not open-to-close (105 -> 103)
    assert out[0]["move"] == pytest.approx(abs(103.0 / 100.0 - 1.0))
    assert out[0]["implied"] == pytest.approx(
        (10.0 / 100.0) * math.sqrt(vp.SESSION_MIN / (vp.TRADING_DAYS * vp.SESSION_MIN)))


def test_a_day_without_a_vol_figure_is_skipped_not_guessed(vp):
    """A missing index is an abstention. Filling it with the last known value
    would quietly trade on stale information."""
    rows = [
        {"date": date(2026, 1, 5), "open": 100.0, "close": 100.0},
        {"date": date(2026, 1, 6), "open": 101.0, "close": 103.0},
    ]
    assert vp.build(rows, "^VIX1D", "intraday") == []


# ---------------------------------------------------------------- the ratio

def test_the_report_charges_the_friction(vp):
    """The friction is what separates a vol view from a free one, and it is
    applied in exactly one place — the net figure summarize() prints. If it were
    dropped the report would call break-even an edge, which is the same mistake
    the direction backtest made before it was priced in dollars.

    0.22 a share is $22 a contract, and the two lines below must differ by
    exactly that.
    """
    rows = [{"date": None, "move": 0.01, "implied": 0.01, "cost": 0.0,
             "gross": g, "v_change": None, "v_level": 15.0} for g in (1.0, 3.0)]
    free = vp.summarize("friction 0", rows, 0.0)
    paid = vp.summarize("friction .22", rows, 0.22)

    def mean_of(line: str) -> float:
        return float(re.search(r"mean\s+([+-]?\d+\.\d+)/trade", line).group(1))

    assert mean_of(free) == pytest.approx(200.0)        # (1+3)/2 x 100
    assert mean_of(paid) == pytest.approx(178.0)        # (1.78+2.78)/2 x 100
    assert mean_of(free) - mean_of(paid) == pytest.approx(0.22 * vp.CONTRACT_MULT)


def test_the_realized_ratio_is_on_a_sigma_scale(vp):
    """rms/implied, not mean-absolute/implied.

    Feed it moves drawn at exactly the implied vol: a like-for-like comparison
    has to come back at 1.0, and the mean-absolute version would come back at
    0.8 and read as a 20% premium that is only sqrt(2/pi).
    """
    rows = []
    for i in range(400):
        # a move of exactly one implied sigma, alternating sign so the mean is 0
        # and the RMS is the sigma itself
        sign = 1.0 if i % 2 == 0 else -1.0
        rows.append({"date": date(2026, 1, 5), "move": 0.01 * sign,
                     "implied": 0.01, "cost": 0.0, "gross": 0.0,
                     "v_change": 0.0, "v_level": 15.0})
    rms = math.sqrt(sum(r["move"] ** 2 for r in rows) / len(rows))
    mean_abs = sum(r["move"] for r in rows) / len(rows)
    assert rms == pytest.approx(0.01)                 # the sigma-scale quantity
    assert abs(mean_abs) < 1e-12                      # and it carries no signal
    line = vp.summarize("test", rows, 0.0)
    assert "rms/implied 1.000" in line
    assert "0.798" not in line