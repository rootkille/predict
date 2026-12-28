"""Tests for the option P&L model in scripts/backtest_option_pnl.py.

This script produced a wrong number on its first run and the tests exist because
of that. It priced a position held from the open to the bell using CLOSE-TO-CLOSE
volatility, which carries the overnight gap and runs about 20% hot on XSP. The
premium came out 20% too rich, and every rule then lost roughly the same
$48/contract — a number that looked like a finding and was a unit error.

So the tests below are built around one question: does the model charge the
trader a premium they would actually have paid? The self-consistency test at the
bottom is the one that matters. A fairly priced option has zero expected value,
so a trade priced correctly and given no directional information must lose
exactly the friction and nothing more. Price the vol hot and that test fails by
the whole overcharge — which is how the bug showed up, in dollars rather than in
a code review.
"""
from __future__ import annotations

import importlib.util
import math
import pathlib
import random
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pnl():
    """Import scripts/backtest_option_pnl.py. It is not a package module, and it
    puts its own directory on sys.path at import time so that it can reach
    backtest_direction — which is why it is loaded by path rather than imported
    by name."""
    path = ROOT / "scripts" / "backtest_option_pnl.py"
    spec = importlib.util.spec_from_file_location("pnl_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ the vol basis

def test_the_vol_is_built_from_intraday_moves_and_not_from_closes(pnl):
    """The exact bug, pinned at the call site.

    `realized_vol` takes a list of returns, so its signature cannot stop a caller
    handing it closes. What stopped it the first time was nothing at all, and the
    result was a report where every rule lost about the same amount.
    """
    src = (ROOT / "scripts" / "backtest_option_pnl.py").read_text(encoding="utf-8")
    assert 'realized_vol(b["prior_oc"])' in src
    assert 'realized_vol(b["prior"])' not in src


def test_an_overnight_gap_is_not_volatility_a_day_trade_can_see(pnl):
    """The mechanism, on synthetic data: the same intraday moves, plus a night.

    A position entered at the open and exited at the bell is exposed to the
    intraday move and to nothing else, so only the intraday move belongs in the
    premium.

    Note what does NOT do it: a CONSTANT gap. A fixed 3% overnight add to every
    session shifts every close-to-close return by the same amount, and a constant
    shift has no variance at all — it is pure drift, and it leaves close-to-close
    vol unchanged. The overcharge comes from gaps that VARY, because that is
    variance the day trade never bears. Getting this backwards is how a test here
    can pass for the wrong reason, so both halves are asserted.
    """
    def sd(xs):
        m = sum(xs) / len(xs)
        return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))

    intraday = [0.004, -0.003, 0.005, -0.002, 0.003, 0.001, -0.004, 0.002]

    # a constant gap: more drift, no extra variance, and cc vol is unchanged
    flat_gap = [g + r for g, r in zip([0.03] * len(intraday), intraday)]
    assert sd(flat_gap) == pytest.approx(sd(intraday))

    # gaps that vary: the overnight variance lands in cc and nowhere in oc
    varying = [0.028, -0.019, 0.031, -0.024, 0.017, -0.030, 0.022, -0.016]
    mixed = [g + r for g, r in zip(varying, intraday)]
    assert sd(mixed) > sd(intraday) * 2
    # the gap is the larger of the two, which is the whole reason the ratio on
    # real data is 0.83 rather than 1.0
    assert sd(varying) > sd(intraday)

    # and the number the model is handed is the intraday one, annualized on the
    # same n-1 denominator as this test uses
    series = intraday * 3
    assert pnl.realized_vol(series, window=len(series)) == pytest.approx(
        sd(series) * math.sqrt(252.0))


def test_realized_vol_abstains_on_thin_history(pnl):
    assert pnl.realized_vol([]) is None
    assert pnl.realized_vol([0.01] * 5) is None      # under the window
    assert pnl.realized_vol([0.01] * pnl.VOL_WINDOW) is not None


# ------------------------------------------------------------------- the payoff

def test_a_call_that_finishes_in_the_money_pays_and_one_that_does_not_does_not(pnl):
    sigma = 0.15
    prem_up, pnl_up = pnl.trade_pnl(590.0, 600.0, "call", sigma, 0.0, 0.11, 1.0)
    prem_dn, pnl_dn = pnl.trade_pnl(590.0, 580.0, "call", sigma, 0.0, 0.11, 1.0)
    assert prem_up > 0
    assert pnl_up > 0            # +$10 intrinsic beats the premium
    assert pnl_dn < 0            # expires worthless: the premium and the friction
    assert pnl_dn == pytest.approx(-(prem_up + 0.11) * pnl.CONTRACT_MULT, abs=1e-6)


def test_the_put_is_the_mirror_image(pnl):
    _, pnl_call = pnl.trade_pnl(590.0, 580.0, "call", 0.15, 0.0, 0.11, 1.0)
    _, pnl_put = pnl.trade_pnl(590.0, 580.0, "put", 0.15, 0.0, 0.11, 1.0)
    assert pnl_put > 0 > pnl_call


def test_a_richer_implied_vol_costs_the_buyer_money(pnl):
    """Paying more than the position is worth, in expectation, at the same vol.

    Real options sell richer than realized vol, so the iv-mult of 1.0 used as the
    default is the GENEROUS case. This is the direction the assumption errs.
    """
    _, cheap = pnl.trade_pnl(590.0, 600.0, "call", 0.15, 0.0, 0.11, 1.0)
    _, dear = pnl.trade_pnl(590.0, 600.0, "call", 0.15, 0.0, 0.11, 1.15)
    assert dear < cheap


# ------------------------------------------------- the check that catches the bug

def test_a_correctly_priced_trade_loses_exactly_the_friction(pnl):
    """THE SELF-CONSISTENCY TEST, and the reason this file exists.

    Draw exit prices from the same distribution the premium was priced at, with
    the drift Black-Scholes itself assumes. The position is then fairly priced,
    carries no directional information, and the only thing left is cost: the mean
    must come out at minus the friction.

    Price the vol hot — hand it close-to-close vol instead of intraday — and the
    premium is inflated by the whole ratio, the mean drops by that overcharge,
    and this test fails by dollars. That is the failure the first run of the
    script had, and it was invisible until something like this asked for it.
    """
    rng = random.Random(20261228)
    s0 = 590.0
    sigma_session = 0.009                       # 0.9% intraday, per session
    sigma_annual = sigma_session * math.sqrt(252.0)
    t_in = (pnl.SESSION_MIN - pnl.ENTRY_MIN) / pnl.MINUTES_PER_YEAR
    friction = 0.11
    mu = (pnl.R - 0.5 * sigma_annual ** 2) * t_in   # BSM's own drift assumption

    pnls = []
    for _ in range(20000):
        s1 = s0 * math.exp(rng.gauss(mu, sigma_session))
        _, p = pnl.trade_pnl(s0, s1, "call", sigma_annual, 0.0, friction, 1.0)
        pnls.append(p)

    mean = sum(pnls) / len(pnls)
    expected = -friction * pnl.CONTRACT_MULT
    # per-trade sd is around $100, so the standard error here is well under $1;
    # $6 is a wide band that still rejects a 20% vol overcharge (~$40) by a mile
    assert abs(mean - expected) < 6.0, f"mean {mean:.2f} vs fair-value {expected:.2f}"

    # and the counterfactual: the SAME trade priced off an inflated vol loses
    # far more than friction, which is what the un-fixed script reported
    _, inflated = pnl.trade_pnl(s0, s1, "call", sigma_annual / 0.831, 0.0,
                                friction, 1.0)
    assert inflated < mean


def test_friction_is_charged_once_per_trade_not_per_leg(pnl):
    """$0.11 a share is a round turn, so a trade that goes nowhere still pays it.

    Charged per leg it would be twice the real cost, and the friction floor the
    report quotes would be wrong by the same factor.
    """
    _, flat = pnl.trade_pnl(590.0, 590.0, "call", 0.15, 0.0, 0.11, 1.0)
    # strike at the money, exit at the money: intrinsic is zero, so the whole
    # premium plus the friction is the loss
    prem = pnl.bsm(590.0, 590.0, (pnl.SESSION_MIN - pnl.ENTRY_MIN)
                   / pnl.MINUTES_PER_YEAR, 0.15, pnl.R, "call")
    assert flat == pytest.approx(-(prem + 0.11) * pnl.CONTRACT_MULT, abs=1e-6)