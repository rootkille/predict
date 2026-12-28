"""Tests for the deterministic direction rules.

No network, no yfinance, no fixture files — every test here is arithmetic on a
hand-writable list of closes. That is deliberate: the rules are the part of the
system that must be checkable by a reader without running anything.

Two kinds of test, and both matter:
  * VALUE tests pin a number worked out by hand, so a change to the smoothing or
    the lookback shows up as a failure rather than as a quiet drift.
  * DISCIPLINE tests pin the promises in direction.py's docstring — that a rule
    abstains rather than guessing, that the registry holds exactly the declared
    rules, and that the module imports nothing that could reach the network.
"""
from __future__ import annotations

import ast
import pathlib

import pytest

from predict import direction
from predict.direction import (
    DOWN, NONE, UP, RULES, ma20, mom_21d, rev_1d, rev_5d, returns, rsi, rsi2,
    sma, vote,
)


# ------------------------------------------------------------------ series math

def test_returns_is_the_percentage_move_over_the_window():
    # closes[-2]=100 -> closes[-1]=102 is +2%.
    assert returns([100.0, 101.0, 102.0], 2) == pytest.approx(2.0)
    assert returns([100.0, 101.0], 1) == pytest.approx(1.0)


def test_returns_abstains_rather_than_reading_short_history_as_flat():
    # The distinction the docstring is built on: None means "no answer", 0.0
    # means "flat". Collapsing them would turn every thin-history bar into
    # evidence that nothing moved.
    assert returns([], 1) is None
    assert returns([100.0], 1) is None          # needs n+1 closes
    assert returns([100.0, 101.0], 5) is None   # window longer than the data
    assert returns([100.0, 100.0], 1) == 0.0    # a REAL zero, not an abstention


def test_returns_abstains_on_a_zero_base():
    assert returns([0.0, 100.0], 1) is None


def test_sma_and_its_abstention():
    assert sma([1.0, 2.0, 3.0], 3) == pytest.approx(2.0)
    assert sma([1.0, 2.0, 3.0, 4.0], 2) == pytest.approx(3.5)
    assert sma([1.0, 2.0], 3) is None


def test_rsi_matches_a_hand_computed_wilder_value():
    # Two moves, +1 then -1. First averages are simple: avg_g = avg_l = 0.5,
    # so RS = 1 and RSI = 50.
    assert rsi([100.0, 101.0, 100.0]) == pytest.approx(50.0)

    # A third move of +2 smooths in: avg_g = (0.5*1 + 2)/2 = 1.25,
    # avg_l = (0.5*1 + 0)/2 = 0.25, RS = 5, RSI = 100 - 100/6 = 83.33.
    assert rsi([100.0, 101.0, 100.0, 102.0]) == pytest.approx(83.3333, abs=1e-3)


def test_rsi_is_wilders_and_not_a_simple_average_of_the_last_moves():
    # The value above (83.33) is already different from the simple average's 66.67,
    # and this one separates them by 25 points: Wilder 75.0, simple 50.0. A rule
    # thresholded at 90 turns that gap into a signal versus an abstention, so the
    # definition is not a stylistic choice.
    series = [100.0, 101.0, 100.0, 101.0]
    assert rsi(series) == pytest.approx(75.0)


def test_rsi_is_100_with_no_losing_moves_and_none_with_no_moves_at_all():
    assert rsi([100.0, 101.0, 102.0]) == pytest.approx(100.0)
    assert rsi([100.0, 99.0, 98.0]) == pytest.approx(0.0)
    # Flat is not "perfectly neutral": there are no gains to measure either, and
    # 100.0 would send the rule to the wrong extreme.
    assert rsi([100.0, 100.0, 100.0]) is None


def test_rsi_abstains_until_there_are_enough_moves():
    assert rsi([], 2) is None
    assert rsi([100.0], 2) is None
    assert rsi([100.0, 101.0], 2) is None
    assert rsi([100.0, 101.0, 102.0], 2) is not None


# ----------------------------------------------------------------- declared signs
# Each rule's direction is fixed in the module docstring before any backtest ran.
# These tests are what stops an edit from quietly flipping a sign.

def test_rev_1d_follows_yesterday_the_other_way():
    assert rev_1d([100.0, 99.0]) == UP      # down day -> expect up
    assert rev_1d([99.0, 100.0]) == DOWN    # up day   -> expect down
    assert rev_1d([100.0, 100.0]) == NONE   # flat is no evidence
    assert rev_1d([100.0]) == NONE          # no history


def test_rev_5d_follows_the_week_the_other_way():
    # closes[-6] is the bar the 5-bar window measures from.
    assert rev_5d([105.0] + [100.0] * 5) == UP    # week down -> expect up
    assert rev_5d([95.0] + [100.0] * 5) == DOWN   # week up   -> expect down
    assert rev_5d([100.0] * 6) == NONE            # flat week
    assert rev_5d([100.0]) == NONE                # no history


def test_mom_21d_follows_the_trend():
    assert mom_21d([100.0] + [100.0] * 20 + [120.0]) == UP
    assert mom_21d([100.0] + [100.0] * 20 + [80.0]) == DOWN
    assert mom_21d([100.0] + [100.0] * 20 + [100.0]) == NONE
    assert mom_21d([100.0] * 21) == NONE        # one bar short of the window


def test_ma20_reads_price_against_its_own_mean():
    # A steady climb: the last bar sits above the mean of the last twenty.
    assert ma20([100.0 + i for i in range(20)]) == UP
    assert ma20([200.0 - i for i in range(20)]) == DOWN
    assert ma20([100.0] * 20) == NONE           # exactly on the mean


def test_rsi2_only_spoke_at_its_extremes():
    # Oversold: three down moves -> RSI 0.
    assert rsi2([100.0, 99.0, 98.0]) == UP
    # Overbought: three up moves -> RSI 100.
    assert rsi2([100.0, 101.0, 102.0]) == DOWN
    # 83.3 sits between the thresholds of 10 and 90, so it abstains. This is the
    # behaviour the coin-flip band exists to force, done inside the rule.
    assert rsi2([100.0, 101.0, 100.0, 102.0]) == NONE
    assert rsi2([100.0, 101.0, 100.0]) == NONE


def test_the_high_threshold_is_90_and_not_a_thing_that_never_fires():
    """A threshold of 100 would make rsi2 speak only on a perfectly flat-topped
    series, which is a rule that abstains almost always and looks disciplined
    while saying nothing.

    94.7 is the value that separates the two readings: above 90 it is a DOWN
    call, below 100 it is an abstention. Pinning the constant alone would not
    catch a move to 100, because nothing else in the suite reaches that range.
    """
    overbought = [100.0, 99.0, 101.0, 103.0, 106.0]   # Wilder RSI(2) = 94.7368
    assert rsi(overbought) == pytest.approx(94.7368, abs=1e-3)
    assert direction.RSI_HIGH < rsi(overbought) <= 100.0
    assert rsi2(overbought) == DOWN


def test_vote_breaks_toward_the_majority_and_abstains_on_a_tie():
    # Steady climb: rev_1d says down (yesterday was up), momentum and the mean
    # say up. Two to one.
    assert vote([100.0 + i for i in range(22)]) == UP

    # 21 bars, so mom_21d has no answer. rev_1d says up (179 < 181) and ma20
    # says down (179 < its 20-day mean of 189.45): one apiece, so no call.
    tied = [200.0 - i for i in range(20)] + [179.0]
    assert rev_1d(tied) == UP
    assert ma20(tied) == DOWN
    assert vote(tied) == NONE

    assert vote([100.0] * 30) == NONE           # every member abstains


# ---------------------------------------------------------------------- discipline

def test_the_registry_holds_exactly_the_declared_rules():
    """A new rule is a citable event, not a convenience.

    Adding one after seeing a backtest would make every number in that report a
    fitting artefact, so the registry is pinned. A rule may only enter by an
    edit here that also cites where its sign comes from.
    """
    assert set(RULES) == {
        "naive_always_up", "rev_1d", "rev_5d", "mom_21d", "ma20", "rsi2", "vote",
    }


def test_the_baseline_is_registered_as_a_rule_and_is_not_a_strategy():
    # naive_always_up is the base rate, which is the bar every rule has to clear.
    # It is in the registry so the report can print it beside the others instead
    # of leaving it to arithmetic in a reader's head.
    assert RULES["naive_always_up"]([1.0, 0.0, 100.0]) == UP


def test_the_lookbacks_are_the_ones_the_docstring_declares():
    # Not a behaviour test — a change detector. These five numbers are the only
    # free parameters in the module, and moving one changes every result.
    assert (direction.REV_DAYS, direction.REV_LONG_DAYS) == (1, 5)
    assert (direction.MOM_DAYS, direction.MA_DAYS) == (21, 20)
    assert direction.RSI_PERIOD == 2
    assert (direction.RSI_LOW, direction.RSI_HIGH) == (10.0, 90.0)


def test_the_module_is_pure_and_cannot_reach_the_network():
    """direction.py must stay arithmetic.

    It is the module a reader is meant to check by eye, and the one whose results
    decide whether anything trades. An import of yfinance or urllib inside it
    would make the numbers unreproducible and put a network call on the trading
    path.
    """
    src = pathlib.Path(direction.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    assert modules <= {"__future__"}, f"direction.py grew an import: {sorted(modules)}"


@pytest.mark.parametrize("series", [
    [], [1.0], [0.0], [0.0, 0.0], [0.0] * 30,
    [100.0] * 30,
    [100.0 + i for i in range(40)],
    [float("nan")] * 5,
    [-100.0] * 25,
])
def test_no_rule_raises_and_only_three_answers_exist(series):
    """Whatever history it is handed, a rule returns up, down, or nothing.

    The failure this guards against is not a wrong call, it is an exception on
    the trading path at 09:45 — or a fourth value that a caller's `if sig == UP`
    silently treats as a down day.
    """
    for name, fn in RULES.items():
        out = fn(list(series))
        assert out in (UP, DOWN, NONE), f"{name} returned {out!r}"