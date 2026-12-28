"""Deterministic direction rules — the thing the LLM's prob_up was standing in for.

WHY THIS EXISTS
    `analyze.py` asks a language model for `prob_up` and the whole CALL/PUT gate
    turns on it. Grading said that was the wrong place for a language model:
    over 10 scored calls the mean Brier was 0.273 against 0.25 for a coin flip,
    directional accuracy 0.222, and skill-vs-naive -0.431. Recalibrating noise
    gives calibrated noise, so the bias corrections in analyze.py could not fix
    it.

    These rules are the alternative: fixed signs, published lookbacks, NO fitted
    parameters. That last part is the whole point. A rule fitted on this system's
    own 10 graded observations would be worse than useless — it would be a
    story about noise. So nothing here is tuned, nothing is weighted by results,
    and every rule is reported whether it works or not.

WHAT EACH RULE IS, AND WHERE THE SIGN COMES FROM
    rev_1d, rev_5d   short-term REVERSAL. Daily equity returns reverse over
                     one-to-five-day spans; this is among the best-documented
                     effects in the literature and the reason a down day is not
                     evidence of a down week.
    mom_21d          1-month MOMENTUM. The same literature puts momentum at
                     multi-month spans and reversal at short ones, so this is a
                     different bet from rev_1d, not a stronger version of it.
    ma20             trend: price above its 20-day mean is up. The oldest rule
                     there is, included because it is the one a trader would
                     guess, and because "beats the guess" is a useful bar.
    rsi2             Wilder RSI(2), the classic short-horizon mean-reversion
                     trigger. ABSTAINS outside its extremes, which is the
                     behaviour the coin-flip band exists to force.

    The signs above are declared here, in the docstring, before any backtest ran.
    Adding a rule after seeing the results would make every number in the report
    a fitting artefact, so a new rule needs a citation, not a hit rate.

WHAT THESE RULES ARE NOT
    Not a portfolio, not a sizing model, and not a claim of edge. Accuracy on its
    own is the number that flatters: a direction 54% right can still be
    untradeable once the spread and commission take their cut.

    THIS REPORT DOES NOT PRICE THAT. scripts/backtest_direction.py measures hit
    rate only, because pricing it would need an option chain for every historical
    session and none is reachable offline. ticket.py does the friction check
    against a LIVE chain; extending it over ten years is the next thing that
    would have to exist before any accuracy figure here could be called
    tradeable. Until then these numbers answer "is there direction in price
    history", and nothing at all about whether a position would have made money.
"""
from __future__ import annotations

UP, DOWN, NONE = "up", "down", "none"

# Lookbacks, fixed. Named constants so a change is a deliberate edit here rather
# than a number that drifts through a script.
REV_DAYS = 1
REV_LONG_DAYS = 5
MOM_DAYS = 21
MA_DAYS = 20
RSI_PERIOD = 2
RSI_LOW, RSI_HIGH = 10.0, 90.0


# ------------------------------------------------------------------ series math

def returns(closes: list[float], n: int) -> float | None:
    """n-bar percentage return ending at the last close. None when there is not
    enough history — an abstention, never a zero that reads as "flat"."""
    if len(closes) < n + 1:
        return None
    a, b = closes[-n - 1], closes[-1]
    if not a:
        return None
    return (b / a - 1.0) * 100.0


def sma(closes: list[float], n: int) -> float | None:
    if len(closes) < n:
        return None
    return sum(closes[-n:]) / float(n)


def rsi(closes: list[float], period: int = RSI_PERIOD) -> float | None:
    """Wilder's RSI: the first `period` averages are simple, every later one is
    smoothed by `(prior * (period - 1) + current) / period`.

    Wilder's rather than a simple average of the last `period` moves for two
    reasons. It is the published definition, so a number here can be read against
    one in any book or chart. And it carries history instead of resetting on the
    most recent move — on [100, 101, 100, 101] the two definitions read 75.0 and
    50.0, and on [100, 101, 100, 102] they read 83.3 and 66.7. That is a 25-point
    disagreement on identical data, which at thresholds of 10 and 90 is the
    difference between a signal and an abstention.

    None until `period` moves exist; 100.0 when there are no losing moves."""
    if len(closes) < period + 1:
        return None
    deltas = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    gains = [max(d, 0.0) for d in deltas]
    losses = [max(-d, 0.0) for d in deltas]
    avg_g = sum(gains[:period]) / period
    avg_l = sum(losses[:period]) / period
    for g, l in zip(gains[period:], losses[period:]):
        avg_g = (avg_g * (period - 1) + g) / period
        avg_l = (avg_l * (period - 1) + l) / period
    if avg_l == 0:
        return 100.0 if avg_g > 0 else None
    rs = avg_g / avg_l
    return 100.0 - 100.0 / (1.0 + rs)


# ----------------------------------------------------------------------- rules
# Each takes what it needs and returns up / down / none. They are deliberately
# separate functions rather than one parametrised call: the report has to be able
# to run them independently, and a shared code path is how one rule's quirk ends
# up silently changing another's.

def rev_1d(closes: list[float]) -> str:
    """Short-term reversal: follow yesterday the other way."""
    r = returns(closes, REV_DAYS)
    if r is None or r == 0:
        return NONE
    return DOWN if r > 0 else UP


def rev_5d(closes: list[float]) -> str:
    """Short-term reversal over a week."""
    r = returns(closes, REV_LONG_DAYS)
    if r is None or r == 0:
        return NONE
    return DOWN if r > 0 else UP


def mom_21d(closes: list[float]) -> str:
    """One-month momentum: follow the trend."""
    r = returns(closes, MOM_DAYS)
    if r is None or r == 0:
        return NONE
    return UP if r > 0 else DOWN


def ma20(closes: list[float]) -> str:
    """Price above its 20-day mean is up, below is down."""
    # The mean is checked BEFORE the last close is read. Reading closes[-1] first
    # raises IndexError on an empty history, which on the trading path is an
    # exception at 09:45 rather than an abstention.
    m = sma(closes, MA_DAYS)
    if m is None:
        return NONE
    c = closes[-1]
    if c == m:
        return NONE
    return UP if c > m else DOWN


def rsi2(closes: list[float]) -> str:
    """Extreme RSI(2) only — the one rule here that abstains by design."""
    v = rsi(closes, RSI_PERIOD)
    if v is None:
        return NONE
    if v <= RSI_LOW:
        return UP
    if v >= RSI_HIGH:
        return DOWN
    return NONE


def vote(closes: list[float]) -> str:
    """Equal-weight sign vote of the three trend/reversal rules; abstain on a
    tie. NOT fitted: the members and their signs are the ones declared at the top
    of this file, and equal weight is the choice that requires the least
    believing. A tie is an abstention rather than a default, because breaking it
    toward one side would be a preference the data never earned."""
    sides = [rev_1d(closes), mom_21d(closes), ma20(closes)]
    ups = sides.count(UP)
    downs = sides.count(DOWN)
    if ups == downs:
        return NONE
    return UP if ups > downs else DOWN


# The registry the backtest iterates. Order is reporting order, not ranking —
# the script sorts nothing and drops nothing.
RULES = {
    "naive_always_up": lambda c: UP,   # the base-rate baseline, not a strategy
    "rev_1d": rev_1d,
    "rev_5d": rev_5d,
    "mom_21d": mom_21d,
    "ma20": ma20,
    "rsi2": rsi2,
    "vote": vote,
}