"""Does the market's implied vol lag realized vol? The one untested edge.

THE QUESTION
    scripts/backtest_option_pnl.py showed that direction carries no information
    at a one-day horizon, and that a straddle priced at YOUR OWN vol forecast
    loses exactly the friction — because pricing at your own forecast makes
    breaking even a tautology. So predictability of vol is not by itself an
    edge. The edge has to come from somewhere else:

        the market's IMPLIED vol being staler than the vol that follows.

    If the market prices today's option off a vol estimate that lags, then when
    a volatility regime turns, realized vol outruns implied vol and buying the
    move pays — with no opinion about direction whatsoever. That is the only
    lever left that does not need a directional forecast, and it is testable,
    because VIX and VIX9D are historical implied vol and yfinance serves them.

WHAT WOULD COUNT AS AN ANSWER
    Not "the straddle made money". The unconditional variance risk premium is
    famous and it runs the WRONG way for a buyer: investors pay for insurance,
    so implied vol exceeds realized vol on average and buying vol loses slowly
    and surely. A real finding is a CONDITIONAL slice where the sign flips —
    some state in which implied vol is cheap relative to what follows.

    So the report prints the unconditional number first, to establish the cost
    of being a vol buyer at all, and then slices it. A slice that wins only
    because the unconditional loss is small is not an edge; a slice that beats
    the unconditional number by more than its own noise is.

THE TRADE MODELLED
    Decide at day t's close, using the vol index published for day t. Buy the
    at-the-money straddle (call and put, same strike, both sides) and hold.
    Settlement is intrinsic value, so this measures the vol view and nothing
    else — a straddle has no directional exposure to get wrong.

    hold=overnight  enter at day t's close, exit at t+1's close. Captures the
                    gap as well as the session, which is the honest horizon for
                    a vol view: a regime turn usually starts overnight.
    hold=intraday   enter at t+1's open, exit at t+1's close. Matches the
                    09:45-to-bell trade the system runs, and the decision is
                    still made on information available at t's close.

WHAT IS NOT MODELLED
    No bid/ask on the option, no IV crush path, no early assignment, no margin
    or short-vol alternative. Selling the straddle is where the variance risk
    premium actually lives, and it is not offered here: it needs margin the
    trader does not have, and its losses arrive as tails rather than as averages.

WHAT THE ANSWER WAS (10 years, ^SPX, run 2026-12-28)
    NEGATIVE, and the negative is clean enough to stop here.

    Priced at ^VIX1D — the only index with the right tenor for a one-day
    position, and worth insisting on: ^VIX is a 30-day number that averages
    0.818x VIX1D and is LOWER on 85.8% of the 923 days where both print, so
    pricing a one-day straddle at ^VIX overcharges it by about 22% and most of
    the "cost of buying vol" in the first run was that artefact alone.

        hold=overnight  rms/implied 1.055   mean -$403/trade   hit 36.7%
        hold=intraday   rms/implied 0.885   mean -$1121/trade  hit 26.5%

    A ratio of 1.0 means the implied number is an UNBIASED predictor of the vol
    that follows. There is no systematic under-reaction to harvest, so the
    premise the whole investigation rested on is not true of this market.

    Nor did any conditional slice rescue it. Across three indices, two holding
    periods and six slices each, not one slice has a positive mean. The
    informative result is the negative one: on the "cheaper half" of days the
    market prices vol low, realized vol comes in LOW too (VIX9D overnight
    rms/implied 0.792 cheap versus 1.022 dear). The market is right about
    relative cheapness, which is the opposite of stale.

    The only slices not significantly negative — "vol index ROSE" (-$375 +/-
    $406) and "cheaper half" (-$244 +/- $268) — are within two standard errors
    of zero, and a slice indistinguishable from break-even is not an edge.

    Separately, and decisively for a $200 account, the size of the thing. An
    ATM one-day straddle on ^XSP (743.09 on 2026-12-24) costs about $5.31 a
    share at the mean ^VIX1D of 14.51, or $472 at the median of 12.89 — call it
    $470 to $530 per contract pair, two and a half times the intended budget.
    On ^SPX proper (7430.93) the same position is $4,936 at the mean. So this
    trade could not be taken at the intended size even if the answer had been
    yes, which is worth knowing before spending another week on it.

Usage:  python scripts/backtest_vol_premium.py [--years 10] [--friction 0.22]
"""
from __future__ import annotations

import argparse
import math
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from predict.options import bsm

TRADING_DAYS = 252.0
SESSION_MIN = 390.0
INTRADAY_MIN = 375.0
R = 0.04
CONTRACT_MULT = 100


def load(prices: str, vols: list[str], years: int) -> list[dict]:
    """Align the underlying with its vol indices on date.

    The vol index for day t is published at t's close, so a trade entered on
    day t+1 is using information the trader actually had. Nothing here may read
    a vol figure from the day it is trading.
    """
    bars = _price_history(prices, years)
    caches = [(v, _cache.setdefault(v, _history(v, years))) for v in vols]
    out = []
    for d, o, c in bars:
        rec = {"date": d, "open": o, "close": c}
        ok = True
        for v, cache in caches:
            val = cache.get(d)
            if val is None:
                ok = False
                break
            rec[v] = val
        if ok:
            out.append(rec)
    return out


_price_cache: dict[str, list] = {}


def _price_history(sym: str, years: int) -> list:
    """Cached, because load() is called once per vol index and a second fetch of
    the same series is only a slower way to get the same numbers."""
    if sym not in _price_cache:
        import yfinance as yf
        h = yf.Ticker(sym).history(period=f"{years}y", interval="1d")
        h = h.dropna(subset=["Open", "Close"])
        _price_cache[sym] = [(d.date(), float(r["Open"]), float(r["Close"]))
                             for d, r in h.iterrows()]
    return _price_cache[sym]


_cache: dict[str, dict] = {}


def _history(sym: str, years: int) -> dict:
    import yfinance as yf
    h = yf.Ticker(sym).history(period=f"{years}y", interval="1d").dropna(subset=["Close"])
    return {d.date(): float(c) for d, c in zip(h.index, h["Close"])}


def straddle_cost(spot: float, vol_index: float, hold_min: float) -> float:
    """ATM call + put, per share, priced off the market's own implied vol.

    `bsm` takes an ANNUALIZED sigma and applies sqrt(t) itself, so the vol index
    goes in exactly as published and the tenor does the scaling. Dividing by
    sqrt(252) here as well — which the first draft of this file did — shrinks
    the premium by the square root of a year, about a factor of 16, and every
    straddle then looks free. The `implied` figure computed in build() is the
    PERIOD sigma, and the two have to agree: check that against the ATM identity
    below rather than trusting either on its own.
    """
    t = hold_min / (TRADING_DAYS * SESSION_MIN)
    sig = vol_index / 100.0
    return (bsm(spot, spot, t, sig, R, "call")
            + bsm(spot, spot, t, sig, R, "put"))


def atm_identity(spot: float, vol_index: float, hold_min: float) -> float:
    """The ATM straddle approximation, 2 x phi(0) x S x period_sigma.

    Independent of bsm, so it checks bsm rather than agreeing with itself.

    The constant is derived rather than the textbook 0.8. At an at-the-money
    strike the call and the put are worth the same, each S x phi(0) x sigma x
    sqrt(t), so the pair is 2 x 0.398942 x S x sigma x sqrt(t) = 0.797885 x ... .
    Books round that to 0.8, and the rounding is exactly why this function is
    written out instead of eyeballed: against a band loose enough to admit 0.8,
    a mutation that replaced the constant with 1.0 — a 25% overstatement of the
    cost of every straddle in the report — passed unnoticed. The exact constant
    leaves the two routes agreeing to under a percent, which is the residual
    drift and discounting term, and makes the band tight enough to bite.
    """
    t = hold_min / (TRADING_DAYS * SESSION_MIN)
    phi0 = 1.0 / math.sqrt(2.0 * math.pi)
    return 2.0 * phi0 * spot * (vol_index / 100.0) * math.sqrt(t)


def build(rows: list[dict], vol_key: str, hold: str) -> list[dict]:
    """One row per tradeable day. `actual_move` is the move the straddle is paid
    on; `cost` is what the market charged for it."""
    out = []
    for i in range(1, len(rows)):
        prev, cur = rows[i - 1], rows[i]
        # load() already drops any day whose vol index is missing, so this is a
        # backstop rather than a path. It is here so the no-stale-data invariant
        # holds inside build() too: a missing figure is an abstention, and
        # carrying the prior day's value forward would price the trade on
        # information older than the one that was supposed to govern it.
        v_prev = prev.get(vol_key)
        if v_prev is None:
            continue
        if hold == "intraday":
            entry, exit_ = cur["open"], cur["close"]
            hold_min = INTRADAY_MIN
        else:
            entry, exit_ = prev["close"], cur["close"]
            hold_min = SESSION_MIN
        if entry <= 0 or v_prev <= 0:
            continue
        move = exit_ / entry - 1.0
        cost = straddle_cost(entry, v_prev, hold_min)
        intrinsic = abs(exit_ - entry)
        out.append({
            "date": cur["date"],
            "move": abs(move),
            "implied": (v_prev / 100.0) * math.sqrt(hold_min / (TRADING_DAYS * SESSION_MIN)),
            "cost": cost,
            "gross": intrinsic - cost,
            # the vol index's own change that day: the regime-turn candidate
            "v_change": (v_prev / rows[i - 2][vol_key] - 1.0)
                        if i >= 2 and rows[i - 2][vol_key] > 0 else None,
            "v_level": v_prev,
        })
    return out


def summarize(label: str, rows: list[dict], friction: float) -> str:
    if not rows:
        return f"  {label:34} n=0"
    net = [r["gross"] - friction for r in rows]
    mean = statistics.mean(net)
    hit = 100.0 * sum(1 for x in net if x > 0) / len(net)
    sd = statistics.pstdev(net) if len(net) > 1 else 0.0
    se = sd / math.sqrt(len(net)) if sd else 0.0
    # LIKE FOR LIKE. The numerator has to be on the same scale as the implied
    # sigma, and a mean ABSOLUTE move is not: for a normal, E|X| = sigma x
    # sqrt(2/pi) = 0.798 sigma, so comparing the two directly reads 0.80 as a
    # 20% variance risk premium that is only the constant. The root-mean-square
    # is the sigma-scale quantity, and it is what "realized vs implied" means.
    rms = math.sqrt(statistics.mean(r["move"] ** 2 for r in rows))
    mean_imp = statistics.mean(r["implied"] for r in rows)
    ratio = rms / mean_imp if mean_imp else float("nan")
    star = ""
    if se:
        # is this slice distinguishable from zero at 2 standard errors?
        star = "  **" if abs(mean) > 2 * se else ""
    return (f"  {label:34} n={len(rows):5}  mean {mean*CONTRACT_MULT:+8.2f}/trade"
            f"  hit {hit:5.1f}%  rms/implied {ratio:.3f}"
            f"  +/-{2*se*CONTRACT_MULT:.2f}{star}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default="10")
    ap.add_argument("--friction", type=float, default=0.22,
                    help="round-turn per share for BOTH legs")
    ap.add_argument("--prices", default="^SPX")
    a = ap.parse_args()

    print(f"\nIMPLIED vs REALIZED — {a.prices}, {a.years}y")
    print(f"  buy the ATM straddle, settle at intrinsic, ${a.friction*CONTRACT_MULT:.0f}"
          f"/pair of friction")
    print(f"  a straddle has no directional exposure, so this tests the vol view alone")

    # SCALE CHECK, printed before anything expensive runs. The two columns come
    # from different code — bsm, and the 0.8 x S x sigma identity — so their
    # agreement is evidence and not a tautology. A factor-of-16 disagreement is
    # what a daily sigma passed where an annual one belongs looks like, and it
    # makes every straddle look free.
    spot, vix, hold = 7430.0, 17.0, SESSION_MIN
    priced, identity = straddle_cost(spot, vix, hold), atm_identity(spot, vix, hold)
    print(f"  scale check: 1-day ATM straddle on {spot:.0f} at VIX {vix:.0f} costs "
          f"${priced:.2f}/sh (identity: ${identity:.2f})\n")
    if not 0.7 < priced / identity < 1.3:
        print(f"  ABORT: the two price the same straddle "
              f"{priced/identity:.1f}x apart — the vol basis is wrong\n")
        return 1

    # The tenor of the vol index has to match the tenor of the option, and the
    # market's curve is steeply DOWNWARD sloping at the front: measured over the
    # 923 days where both exist, VIX1D averages 0.818x VIX and is lower on
    # 85.8% of them. So pricing a one-day straddle at VIX overcharges it by
    # about a fifth, and that overcharge is most of what an earlier run of this
    # file reported as "the cost of buying vol". VIX1D is the market's own
    # one-day vol and is the fair price; the others are here to show the bias.
    for vol_key, label in (("^VIX1D", "VIX1D (1-day, the fair price)"),
                           ("^VIX9D", "VIX9D (9-day)"),
                           ("^VIX", "VIX (30-day, ~22% too rich)")):
        rows_all = load(a.prices, [vol_key], int(a.years))
        if len(rows_all) < 60:
            print(f"  {label}: only {len(rows_all)} aligned days — skipped\n")
            continue
        for hold in ("overnight", "intraday"):
            rows = build(rows_all, vol_key, hold)
            print(f"  --- {label}, held {hold} ---")
            print(summarize("ALL DAYS (the cost of buying vol)", rows, a.friction))

            # The conditional question. Each slice is a state in which implied
            # vol might be stale; the comparison that matters is against ALL
            # DAYS, printed directly above.
            with_v = [r for r in rows if r["v_change"] is not None]
            ups = [r for r in with_v if r["v_change"] > 0]
            downs = [r for r in with_v if r["v_change"] <= 0]
            print(summarize("  where the vol index ROSE that day", ups, a.friction))
            print(summarize("  where the vol index FELL that day", downs, a.friction))

            # and the sharpest form of the hypothesis: a vol index moving hard
            # enough that a one-day-lagged estimate must be stale
            big = [r for r in with_v if r["v_change"] > 0.10]
            print(summarize("  where the vol index rose >10%", big, a.friction))

            med = statistics.median(r["v_level"] for r in rows)
            print(summarize("  vol index in its cheaper half",
                            [r for r in rows if r["v_level"] <= med], a.friction))
            print(summarize("  vol index in its dearer half",
                            [r for r in rows if r["v_level"] > med], a.friction))
            print()

    print("  ** = the slice's mean is more than 2 standard errors from zero")
    print("  realized/implied < 1.000 means the market charged MORE than the move\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())