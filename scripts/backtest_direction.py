"""Backtest the deterministic direction rules against the naive baseline.

THE QUESTION
    Does any fixed, unfitted rule predict the session's direction better than
    "assume it closes up"? The system's real question is narrower and this
    matches it: at ~09:45 ET, will today's CLOSE be above today's OPEN? Daily
    bars answer that with the day's Open as the entry proxy, and every signal is
    built from closes through the PREVIOUS day only — so nothing here can see
    the bar it is predicting.

WHY THE BAR IS SET WHERE IT IS
    Two baselines, because one is not enough:
      base rate     how often the market actually closed above its open. A rule
                    has to beat THIS, not 50%, or it is just long-biased beta.
      naive_always_up   the same thing as a rule, so it appears in the table.
    And a significance column, because 54% on 250 days against a 52% base rate
    is noise, and reporting the accuracy without the noise band is the exact
    mistake this backtest exists to avoid making twice.

WHAT IT DOES NOT DO
    No fitting, no weighting by results, no parameter search, no dropping of
    losing rules. scripts/predict/direction.py declares every sign before this
    runs. If a rule loses, it is printed losing.

Usage:  python scripts/backtest_direction.py [--symbol ^XSP] [--years 10]
"""
from __future__ import annotations

import argparse
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from predict import direction as D


# ------------------------------------------------------------------ statistics

def one_sided_p(k: int, n: int, p: float) -> float:
    """P(observing >= k hits | a coin of bias p), normal approximation with a
    continuity correction. Exact binomial is available via math.comb but the
    integers get unwieldy past a few hundred trials and the approximation is
    good there; the point is the ORDER of magnitude, not the fourth decimal."""
    if n <= 0:
        return 1.0
    sd = math.sqrt(n * p * (1 - p))
    if sd == 0:
        return 1.0
    z = (k - 0.5 - n * p) / sd
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def score_rule(name: str, fn, bars: list[dict]) -> dict:
    """Run one rule over the bars. `bars` must be ordered oldest-first and each
    must carry its PRIOR closes — the rule never sees the bar being predicted."""
    hits = calls = 0
    per_year: dict[str, list[int]] = {}
    for b in bars:
        sides = fn(b["prior"])
        sides = sides if isinstance(sides, (list, tuple)) else [sides]
        # a rule may abstain; abstentions are counted, never dropped silently
        say = next((s for s in sides if s != D.NONE), D.NONE)
        if say == D.NONE:
            continue
        calls += 1
        hit = 1 if say == b["actual"] else 0
        hits += hit
        per_year.setdefault(b["year"], [0, 0])
        per_year[b["year"]][0] += hit
        per_year[b["year"]][1] += 1
    n = len(bars)
    return {
        "name": name, "calls": calls, "hits": hits,
        "acc": (hits / calls * 100.0) if calls else None,
        "abstain": (100.0 * (n - calls) / n) if n else None,
        "per_year": per_year,
    }


# ----------------------------------------------------------------------- data

def load_bars(symbol: str, years: int, target: str = "open_close"):
    """`target` picks what "the day's direction" means, and the choice is not
    cosmetic — it changes the base rate and therefore the bar every rule has to
    clear:

      open_close    close vs the SAME day's open. This is the system's actual
                    question: it enters near 09:45 and exits at the bell, so the
                    overnight gap is not money it can make or lose. Harder to
                    predict, because the gap carries much of the news.
      close_close   close vs the PRIOR close. The textbook daily-direction
                    target. Easier, and not the one being traded.

    Both are reported because a rule that fails one and passes the other is a
    different finding from a rule that fails both."""
    import math

    import yfinance as yf
    h = yf.Ticker(symbol).history(period=f"{years}y", interval="1d")
    h = h.dropna(subset=["Open", "Close"])
    closes_all = [float(x) for x in h["Close"]]
    opens_all = [float(x) for x in h["Open"]]
    bars = []
    # open->close log returns, built incrementally so bar i's list stops at i-1
    prior_oc: list[float] = []
    for i in range(1, len(h)):
        o, c = float(h["Open"].iloc[i]), float(h["Close"].iloc[i])
        if target == "close_close":
            ref = closes_all[i - 1]
        else:
            ref = o
        bars.append({
            "date": h.index[i].date().isoformat(),
            "year": str(h.index[i].year),
            "open": o, "close": c, "ref": ref,
            "actual": D.UP if c > ref else (D.DOWN if c < ref else D.NONE),
            # PRIOR closes only: everything up to and including bar i-1
            "prior": closes_all[:i],
            # and the prior INTRADAY moves, on the same cut-off. A position held
            # from the open to the bell is priced off intraday vol, which is
            # materially smaller than close-to-close: the overnight gap is inside
            # the second number and outside the first. Using close-to-close vol
            # to price an intraday option overcharges the premium and books that
            # overcharge as a loss.
            "prior_oc": list(prior_oc),
        })
        if o > 0 and c > 0:
            prior_oc.append(math.log(c / o))
    return bars


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="^XSP")
    ap.add_argument("--years", default="10")
    ap.add_argument("--target", default="open_close",
                    choices=["open_close", "close_close"])
    a = ap.parse_args()

    bars = [b for b in load_bars(a.symbol, int(a.years), a.target)
            if b["actual"] != D.NONE]
    n = len(bars)
    ups = sum(1 for b in bars if b["actual"] == D.UP)
    base = ups / n

    what = ("open→close (the session being traded)" if a.target == "open_close"
            else "prior-close→close (the textbook target)")
    print(f"\n{a.symbol} — {what}, {a.years}y")
    print(f"  {n} sessions | closed UP {ups} ({base*100:.1f}%) | "
          f"down {n-ups} ({(1-base)*100:.1f}%)")
    print(f"  every signal uses closes through the PRIOR session only")
    # THE INTERPRETIVE LINE. An index drifts up, so the base rate is above 50%
    # and any rule carrying NO information scores the base rate's complement, not
    # the base rate. That is what separates "a bad signal" from "no signal": a
    # rule landing on the inert number is inert, not anti-predictive, and
    # inverting it would be fitting to this sample rather than finding anything.
    inert = (base * 0.5 + (1 - base) * 0.5) * 100.0
    print(f"  a rule carrying NO information (up half the time) would score "
          f"{inert:.1f}% here — that, not 50%, is the zero line\n")

    hdr = (f"  {'rule':16} {'called':>7} {'abstain':>8} {'accuracy':>9} "
           f"{'vs base':>9} {'p(1-sided)':>11}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    rows = []
    for name, fn in D.RULES.items():
        r = score_rule(name, fn, bars)
        rows.append((name, r, base))
        acc = r["acc"]
        if acc is None:
            print(f"  {name:16} {r['calls']:>7} {'—':>8} {'no calls':>9}")
            continue
        edge = acc - base * 100.0
        p = one_sided_p(r["hits"], r["calls"], base)
        star = "*" if p < 0.05 else " "
        print(f"  {name:16} {r['calls']:>7} {r['abstain']:>7.1f}% "
              f"{acc:>8.1f}% {edge:>+8.1f}pp {p:>10.3f}{star}")

    print("\n  * p < 0.05 against the base rate — below that, assume noise\n")

    # instability: a rule that works on average but swings year to year is not
    # a rule, it is a sample. Show the spread for the ones that were called.
    print("  per-year accuracy (called days only):")
    for name, r, _ in rows:
        if r["calls"] == 0:
            continue
        cells = []
        for y in sorted(r["per_year"]):
            h, c = r["per_year"][y]
            cells.append(f"{y}:{h*100//c if c else 0}%")
        print(f"    {name:16} " + "  ".join(cells))

    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())