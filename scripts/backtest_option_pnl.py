"""What a direction call is actually worth, in dollars.

THE QUESTION THIS ANSWERS
    scripts/backtest_direction.py reports ACCURACY. Accuracy is not P&L, and for
    a long option the two come apart badly: the loss is capped at the premium
    while the gain is not, so a strategy right less than half the time can still
    make money, and one right most of the time can still lose it. "Is 50% too low
    to risk" is not answerable from an accuracy column — it is answerable from
    expected dollars per trade, which is what this computes.

    It also settles a question the accuracy table cannot: the market closed up
    53.6% of sessions, so is that drift worth harvesting through options at all?
    Always-call versus always-put answers it without any signal in between.

THE TRADE MODELLED
    The one the system would run: enter near 09:45 ET, exit at the bell, ATM
    strike at entry, one contract. Entry spot is the day's Open and the strike is
    that same Open, so the model neither gains nor loses the first fifteen
    minutes. Signals come from closes through the PRIOR session only, exactly as
    in backtest_direction.py.

WHAT IS ASSUMED, AND HOW WRONG THAT COULD BE
    These assumptions are the whole result, so they are flags and the report
    prints the ones that move the number:

      --iv-mult   Options are usually RICHER than realized vol (the variance
                  risk premium). Pricing entry at realized vol therefore pays
                  the trader a premium they would not have got, and flatters
                  every row. 1.0 is the generous case; 1.15 is roughly what a
                  calm tape looks like. A row that loses at 1.0 loses harder
                  at 1.15.
      --exit-min  Minutes of life left in the option at the exit. 0 is a
                  same-day expiry settled at the bell — the harshest reading,
                  and the right one if the contract expires that session.
      --friction  Round-turn cost per SHARE, defaulting to the shipped
                  ticket's own figure. Charged once per trade, not per leg.
      --iv-exit   Whether vol at the exit equals vol at entry. Assuming it does
                  ignores IV crush, which on a quiet day is a real headwind for
                  a buyer. Not modelled; stated here instead.

    No IV path, no bid/ask path, no early assignment, no dividend. This is an
    order-of-magnitude answer, not a backtest of a live order book, and it is
    labelled that way in its own output.

Usage:  python scripts/backtest_option_pnl.py [--symbol ^XSP] [--years 10]
"""
from __future__ import annotations

import argparse
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from predict import direction as D
from predict.options import bsm

from backtest_direction import load_bars, score_rule

# 09:30 -> 16:00 is 390 minutes; entering at 09:45 leaves 375.
SESSION_MIN = 390.0
ENTRY_MIN = 15.0
MINUTES_PER_YEAR = 252.0 * SESSION_MIN
CONTRACT_MULT = 100
R = 0.04
VOL_WINDOW = 21          # 21 closes -> 20 returns


def realized_vol(prior_oc: list[float], window: int = VOL_WINDOW) -> float | None:
    """Annualized vol from PRIOR INTRADAY (open->close) moves only.

    Not close-to-close, and that choice is worth more than any rule in the
    report. The position is held from the open to the bell, so the only moves it
    can see are the intraday ones; the overnight gap happens while the trade is
    not on. Close-to-close vol carries the gap and runs about 20% hot on XSP
    (16.8% against 14.0% annualized), and a premium priced 20% hot is a premium
    the trader would never have paid — booking that difference as a loss makes
    every row lose roughly the same amount and tells you nothing about any of
    them.

    None when there is not enough history; the caller skips rather than guesses."""
    if len(prior_oc) < window:
        return None
    rets = prior_oc[-window:]
    if len(rets) < 5:
        return None
    m = sum(rets) / len(rets)
    var = sum((x - m) ** 2 for x in rets) / (len(rets) - 1)
    return math.sqrt(var) * math.sqrt(252.0)


def trade_pnl(s0: float, s1: float, side: str, sigma: float,
              exit_min: float, friction: float, iv_mult: float) -> tuple[float, float]:
    """(premium paid, net $ per CONTRACT). Positive is money made."""
    t_in = (SESSION_MIN - ENTRY_MIN) / MINUTES_PER_YEAR
    t_out = max(exit_min, 0.0) / MINUTES_PER_YEAR
    sig_in = sigma * iv_mult
    prem = bsm(s0, s0, t_in, sig_in, R, side)
    if t_out <= 0 or sig_in <= 0:
        val = max(s1 - s0, 0.0) if side == "call" else max(s0 - s1, 0.0)
    else:
        # exit vol is the ENTRY vol: no crush modelled, see the module docstring
        val = bsm(s1, s0, t_out, sig_in, R, side)
    return prem, (val - prem - friction) * CONTRACT_MULT


def run(rows: list[dict], exit_min: float, friction: float, iv_mult: float):
    """Price one rule's calls. Returns per-trade stats plus the accuracy the
    same rule scored, so the two can sit side by side."""
    pnls, prem_total = [], 0.0
    for b, sig, sigma in rows:
        if sig == D.NONE:
            continue
        side = "call" if sig == D.UP else "put"
        prem, pnl = trade_pnl(b["open"], b["close"], side, sigma,
                              exit_min, friction, iv_mult)
        prem_total += prem * CONTRACT_MULT
        pnls.append(pnl)
    if not pnls:
        return None
    s = sorted(pnls)
    mean = sum(pnls) / len(pnls)
    return {
        "n": len(pnls),
        "mean": mean,
        "median": s[len(s) // 2],
        "total": sum(pnls),
        "win": 100.0 * sum(1 for p in pnls if p > 0) / len(pnls),
        "worst": s[0], "best": s[-1],
        "prem": prem_total,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="^XSP")
    ap.add_argument("--years", default="10")
    ap.add_argument("--exit-min", type=float, default=0.0)
    ap.add_argument("--friction", type=float, default=0.11)
    ap.add_argument("--iv-mult", type=float, default=1.0)
    a = ap.parse_args()

    bars = [b for b in load_bars(a.symbol, int(a.years), "open_close")
            if b["actual"] != D.NONE]
    rows = []
    for b in bars:
        sg = realized_vol(b["prior_oc"])
        if sg is None or sg <= 0:
            continue
        rows.append((b, sg))

    print(f"\n{a.symbol} — the traded position, priced, {a.years}y")
    print(f"  {len(rows)} sessions | enter 09:45 at the day's open, exit at the bell")
    print(f"  assumptions: iv x{a.iv_mult:.2f} of realized · "
          f"{a.exit_min:.0f} min left at exit · ${a.friction*CONTRACT_MULT:.0f}/contract "
          f"round turn · r={R:.0%} · no IV crush")
    print(f"  an ORDER-OF-MAGNITUDE answer: no option chain, no bid/ask, no IV path\n")

    # Accuracy first, so the reader can see it beside the money rather than
    # instead of it. score_rule needs `actual`; the rows carry it.
    hdr = (f"  {'rule':16} {'trades':>7} {'dir.acc':>8} {'win%':>7} "
           f"{'mean $/trade':>13} {'median':>9} {'total $':>12} {'worst':>9}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    for name, fn in D.RULES.items():
        priced = [(b, fn(b["prior"]), sg) for b, sg in rows]
        # the accuracy is recomputed from the same bars by the same function, so
        # the two columns cannot drift apart by being built differently
        acc_bars = [b for b, _ in rows]
        acc_row = score_rule(name, fn, acc_bars)
        st = run(priced, a.exit_min, a.friction, a.iv_mult)
        if st is None:
            print(f"  {name:16} {'—':>7} {'no calls':>8}")
            continue
        acc = acc_row["acc"]
        accs = f"{acc:.1f}%" if acc is not None else "—"
        print(f"  {name:16} {st['n']:>7} {accs:>8} {st['win']:>6.1f}% "
              f"{st['mean']:>+13.2f} {st['median']:>+9.2f} "
              f"{st['total']:>+12.0f} {st['worst']:>+9.0f}")

    print("\n  dir.acc = how often the call named the right DIRECTION")
    print("  win%    = how often the TRADE made money — the two are not the same")
    print("            number, and the gap between them is what theta and the")
    print("            strike distance cost a buyer\n")

    # The break-even line, stated as money rather than as a percentage.
    n = sum(1 for _ in rows)
    print(f"  Break-even for a no-information signal is not 50%: a fairly priced")
    print(f"  option has an expected value of zero, so a signal that carries no")
    print(f"  information starts every trade at minus the friction — about "
          f"-${a.friction*CONTRACT_MULT:.0f} per contract, every time.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())