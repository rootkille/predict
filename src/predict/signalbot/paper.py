"""Paper fills — spec §1 and §8. Nothing here places a real order.

Spec §1 is unambiguous: "v1 places paper trades only. It must never place real
orders." So there is no host to configure, no key to read, and no code path that
reaches a broker. The Alpaca mirror this app used to run is not wired in here;
the fills below are synthetic, computed from the same option quote the entry gate
already checked.

Where a paper backtest usually lies is the price. A fill at the MID pretends the
spread is free, and on a 0DTE index option that is most of the edge: spec §5's
own spread cap is $0.10, which on a $1.40 contract is 7% round-tripped for
nothing. So:

  * buying fills at the ASK,
  * selling fills at the BID,
  * and BOTH are stored (spec §8 has entry_ask AND entry_bid, exit_bid AND
    exit_ask) so the record shows what was actually paid rather than a number
    chosen after the fact.

A fill is refused rather than estimated. If the quote has no ask there is no
price to buy at, and inventing one turns a data gap into a profit.
"""
from __future__ import annotations

from . import rules


class NoFill(Exception):
    """The quote cannot produce a fill. Raised, never answered with a guess."""


def buy_quote(row: dict, contracts: int = 1) -> dict:
    """What it costs to get in: the ask, and the bid you would instantly be
    marked at. The gap between them is the entry cost, and hiding it is how a
    paper trade looks better than a real one."""
    ask = row.get("ask")
    if ask is None:
        raise NoFill("the quote has no ask")
    bid = row.get("bid")
    return {
        "fill": float(ask),
        "mark": float(bid) if bid is not None else float(ask),
        "spread": rules.spread_usd(row),
        "cost_usd": round(float(ask) * 100.0 * int(contracts), 2),
    }


def sell_quote(row: dict) -> dict:
    """What you actually receive on the way out: the bid, not the mid."""
    bid = row.get("bid")
    if bid is None:
        raise NoFill("the quote has no bid")
    return {"fill": float(bid), "mark": float(row.get("ask") or bid),
            "spread": rules.spread_usd(row)}


def position_after_buy(row: dict, side: str, level, contracts: int) -> dict:
    """The position the exit ladder will read.

    `entry` is the ASK — the price paid. Storing the mid here would make the
    -30% premium stop fire 3% late on a wide contract, because the stop would be
    measured from a price nobody paid.
    """
    return {"side": side, "entry": float(row["ask"]), "level": level,
            "contracts": int(contracts), "strike": row.get("strike")}


def settle(position: dict, exit_row: dict, contracts: int | None = None) -> dict:
    """Close the position on the real two prices and report what it made.

    P/L is ask-paid minus bid-received, times 100 per index point per contract.
    A trade that buys at 1.50 and sells at 1.45 is DOWN $5 on one contract even
    though the mid never moved — that is the trade, and it is the one worth
    recording."""
    ct = int(contracts if contracts is not None else position["contracts"])
    entry = float(position["entry"])
    exit_px = float(exit_row["bid"])
    p = rules.pnl(entry, exit_px, ct)
    return {**p, "entry": entry, "exit": exit_px, "contracts": ct,
            "entry_ask": entry, "exit_bid": exit_px,
            "exit_ask": exit_row.get("ask")}


def mark(position: dict, row: dict) -> float | None:
    """Open P/L on the bid — the price you could actually get. Used for the
    30-minute UPDATE message, where reporting the mid would flatter a position
    that is losing money."""
    bid = (row or {}).get("bid")
    if bid is None:
        return None
    return rules.pnl(position["entry"], float(bid), position["contracts"])["pnl_usd"]