"""The rule — spec §5. Entry, exit, and the skips.

Every function here is pure: it takes candles, a quote, a chain row and a
Config, and returns a decision. Nothing reaches the network or the clock
directly — the caller supplies `now` and the bars — so spec §10's acceptance
tests can replay recorded or made-up candles through the real code path.

Two things the spec is explicit about and this file keeps explicit:

  * A skipped trigger is logged with its reason and does NOT count as the day's
    trade. `evaluate` therefore always returns a result, and `traded` is a
    separate fact from `reason`.
  * Paper fills buy at the ask and sell at the bid. Both are stored, so the
    record is not flattered by mid prices.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Decision:
    """What one evaluation concluded. `ok` is whether to act; `reason` is
    always populated so a skip is never silent."""
    ok: bool
    reason: str
    side: str | None = None
    skip: bool = False

    def as_log(self) -> dict:
        return {"ok": self.ok, "side": self.side, "reason": self.reason}


# --------------------------------------------------------------- entry timing

def in_entry_window(now, cfg) -> bool:
    """Spec §5: evaluate at each 5-min candle close BETWEEN entry_start and
    entry_end. Inclusive at both ends — spec §10 test 6 is a trigger at 11:35
    with entry_end 11:30, i.e. the window has closed."""
    t = now.time()
    return cfg.entry_start <= t.strftime("%H:%M") <= cfg.entry_end


def confirmed(closes, side: str, level, n: int) -> bool:
    """The last `n` closes all on one side of `level`.

    PUT wants n closes BELOW the PUT level, CALL wants n ABOVE. Fewer candles
    than `n` is never a confirmation — a bot that has only seen one close has
    seen one close. Spec §10 tests 1 and 2 are exactly this boundary.
    """
    if level is None or n < 1:
        return False
    if closes is None or len(closes) < n:
        return False
    recent = list(closes)[-n:]
    if side == "PUT":
        return all(c < level for c in recent)
    if side == "CALL":
        return all(c > level for c in recent)
    return False


# ------------------------------------------------------------------- skipping

def quote_age_sec(quote: dict, now) -> float | None:
    """Seconds since the quote was taken. None when the age cannot be known,
    which every caller treats as STALE rather than as fresh.

    The timestamp arrives as a datetime from an in-process provider and as an
    ISO string from anything that has been through JSON, so both are accepted —
    a TypeError here would land inside the entry path and read as "no decision"
    rather than as the crash it is.

    A NAIVE stamp is also unknown: subtracting it from an aware `now` raises, and
    guessing its zone could turn a five-hour-old price into a fresh one. The real
    provider stamps aware UTC; a naive value means something upstream lost the
    zone, and the safe reading is that the age is not known.
    """
    ts = (quote or {}).get("ts")
    if ts is None:
        return None
    if isinstance(ts, str):
        from datetime import datetime
        try:
            ts = datetime.fromisoformat(ts)
        except ValueError:
            return None
    if ts.tzinfo is None or getattr(now, "tzinfo", None) is None:
        return None
    return (now - ts).total_seconds()


def spread_usd(quote: dict) -> float | None:
    bid, ask = (quote or {}).get("bid"), (quote or {}).get("ask")
    if bid is None or ask is None:
        return None
    return round(float(ask) - float(bid), 4)


def cost_usd(quote: dict, cfg) -> float | None:
    """ask x 100 x contracts — what the trade costs to get in."""
    ask = (quote or {}).get("ask")
    if ask is None:
        return None
    return round(float(ask) * 100.0 * cfg.contracts, 2)


def chase_points(price, level, side: str) -> float:
    """How far past the level price already is. Negative when price has not
    reached the level yet."""
    if price is None or level is None:
        return 0.0
    if side == "PUT":
        return round(float(level) - float(price), 3)
    if side == "CALL":
        return round(float(price) - float(level), 3)
    return 0.0


def entry_gate(cfg, *, price, quote, level, side, trades_today, now) -> Decision:
    """The five skips, in the spec's order. First one that fires wins, so the
    reason recorded is the most fundamental one rather than an arbitrary last.

    Stale is checked LAST among the cheap ones only because the spec lists it
    fourth; a stale quote is checked before any fill is imagined.
    """
    if trades_today >= cfg.max_trades_per_day:
        return Decision(False, "already traded today", side=side, skip=True)

    chase = chase_points(price, level, side)
    if chase > cfg.max_chase_points:
        return Decision(False,
                        f"chased {chase:.2f} pts past the level "
                        f"(max {cfg.max_chase_points:g})", side=side, skip=True)

    spr = spread_usd(quote)
    if spr is None:
        return Decision(False, "no two-sided quote", side=side, skip=True)
    if spr > cfg.max_spread_usd:
        return Decision(False,
                        f"spread {spr:.2f} > max {cfg.max_spread_usd:.2f}",
                        side=side, skip=True)

    cost = cost_usd(quote, cfg)
    if cost is not None and cost > cfg.max_cost_usd:
        return Decision(False,
                        f"cost ${cost:.2f} > max ${cfg.max_cost_usd:.2f}",
                        side=side, skip=True)

    age = quote_age_sec(quote, now)
    if age is None:
        return Decision(False, "quote carries no timestamp", side=side, skip=True)
    if age > cfg.quote_max_age_sec:
        return Decision(False,
                        f"quote is {age:.0f}s old "
                        f"(max {cfg.quote_max_age_sec}s)", side=side, skip=True)

    # The side has to survive the happy path. A gate that returns "clear"
    # without it leaves the caller knowing a trade is allowed but not which one
    # — and the two are not interchangeable.
    return Decision(True, "clear", side=side)


def confirm_side(cfg, *, bars, levels, now) -> tuple[str | None, str]:
    """Which side the CANDLES confirm, and why not if none.

    Split out from evaluate because the two halves of spec §5 read different
    quotes. The confirmation is about INDEX closes past the level; the spread
    and cost caps are about the OPTION premium. Running evaluate on the index
    quote applies the option's caps to a quote that has no bid or ask at all,
    and every entry is refused "no two-sided quote" — which is what happened
    the first time this was wired up, and it looks exactly like a market that
    never triggered.
    """
    if not in_entry_window(now, cfg):
        return None, "outside the entry window"
    if not levels.get("ready"):
        return None, levels.get("why") or "levels not ready"
    closes = [b[4] for b in (bars or []) if b[4] is not None]
    if not closes:
        return None, "no candles yet"
    for side, level in (("PUT", levels.get("put")), ("CALL", levels.get("call"))):
        if confirmed(closes, side, level, cfg.confirm_candles):
            return side, "clear"
    return None, "no side confirmed"


def evaluate(cfg, *, bars, quote, levels, trades_today, now) -> Decision:
    """Confirm, then gate — for the case where the quote passed in IS the thing
    being bought. A caller trading the index itself uses this; a caller buying an
    option must use confirm_side and gate the option quote instead.

    `bars` are completed 5-min candles, newest last, each
    (timestamp, open, high, low, close). `levels` is levels.resolve()'s dict.
    """
    price = (quote or {}).get("last")
    side, why = confirm_side(cfg, bars=bars, levels=levels, now=now)
    if side is None:
        return Decision(False, why, skip=True)
    # A side that confirms but is gated is still reported: the skip reason is
    # the interesting fact, and spec §5 wants the skip logged.
    return entry_gate(cfg, price=price, quote=quote, level=levels.get(
        "put" if side == "PUT" else "call"), side=side,
        trades_today=trades_today, now=now)


# ----------------------------------------------------------------------- exit

def premium_stop_price(entry: float, cfg) -> float:
    """entry x (1 + stop_pct/100). stop_pct is negative, so this is below."""
    return round(float(entry) * (1 + cfg.stop_pct / 100.0), 4)


def target_price(entry: float, cfg) -> float:
    return round(float(entry) * (1 + cfg.target_pct / 100.0), 4)


def crossed_level(close, level, side: str) -> bool:
    """Did a 5-min close go back across the trigger level?

    A PUT was taken below the PUT level, so it is invalidated by a close back
    ABOVE it; a CALL by a close back BELOW. "Back across" is the level itself
    being retaken, not merely approached.
    """
    if close is None or level is None:
        return False
    if side == "PUT":
        return float(close) > float(level)
    if side == "CALL":
        return float(close) < float(level)
    return False


def reached_manual_target(price, cfg, side: str) -> bool:
    """§4's optional manual targets (PUT 735.5, CALL 743). Only in manual
    level mode, and only when the trader configured one."""
    tgt = cfg.manual_target(side)
    if tgt is None or price is None:
        return False
    tgt = float(tgt)
    return price <= tgt if side == "PUT" else price >= tgt


def exit_decision(cfg, *, position, bid, last_close, price, now) -> Decision | None:
    """The exit ladder, first one that fires wins (spec §5).

    Order matters and is the spec's: the premium stop is checked before the
    level stop, so a gap that blows through both reports `stop` rather than
    `level`. Returns None to hold.
    """
    if not position:
        return None
    side = position["side"]
    entry = position["entry"]

    # 1) premium stop
    floor = premium_stop_price(entry, cfg)
    if bid is not None and float(bid) <= floor:
        return Decision(True, "stop", side=side)

    # 2) level stop — a 5-min close back across the trigger level
    if crossed_level(last_close, position.get("level"), side):
        return Decision(True, "level", side=side)

    # 3) target — premium, or the manual index target
    cap = target_price(entry, cfg)
    if bid is not None and float(bid) >= cap:
        return Decision(True, "target", side=side)
    if reached_manual_target(price, cfg, side):
        return Decision(True, "target", side=side)

    # 4) time
    if now.time().strftime("%H:%M") >= cfg.hard_exit:
        return Decision(True, "time", side=side)

    return None


# -------------------------------------------------------------------- strikes

def strike_nearest(price, strikes) -> float | None:
    """§5: strike nearest the current price."""
    if price is None or not strikes:
        return None
    return min(strikes, key=lambda s: abs(float(s) - float(price)))


def pnl(entry: float, exit_px: float, contracts: int) -> dict:
    """Paper P/L on the real fills: bought at the ask, sold at the bid.

    Index points are not dollars per contract — the contract moves 100x the
    index — so a point of premium is $100 per contract.
    """
    pts = float(exit_px) - float(entry)
    usd = round(pts * 100.0 * int(contracts), 2)
    pct = round(pts / float(entry) * 100.0, 2) if entry else None
    return {"pnl_usd": usd, "pnl_pct": pct, "points": round(pts, 4)}