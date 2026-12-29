"""The trade plan on the main card: what to do, at what price, until when.

Every trade number is read off the ticket, so the plan cannot disagree with
the rules. What it adds is how likely each level is, from ranges.py. Those
chances assume no skill at direction, which is what every test has shown."""
from __future__ import annotations

from datetime import datetime

from . import ranges


def _usd(x100) -> float | None:
    return None if x100 is None else round(x100 / 100.0, 2)


def cost_check(chain: dict | None, spot: float | None, commission: float,
               now: datetime, look) -> list[dict]:
    """For a CALL and a PUT alike: the cost, the price the index must finish
    past to break even, and how often it gets that far. Only for a contract
    expiring today, because that is the only window that was measured."""
    from .card import _cost
    if not chain or not spot or chain.get("expiry") != now.date().isoformat():
        return []
    out = []
    for side in ("CALL", "PUT"):
        c = _cost(chain, spot, side, commission)
        if not c:
            continue
        # commission is part of breaking even, so it moves the level
        up = side == "CALL"
        fee = (commission or 0) / 10000.0       # cents per contract -> $ per share
        level = round(c["break_even"] + (fee if up else -fee), 2)
        out.append({**c, "break_even": level,
                    "move_needed": round(level - spot, 2),
                    "chance": look.chance_finish(level, up) if look else None})
    return out


def _needs(reasons: list, prob, cfg: dict) -> list[str]:
    hi, lo = cfg["call_min_prob"], cfg["put_max_prob"]
    out = []
    if prob is None:
        out.append("A forecast for today's close")
    elif lo < prob < hi:
        out.append(f"The chance of rising at {hi:.0%} or more for a CALL, or "
                   f"{lo:.0%} or less for a PUT. It is {prob:.0%} now")
    out += [f"This to clear: {r[0].lower() + r[1:]}" for r in reasons
            if "50/50" not in r and "no forecast" not in r]
    return out


def build(tk: dict, side: str | None, prob, reasons: list, spot, now: datetime,
          cfg: dict, chain: dict | None, look) -> dict:
    """`side` is None unless the ticket passed every check."""
    checks = cost_check(chain, spot, cfg.get("commission_rt_x100") or 0, now, look)
    if not side:
        return {"action": "SKIP", "needs": _needs(reasons, prob, cfg),
                "cost_check": checks}
    b, x = tk.get("bid") or {}, tk.get("exit") or {}
    return {
        "action": side,
        "contract": {"strike": b.get("strike"), "expiry": b.get("expiry")},
        "contracts": tk.get("qty_affordable"),
        "buy_limit": _usd(b.get("limit_x100")),
        "never_above": _usd(b.get("ask_x100")),
        "target": {"index": x.get("take_profit"), "option": _usd(x.get("tp_value_x100")),
                   "profit_usd": x.get("profit_x100"),
                   "chance": look.chance_touch(x["take_profit"])
                   if look and x.get("take_profit") else None},
        "stop": {"index": x.get("cut"), "option": _usd(x.get("cut_value_x100")),
                 "loss_usd": x.get("loss_x100"),
                 "chance": look.chance_touch(x["cut"]) if look and x.get("cut") else None},
        "exit_by": x.get("out_by"),
        "max_loss_usd": x.get("max_loss_x100"),
        "cost_check": [c for c in checks if c["side"] == side],
    }


def outlook(symbol: str, spot, session_date, now: datetime):
    try:
        return ranges.outlook(symbol, spot, session_date, now)
    except Exception:
        return None
