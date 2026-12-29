"""What the market is charging — the read the app owes before a trade.

The ticket answers *how*: direction, the number to bid, when to sell. Nothing
in it answers *should*, and the two data investigations this app ran were both
about *should*:

  * 36 years of Cboe daily vol (scripts/backtest_vol_premium.py) price the
    at-the-money straddle and compare it with the move that actually
    happened. E|move| minus the straddle's break-even is NEGATIVE in all
    eight index x hold combinations, from -0.066pp to -0.406pp. Buying index
    vol has not paid on any sample tested, and it gets worse with tenor.

  * Massive's real traded XSP bars (docs/data-sources.md) confirm the chain
    this app quotes is genuine — the closes match to the cent — and show the
    quoted 4–5% spread is not the risk. The real intraday high–low range ran
    76% to 115% of the premium across five sessions.

So there is no edge to recommend and this module does not invent one. Its job,
per the ordering rule recorded in docs/data-sources.md, is to SHOW WHAT THE
MARKET IS CHARGING and to say plainly when the app's own vol estimate is
simply the market's estimate handed back.

That last point is the one number here that could have been an edge, so it is
worth being exact about what a small gap means. `vol.gap_pp` is the app's
blended forecast less the market's quoted IV. A LARGE gap would mean the app
disagrees with the market — either it is right or it is wrong, and there is no
way to tell from one day. A SMALL gap means the app has no information the
market has not already priced, which is not evidence of skill; it is the
default state of any model fitted to publicly quoted vol. Measured live the
gap has been under a point. Read it as "we are pricing the market back at the
market", not as "we are close to fair value".
"""
from __future__ import annotations

from datetime import datetime

TRADING_DAYS = 252.0

# What this app has measured, and what each measurement does NOT establish.
# Static on purpose: these come from investigations that took an afternoon and
# a 36-year CSV, not from a live call, and they should not appear to change
# because the market moved.
EVIDENCE = [
    {
        "claim": "Buying index vol has not paid",
        "detail": "Over 36 years of Cboe daily vol, the realized move minus "
                  "the at-the-money straddle's break-even is negative in all "
                  "8 index x hold combinations (-0.066pp to -0.406pp), and "
                  "worsens monotonically with tenor.",
        "source": "scripts/backtest_vol_premium.py",
    },
    {
        "claim": "The quoted spread is not the fill risk",
        "detail": "Real traded XSP 743 bars ranged 76%-115% of the premium "
                  "high-to-low across five sessions, against a chain that "
                  "quoted a 4-5% spread beside them.",
        "source": "docs/data-sources.md",
    },
    {
        "claim": "The direction call is not calibrated to this account",
        "detail": "The 0.60/0.40 verdict thresholds are shipped defaults, and "
                  "fitting them against this account's own calls was attempted "
                  "on 2026-12-28 and could not produce an answer: 1400 of "
                  "9041 candidate pairs tied at a perfect score, because every "
                  "call above P(up) 0.56 landed on one of two trending days. "
                  "Leave-one-day-out drops the verdict sample from 15 records "
                  "to 1. The defaults stand until the sample spans more days.",
        "source": "settings.json -> options",
    },
]


def annualize(sigma_pct: float | None, minutes: float | None = None) -> float | None:
    """A horizon sigma in percent, restated annually so it can sit beside the
    market's quoted IV. Both are percent-per-sqrt(year); without this the app's
    number and the exchange's number are not comparable and a gap between them
    would be meaningless."""
    if sigma_pct is None:
        return None
    # A "close" read made at 11:22 covers 278 minutes, not a full 390. Scaling
    # it as a whole day understated the app's own vol.
    days = float(minutes) / 390.0 if minutes else 1.0
    return round(float(sigma_pct) * ((TRADING_DAYS / days) ** 0.5), 2)


def _side_charge(row: dict, spot: float | None, sigma_pct: float | None,
                 cost_pct: float, side: str) -> dict | None:
    """What one side of the at-the-money contract costs, and whether a 1-sigma
    day would pay for it. None when the quote is one-sided or absent."""
    if not row or not row.get("bid") or not row.get("ask"):
        return None
    b100 = round(float(row["bid"]) * 100.0)
    a100 = round(float(row["ask"]) * 100.0)
    mid = (b100 + a100) / 2.0
    if mid <= 0:
        return None
    from .options import ATM_DELTA
    gain = (round(ATM_DELTA * (sigma_pct / 100.0 * spot) * 100.0)
            if sigma_pct and spot else None)
    required = round(mid * (1.0 + cost_pct / 100.0))
    gap = (required - gain) if gain is not None else None
    # "covers" is NOT "worth taking". It says the day's 1-sigma move is large
    # enough to pay the contract's cost IF it happens. Whether a 1-sigma move
    # is more likely than not is the question the 36-year backtest answers
    # negatively — which is why nothing here upgrades to a recommendation.
    return {
        "side": side,
        "strike": row.get("strike"),
        "bid_x100": b100,
        "ask_x100": a100,
        "mid_x100": round(mid),
        "quoted_spread_pct": (round((a100 - b100) / mid * 100.0, 1)
                              if mid else None),
        "volume": row.get("volume"),
        "market_iv_pct": row.get("iv"),
        "friction_pct": cost_pct,
        "required_x100": required,
        "sigma_gain_x100": gain,
        "shortfall_x100": gap,
        "covers": bool(gap is not None and gap <= 0),
        "swing_pct": (round(gain / mid * 100.0) if gain else None),
        "immediate_loss_x100": a100 - b100,
    }


def build(symbol: str) -> dict:
    """The market-charge panel for a symbol. Composes the ticket and reads the
    same chain slice it cached; writes nothing anywhere — no Telegram, no
    broker, no log. A missing chain downgrades the charge block to None rather
    than raising, because a panel that invents a price is worse than an empty
    one.

    The charge is quoted for BOTH sides regardless of the day's direction. What
    the market charges does not depend on whether this app recommends a trade,
    and a SKIP day is exactly when the number matters most."""
    from . import data as data_mod
    from . import options as options_mod
    from . import ticket as ticket_mod

    symbol = (symbol or "").strip().upper()
    tk = ticket_mod.build(symbol)
    direction = tk.get("direction") or {}
    spot = tk.get("spot")
    sigma_pct = tk.get("sigma_pct")
    cfg = options_mod._cfg()
    cost_pct = float(cfg.get("cost_pct", 20.0))

    try:
        chain = data_mod.fetch_chain_slice(symbol, spot)
    except Exception:
        chain = None
    rows = (chain or {}).get("rows") or []

    charge = None
    if rows:
        side_row = {}
        for r in rows:
            s = (r.get("side") or "").upper()
            if s in ("CALL", "PUT"):
                side_row[s] = r

        def _at(side: str) -> dict | None:
            # the strike nearest spot on that side
            cands = [r for r in rows
                     if (r.get("side") or "").upper() == side and r.get("strike")]
            if not cands or not spot:
                return None
            row = min(cands, key=lambda r: abs(float(r["strike"]) - float(spot)))
            out = _side_charge(row, spot, sigma_pct, cost_pct, side)
            if out:
                m = options_mod.market_iv(chain, spot, row["strike"], side)
                out["market_iv_pct"] = m["iv_pct"] if m else None
                out["iv_basis"] = m
            return out

        charge = {"expiry": chain.get("expiry"),
                  "spot_ref": chain.get("spot_ref"),
                  "source": chain.get("source"),
                  "fetched_at": chain.get("fetched_at"),
                  "CALL": _at("CALL"), "PUT": _at("PUT")}
        if charge["CALL"] is None and charge["PUT"] is None:
            charge = None

    app_vol = annualize(sigma_pct, tk.get("sigma_minutes"))
    vol = {"app_annualized_pct": app_vol, "gap_pp": None, "note": None,
           "sides": {}}
    if charge:
        for s in ("CALL", "PUT"):
            iv = (charge.get(s) or {}).get("market_iv_pct")
            if iv is None or app_vol is None:
                continue
            g = round(app_vol - float(iv), 2)
            vol["sides"][s] = {"market_iv_pct": round(float(iv), 2),
                               "gap_pp": g}
        # The side the direction points at is the one the trader would buy, so
        # it gets the headline; with no direction there is no side to prefer.
        side = (direction.get("side") or "").upper()
        primary = side if side in vol["sides"] else None
        if primary is None:
            primary = next(iter(vol["sides"]), None)
        if primary:
            vol["gap_pp"] = vol["sides"][primary]["gap_pp"]
            vol["side"] = primary
            g = vol["gap_pp"]
            # Three cases, and only the first is a misreading. When the app is
            # ABOVE the market the tempting conclusion — "our vol is better,
            # buy the cheap contract" — is wrong: the trader pays the MARKET's
            # 8.19, not the app's 10.75, so the gap is worth nothing unless IV
            # then RISES enough to sell it back. Nothing measured here says it
            # will; the 36-year sample says vol sellers are the ones paid.
            if abs(g) < 1.0:
                vol["note"] = (
                    f"the app's forecast is within {abs(g)}pp of what the "
                    f"market charges the {primary} — it is restating the "
                    "market's vol, not beating it")
            elif g > 0:
                vol["note"] = (
                    f"the app forecasts {g}pp MORE vol than the market charges "
                    f"the {primary}. That is not a discount to collect: you "
                    "pay the market's IV, so the gap pays only if IV rises "
                    "and you can sell it back")
            else:
                vol["note"] = (
                    f"the market charges {-g}pp MORE vol than the app "
                    f"forecasts for the {primary} — the contract is priced "
                    "richer than this app's model expects")

    if charge is None:
        stance = "unpriceable"
        stance_note = ("the chain is unreachable, so what the market charges "
                       "is unknown — open the broker chain and read it there")
    else:
        stance = "priced_no_edge"
        stance_note = ("the market's price is shown in full; nothing here "
                       "establishes an edge on either side")

    return {
        "symbol": symbol,
        "generated_at": tk.get("generated_at"),
        "session_date": tk.get("session_date"),
        "tradable": tk.get("tradable"),
        "stance": stance,
        "stance_note": stance_note,
        # The app has never demonstrated an edge, and no number in this panel
        # changes that. Pinned here so no caller can read a favourable
        # `covers` as a recommendation.
        "edge_proven": False,
        "direction": {
            "action": direction.get("action"),
            "side": direction.get("side"),
            "prob_up": direction.get("prob_up"),
            "confidence": direction.get("confidence"),
            "expected_move_pct": direction.get("expected_move_pct"),
            "vix1d": direction.get("vix1d"),
            "reasons": direction.get("reasons") or [],
        },
        "vol": vol,
        "charge": charge,
        "evidence": EVIDENCE,
    }