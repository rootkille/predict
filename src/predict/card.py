"""The one card a beginner reads: a verdict, a reason, and the cost.

One timeframe per card. Every line comes from the same functions that decide
the trade, so the card cannot say something the rules do not."""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from . import config

ET = ZoneInfo("America/New_York")
VIEWS = ("day", "30m")
WHAT = {"day": "today's close", "30m": "the next 30 minutes"}


# (text the rules use, what a beginner reads). First match wins.
PLAIN = [
    ("no day-horizon prediction", "There is no forecast for today's close yet. Press New forecast"),
    ("coin flip", "The forecast is too close to 50/50"),
    ("coin-flip", "The forecast is too close to 50/50"),
    ("point opposite ways", "The forecast contradicts itself, so it gives no direction"),
    ("cost floor", "The expected move is too small to cover the costs"),
    ("the spread would eat it", "The expected move is too small to cover the costs"),
    ("real-contract cost", "The option costs more than a typical move would pay back"),
    ("does not pay for itself", "The option costs more than a typical move would pay back"),
    ("news burst", "There is a burst of news, which makes options expensive"),
    ("VIX1D", "Volatility is too high"),
    ("closed slots went", "Today's price has been moving against the forecast"),
    ("every slot call so far", "Today's short forecasts have all been wrong"),
    ("no live chain", "There is no live option price"),
    ("quote is one-sided", "There is no live option price"),
    ("quote at the money", "There is no live option price"),
    ("re-run the analysis", "The price has moved a lot since the forecast. Press New forecast"),
    ("is already open from", "A paper trade is already open"),
    ("lands in the horizon", "A major economic report is due, which can distort option prices"),
]


def plain(reasons: list) -> list:
    out = []
    for r in reasons:
        s = next((b for a, b in PLAIN if a in r), r)
        if s not in out:
            out.append(s)
    return out


def _track(symbol: str, view: str) -> dict:
    from . import scoring
    want = "intraday" if view == "day" else "intraday_short"
    row = next((r for r in scoring.horizon_record(symbol)
                if r["horizon"] == want), None)
    if not row or not row["n"]:
        return {"label": "Not proven", "text": "Not proven (nothing graded yet)",
                "proven": False}
    txt = f"{row['label']} ({row['n']} forecasts, {row['days']} days"
    if row["hit_rate"] is not None:
        txt += (f"; direction right {row['hit_rate']:.0%} of {row['n_calls']}, "
                f"likely between {row['hit_ci'][0]:.0%} and {row['hit_ci'][1]:.0%}")
    return {**row, "text": txt + ")"}


def _cost(chain, spot, side, commission) -> dict | None:
    """What one contract costs now, from the live ask. None without one."""
    from . import ticket
    from .options import max_loss_usd
    row = ticket._nearest_row(chain, spot, side)
    if not row or not row.get("ask") or not row.get("bid"):
        return None
    ask, k = float(row["ask"]), float(row["strike"])
    return {"side": side, "strike": k, "expiry": chain.get("expiry"),
            "cost_usd": round(ask * 100, 2),
            "max_loss_usd": max_loss_usd(ask, commission),
            "break_even": round(k + ask if side == "CALL" else k - ask, 2)}


def _slot_record(symbol: str, now: datetime) -> dict | None:
    """The newest 30-minute forecast that has not expired."""
    from . import scoring
    for _c, _f, r in scoring.iter_records(symbol):
        hz = r.get("horizon") or {}
        try:
            t = datetime.fromisoformat(hz["target_et"])
        except Exception:
            continue
        if t < now:
            return None
        if scoring.horizon_bucket(hz.get("trading_minutes_ahead")) == "intraday_short":
            return r
    return None


def build(symbol: str = "^XSP", view: str = "day",
          now: datetime | None = None) -> dict:
    from . import (data, events, features, options, plan, quality, session, settings,
                   ticket)
    now = now or datetime.now(ET)
    symbol = (symbol or "^XSP").upper()
    view = view if view in VIEWS else "day"
    st = settings.load()
    cfg = st["options"]
    mkt = session.market_status(now)

    sess = ticket.session_of(now)
    fed = events.fed_day(sess)
    tk = ticket.build(symbol, now=now, cfg=cfg)
    spot = tk.get("spot")
    if spot is None:
        spot = ticket._live_spot(symbol, None, now)[0]
    age = tk.get("price_age_sec")
    if age is None and mkt["state"] == "open":
        age = quality.price_age_sec(symbol, now)
    delayed = mkt["state"] == "open" and (
        age is None or age > float(st["predict"]["price_max_age_sec"]))

    out = {"symbol": symbol, "view": view, "about": WHAT[view],
           "generated_at": now.isoformat(timespec="seconds"),
           "price": spot, "price_age_sec": age, "price_delayed": delayed,
           "market": mkt["label"], "range": None, "range_note": None,
           "cost": None, "chance_up": None, "trigger": None, "plan": None,
           "track": _track(symbol, view)}

    prob, side, reasons = None, None, []
    if view == "day":
        d = tk.get("direction") or {}
        prob = d.get("prob_up")
        if tk.get("tradable"):
            side = d.get("side")
        reasons = [r for r in (d.get("reasons") or []) + tk["reasons"]
                   if "nothing to" not in r and "price delayed" not in r]
        try:
            em = session.board(symbol, now).get("expected_move_to_close")
        except Exception:
            em = None
        if em and not fed:      # that range knows nothing of the decision
            out["range"] = [em["lo"], em["hi"]]
            out["range_note"] = "to the close; about 2 days in 3 stay inside"
    else:
        rec = _slot_record(symbol, now)
        if rec:
            p = rec.get("prediction") or {}
            sig = rec.get("options_signal") or {}
            prob = p.get("prob_up")
            reasons = list(sig.get("reasons") or [])
            reasons.append("30-minute calls are information only; "
                           "only the day call is traded on paper")
            out["range"] = p.get("range_85")
            out["range_note"] = (f"by {rec['horizon']['target_et'][11:16]} ET; "
                                 "meant to hold 85% of the time")
            out["made_at"] = (rec.get("created_at") or "")[11:16]
        else:
            reasons = ["there is no current 30-minute forecast"]
    out["chance_up"] = prob
    reasons = plain(reasons)
    left = config.session_close_min(now.date()) - (now.hour * 60 + now.minute)
    too_late = (view == "day" and prob is None and mkt["state"] == "open"
                and left < features.DAY_TICKET_MINUTES)
    if too_late:
        reasons = ["It is too late in the day for a new day forecast"]

    out["fed"] = "unknown" if fed is None else fed
    out["day_label"] = ("Today's close" if sess == now.date()
                        else f"{sess:%A}'s close")
    if mkt["state"] != "open":
        first = "9:45 AM" if view == "day" else "9:30 AM"
        out["verdict"] = "CLOSED"
        out["reason"] = f"The market opens {sess:%A, %b} {sess.day} at 9:30 AM ET"
        out["next_forecast"] = (f"{sess:%A} at {first} ET, if the app is running "
                                "and this Mac is awake")
        out["range"] = out["range_note"] = None
    elif delayed:
        out["verdict"] = "WAIT"
        out["reason"] = "Price delayed: the newest price is too old to act on"
    elif side:
        out["verdict"] = f"PAPER {side}"
        out["reason"] = f"{prob:.0%} chance of rising and every check passed"
    else:
        out["verdict"] = "WAIT"
        out["reason"] = reasons[0] if reasons else "no check passed"
        out["other_reasons"] = reasons[1:]

    if too_late:
        out["trigger"] = "Nothing today. The next day forecast is made at 09:45 ET"
    elif view == "day" and mkt["state"] == "open":
        hi, lo = cfg["call_min_prob"], cfg["put_max_prob"]
        out["trigger"] = (
            f"A new day forecast with the chance of rising at {hi:.0%} or more "
            f"(CALL) or {lo:.0%} or less (PUT)"
            + (f"; it is {prob:.0%} now" if prob is not None else "")
            + ", with every cost and data check passing")

    # how far it is likely to go and by when; before the open the last price
    # stands in for the opening price, which nobody knows yet
    look = plan.outlook(symbol, spot, sess, now) if not delayed else None
    out["ladder"] = look.ladder() if look else []
    if look:
        from . import ranges
        out["ladder_held"] = ranges.table()["checked"]["held_85"]
    out["ladder_from"] = ("now" if mkt["state"] == "open" else "the opening price")

    # what it would cost, on the side the forecast leans to
    if mkt["state"] == "open" and not delayed and spot:
        lean = side or ("PUT" if prob is not None and prob < 0.5 else "CALL")
        try:
            chain = data.fetch_chain_slice(symbol, spot)
        except Exception:
            chain = None
        out["cost"] = _cost(chain, spot, lean, cfg.get("commission_rt_x100") or 0)
        if view == "day" and not too_late:
            out["plan"] = plan.build(tk, side, prob, reasons, spot, now, cfg, chain, look)
    try:
        s = options.stats()
        out["paper"] = {k: s.get(k) for k in ("closed", "wins", "total_pnl_usd", "days")}
    except Exception:
        out["paper"] = None
    if view == "day":
        try:
            from . import lateday
            out["late"] = lateday.summary(now)
        except Exception:
            out["late"] = None
    return out
