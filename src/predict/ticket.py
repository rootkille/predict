"""The trade ticket: direction for the DAY → the number to bid → when to sell.

Three questions, answered in order, each from numbers the trader can check:

1. DIRECTION. Which side of the day — CALL or PUT, or nothing worth doing.
   The intraday board answers "what happened in the last 30 minutes"; this
   answers "what is today". It is the day-horizon prediction's P(up), the
   same calibrated number the verdict layer gates on, confirmed against the
   slots that have already closed. A day thesis the tape is contradicting is
   not a direction, it is a hope, so disagreement demotes it to SKIP.

2. BID. The limit price to work, taken from the LIVE chain at the strike you
   would actually buy — not from the model. The model prices a 30-minute
   tenor that no exchange sells; it has been observed quoting ~$29/contract
   against a real chain mid of ~$207. Every number in this step is the
   chain's, labelled with when it was quoted.

3. EXIT. Take-profit at the 1-sigma level, cut at ~0.4 sigma adverse, out by
   the time stop — in index points AND in dollars per contract, because a
   small account sizes by dollars.

WHAT THIS IS NOT. There is no such thing as a risk-free trade, and this
module refuses to imply one. The maximum loss is stated on the ticket: the
premium paid plus the round-trip cost, per contract, times the contract
count. A ticket that cannot price that loss cannot be traded, and says so.

Nothing here raises into the caller: a missing chain, a missing day record or
a dead feed downgrades the ticket to an explicit "cannot trade this", never
to a confident number built on nothing.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from . import config

ET = ZoneInfo("America/New_York")

# ATM identity, not a knob — the same constant the verdict layer uses, so the
# ticket and the verdict can never disagree about what a point of spot is
# worth on the contract.
from .options import ATM_DELTA  # noqa: E402

# One equity index option = 100 units of the index. Same literal the verdict
# layer multiplies by; there is no named constant for it over there either.
CONTRACT_MULT = 100.0

# Round-trip commission in cents per contract, when settings do not say.
# $0.65 a leg is a common US retail rate for an index option; several brokers
# charge nothing, and the difference is the whole trade at these premiums —
# $1.30 of friction on a $1.65 contract is 79% of the money at risk. So it is
# a SETTING, not an assumption this module gets to make for you. The SPREAD is
# not in here: that is measured off the live quote per trade, because a flat
# guess is exactly what made the old cost model wrong in both directions.
COMMISSION_RT_X100 = 130.0


# ------------------------------------------------------------------ inputs

def session_of(now: datetime):
    """The session this ticket is about.

    Not "today". On a holiday, or after the bell, the day being traded is the
    next one that has a tape — and that is exactly the session a day-horizon
    analysis run now will aim at. Matching the record against the literal
    calendar date made the ticket look for a Monday prediction on a Monday
    morning and find nothing, because the record it had was right and the
    question was wrong."""
    d = now.date()
    if config.is_trading_day(d):
        cm = config.session_close_min(d)
        if now.hour * 60 + now.minute < cm:
            return d                      # before the bell: today is the day
    d = d + timedelta(days=1)
    while not config.is_trading_day(d):
        d = d + timedelta(days=1)
    return d


def _day_record(symbol: str, now: datetime) -> dict | None:
    """The stored prediction whose horizon IS the day — the one that answers
    "where does this session close", as opposed to the 30-minute slot calls.

    The "is it the day" test is features.is_day_horizon. This used to filter on
    a prefix of the horizon LABEL, which let through the case that mattered: a
    "close" horizon asked late in the day. On 2026-12-24 at 12:48 there were 14
    trading minutes left, the label read "today's close (13:00 ET)", and that
    14-minute forecast became THE day thesis for the ticket. The span test in
    features.is_day_horizon rejects it, and features already prints the minutes
    left in the label so the trader can see why. The label is also free text the
    model can reword, so it was never a safe test to begin with."""
    from . import features as features_mod, scoring
    target_day = session_of(now)
    best = None
    try:
        for f in sorted(config.DATA_DIR.glob("*.json"), reverse=True):
            if scoring.is_state_file(f.name):
                continue
            try:
                rec = json.loads(f.read_text())
            except Exception:
                continue
            if (rec.get("symbol") or "").upper() != symbol.upper():
                continue
            hz = rec.get("horizon") or {}
            tgt = hz.get("target_et")
            if not tgt:
                continue
            try:
                t = datetime.fromisoformat(tgt)
            except Exception:
                continue
            if t.tzinfo is None:
                t = t.replace(tzinfo=ET)
            if t.date() != target_day:
                continue
            # the day ticket wants the CLOSE and a full session behind it, not a
            # 30-min slot that happens to expire later the same day
            if not features_mod.is_day_horizon(rec):
                continue
            if best is None:
                best = rec
    except Exception:
        return None
    return best


def _slot_consensus(symbol: str, now: datetime) -> dict:
    """What the 30-minute slots that have ALREADY CLOSED actually did.

    This is evidence, not a signal: it cannot tell you where the day goes,
    but it can tell you whether the day thesis is being contradicted. Read
    from the session board because that is where slot status and the graded
    hit rate are computed — reimplementing it here would let the two drift.
    On a holiday or a pre-open the board has nothing done, and this is empty,
    which correctly means "no evidence either way"."""
    from . import session as session_mod
    out = {"done": 0, "up": 0, "down": 0, "flat": 0, "calls": [], "as_of": None}
    try:
        board = session_mod.board(symbol, now)
        slots = board.get("slots") or []
    except Exception:
        return out
    for s in slots:
        if s.get("status") != "done":
            continue
        d = s.get("actual_dir")
        if not d:
            continue
        out["done"] += 1
        out[d if d in ("up", "down") else "flat"] += 1
        out["as_of"] = s["start"]
        p = s.get("prediction") or {}
        if p.get("direction"):
            out["calls"].append({"slot": s["start"], "direction": p["direction"],
                                 "hit": p.get("hit")})
    return out


# ------------------------------------------------------------------ step 1

def direction(symbol: str, rec: dict | None, consensus: dict,
              cfg: dict, now: datetime) -> dict:
    """CALL / PUT / SKIP for the day, with the evidence behind it."""
    out = {"action": "SKIP", "side": None, "prob_up": None, "source": None,
           "reasons": [], "confidence": None}

    if not cfg.get("enabled", True):
        out["reasons"].append("options layer disabled in settings")
        return out

    prob = None
    if rec:
        pr = rec.get("prediction") or {}
        prob = pr.get("prob_up")
        out["source"] = "day-horizon prediction"
        out["as_of"] = rec.get("created_at")
        out["confidence"] = pr.get("confidence")
    if prob is None:
        out["reasons"].append(
            "no day-horizon prediction stored for today — run an analysis "
            "with the 'close' horizon first")
        return out

    out["prob_up"] = round(float(prob), 3)
    if (rec.get("prediction") or {}).get("direction_conflict"):
        out["reasons"].append("the probability and the price target point "
                              "opposite ways — no direction")
    p = float(prob)

    # --- the tape has to agree, or the day thesis is contradicted -----------
    disagree = []
    done = consensus.get("done") or 0
    if done:
        up, down = consensus.get("up", 0), consensus.get("down", 0)
        # a clear majority against the lean, on slots that have closed
        if p >= cfg["call_min_prob"] and down > up:
            disagree.append(f"{down} of {done} closed slots went DOWN against a CALL lean")
        elif p <= cfg["put_max_prob"] and up > down:
            disagree.append(f"{up} of {done} closed slots went UP against a PUT lean")
        hits = [c for c in consensus.get("calls", []) if c.get("hit") is not None]
        if len(hits) >= 2:
            wrong = sum(1 for c in hits if not c["hit"])
            if wrong == len(hits):
                disagree.append(
                    f"every slot call so far ({len(hits)}) has been wrong")
    out["slots"] = {"done": done, "up": consensus.get("up", 0),
                    "down": consensus.get("down", 0), "disagree": disagree}

    # --- the move has to be worth trading ----------------------------------
    move_pct = ((rec.get("features") or {}).get("horizon_sigma_pct")
                or (rec.get("snapshot_at_analysis") or {}).get("sigma_pct"))
    out["expected_move_pct"] = move_pct
    if move_pct is not None and move_pct < cfg["min_move_pct"]:
        out["reasons"].append(
            f"expected move {move_pct:.2f}% is under the {cfg['min_move_pct']}% "
            f"floor — the spread would eat it")

    vix = ((rec.get("features") or {}).get("vol_proxies") or {}).get("^VIX1D")
    out["vix1d"] = vix
    if vix is not None and vix > cfg["max_vix1d"]:
        out["reasons"].append(f"VIX1D {vix:.1f} is above the {cfg['max_vix1d']} veto")

    if disagree:
        out["reasons"].extend(disagree)
    if out["reasons"]:
        return out

    if p >= cfg["call_min_prob"]:
        out["action"], out["side"] = "CALL", "CALL"
    elif p <= cfg["put_max_prob"]:
        out["action"], out["side"] = "PUT", "PUT"
    else:
        out["reasons"].append(
            f"P(up) {p:.2f} sits in the coin-flip band "
            f"({cfg['put_max_prob']:.2f}–{cfg['call_min_prob']:.2f}) — no edge")
    return out


# ------------------------------------------------------------------ step 2

def _hhmm_et(iso) -> str | None:
    """'2026-12-23T18:00:00+00:00' → '13:00 ET'. None on anything unparseable
    — a quote with no readable timestamp should say so, not print a blank."""
    if not iso:
        return None
    try:
        d = datetime.fromisoformat(str(iso))
    except Exception:
        return None
    if d.tzinfo is not None:
        d = d.astimezone(ET)
    return d.strftime("%H:%M ET")


def _nearest_row(chain: dict | None, spot: float | None, side: str) -> dict | None:
    """The strike closest to spot on this side.

    `data.chain_row_for` only matches an EXACT strike, which is right for a
    lookup the caller picked — but the strike list is not guaranteed to
    contain round(spot): XSP quotes 1-wide, SPX 5-wide, and some series go
    wider still. The ticket's job is to name a tradeable strike, so it picks
    the nearest and refuses rather than guessing when none is quoted."""
    if not chain or not spot:
        return None
    want = side.lower()   # the chain says "call"/"put"; the ticket says "CALL"
    rows = [r for r in (chain.get("rows") or [])
            if r.get("side") == want and r.get("strike") is not None]
    if not rows:
        return None
    return min(rows, key=lambda r: abs(float(r["strike"]) - float(spot)))


def bid(side: str, chain: dict | None, spot: float | None,
        cfg: dict, sigma_pct: float | None) -> dict:
    """The number to bid, from the chain you can actually trade.

    Returns action='no-quote' rather than a model number when the chain is
    unreachable: a limit price invented from a 30-minute tenor model is worse
    than no price, because it looks like one."""
    out = {"action": "no-quote", "source": None, "reasons": []}
    if side not in ("CALL", "PUT"):
        out["reasons"].append("no direction — nothing to bid")
        return out
    if not chain or not chain.get("rows"):
        out["reasons"].append(
            "no live chain quote — do not trade blind; open the broker chain "
            "and read the bid/ask yourself")
        return out

    row = _nearest_row(chain, spot, side)
    if row is None:
        out["reasons"].append(
            f"no {side} quote at the money in the {chain.get('expiry')} "
            f"slice — read the strike off the broker chain")
        return out
    if not row.get("bid") or not row.get("ask"):
        out["reasons"].append(
            f"the {row.get('strike')}{side[0]} quote is one-sided or empty — "
            f"do not work an order into a market with no other side")
        return out

    bid_x100 = round(float(row["bid"]) * 100.0)
    ask_x100 = round(float(row["ask"]) * 100.0)
    mid_x100 = (bid_x100 + ask_x100) / 2.0
    spread_pct = round((ask_x100 - bid_x100) / mid_x100 * 100.0, 1) if mid_x100 else None

    # Work the limit AT the mid. Crossing to the ask pays the whole spread up
    # front on a trade whose whole edge is thinner than the spread.
    limit_x100 = round(mid_x100)
    walk_x100 = round((ask_x100 - bid_x100) / 2.0)

    # does the move pay for it? 1 sigma of spot, at ATM delta, in dollars
    gain_x100 = None
    if sigma_pct and spot:
        gain_x100 = round(ATM_DELTA * (sigma_pct / 100.0 * spot) * CONTRACT_MULT)

    # THE QUOTED SPREAD IS NOT THE FILL RISK, and showing only the spread was
    # the one number missing from this ticket. Measured off real traded prices —
    # Massive's daily bars for O:XSP261228C00743000, 2026-12-24 — the 743 call's
    # high was 2.28 and its low 0.84 on 1,098 contracts: a range of 90% of the
    # 1.60 close, across five sessions 76% to 115%. The chain that produced this
    # ticket quoted a 5% spread beside it. So "limit at the mid, never above the
    # ask" is an instruction whose OUTCOME varies by most of the premium, and the
    # trader was being shown the smaller number.
    #
    # A 1-sigma day is the honest scale for that, and the app already computes
    # one: gain_x100 is the option's own move at ATM delta. As a share of what
    # the contract costs it says whether the levels in step 3 are reachable or
    # are noise — at 124% they are noise, and no exit rule survives that.
    swing_pct = None
    if gain_x100 and limit_x100:
        swing_pct = round(gain_x100 / float(limit_x100) * 100.0)

    out.update({
        "action": "quote",
        "side": side,
        "expiry": chain.get("expiry"),
        "strike": row.get("strike"),
        "bid_x100": bid_x100,
        "ask_x100": ask_x100,
        "mid_x100": round(mid_x100),
        "limit_x100": limit_x100,
        "walk_up_x100": walk_x100,
        "never_above_x100": ask_x100,
        "spread_pct": spread_pct,
        "swing_pct": swing_pct,
        "volume": row.get("volume"),
        # The IV you are PAYING, not the one we model. Carried through to the
        # analysis panel so the app's vol estimate can be set beside the
        # market's instead of being compared to itself.
        "iv": row.get("iv"),
        "quoted_at": chain.get("fetched_at"),
        # the same instant as New York wall clock, because "18:00Z" next to a
        # "quoted" label reads as a stale price when it is six minutes old
        "quoted_hhmm": _hhmm_et(chain.get("fetched_at")),
        "source": chain.get("source"),
        "gain_x100": gain_x100,
        # the honest cost of being wrong about the fill: you paid the ask, the
        # position is worth the bid the moment it is open
        "immediate_loss_x100": ask_x100 - bid_x100,
    })
    return out


# ------------------------------------------------------------------ step 3

def exit_plan(side: str, spot: float | None, sigma_pct: float | None,
              bid_out: dict, cfg: dict, now: datetime,
              close_min: int | None = None) -> dict:
    """Take-profit, cut, and out-by — in points and in dollars per contract.

    The levels are the signal's own: take-profit is the 1-sigma move the
    prediction actually claims, the cut is where ~half the premium is gone,
    and the time stop is the theta cliff. Marking them in dollars is what
    makes them usable — a small account does not think in index points."""
    out = {"action": "none", "reasons": []}
    if side not in ("CALL", "PUT") or not spot:
        out["reasons"].append("no direction or no spot — nothing to plan an exit for")
        return out
    if not sigma_pct:
        out["reasons"].append(
            "no volatility estimate for this horizon — the levels would be "
            "invented, so there are none")
        return out

    call = side == "CALL"
    pts = sigma_pct / 100.0 * spot
    adverse = 0.4 * pts
    tp = round(spot + pts, 2) if call else round(spot - pts, 2)
    sl = round(spot - adverse, 2) if call else round(spot + adverse, 2)

    # out-by: the session bell. Holding past it turns a day trade into an
    # overnight position with an expiry attached.
    cm = close_min if close_min is not None else config.session_close_min(now.date())
    out_by = now.replace(hour=cm // 60, minute=cm % 60, second=0, microsecond=0)
    if now >= out_by:
        out_by = out_by + timedelta(days=1)
        while not config.is_trading_day(out_by.date()):
            out_by = out_by + timedelta(days=1)

    out.update({
        "action": "plan",
        "side": side,
        "take_profit": tp,
        "cut": sl,
        "out_by": out_by.strftime("%H:%M"),
        "out_by_date": out_by.date().isoformat(),
        "sigma_pts": round(pts, 2),
        "adverse_pts": round(adverse, 2),
    })

    limit_x100 = bid_out.get("limit_x100")
    if not limit_x100:
        out["reasons"].append(
            "no contract quote — the levels above are index points only, "
            "with no dollar value attached")
        return out

    # --- the dollars -------------------------------------------------------
    # A contract's value moves ~delta x the index move. Everything else here
    # is friction, and the friction is MEASURED from the quote in front of us
    # (you cross the spread in and out) plus a commission allowance — not a
    # flat percentage of the premium. A flat 20% is a fine blanket guess when
    # nobody has seen the chain; once the chain is in hand it understates a
    # wide-spread trade and overstates a tight one, and the ticket would be
    # pricing risk it has already looked up.
    spread_x100 = bid_out.get("ask_x100", 0) - bid_out.get("bid_x100", 0)
    comm_x100 = cfg.get("commission_rt_x100")
    comm_x100 = COMMISSION_RT_X100 if comm_x100 is None else float(comm_x100)
    # The setting is cents per CONTRACT, which is what a broker statement shows
    # ("$0.65 a leg"); everything above is cents per SHARE, because the chain
    # quotes per share. A contract is CONTRACT_MULT shares, so the setting has
    # to come down by that factor before it can be added to a spread. Without
    # the conversion the default 130 lands as $130 of friction on a ~$165
    # contract, the cost floor rejects every ticket the verdict lets through,
    # and the 79% figure in COMMISSION_RT_X100's comment becomes true for the
    # wrong reason.
    friction_x100 = round(spread_x100 + comm_x100 / CONTRACT_MULT)

    # worth at the take-profit / at the cut, holding delta and time value
    # roughly put (delta rises into the move, theta takes some back)
    delta_pts_x100 = ATM_DELTA * CONTRACT_MULT
    tp_value_x100 = round(limit_x100 + delta_pts_x100 * pts)
    cut_value_x100 = round(limit_x100 - delta_pts_x100 * adverse)

    profit_x100 = tp_value_x100 - limit_x100 - friction_x100
    loss_x100 = limit_x100 - cut_value_x100 + friction_x100
    # the worst case is not the cut: it is the contract going to zero
    # priced at the ASK, because that is what a fill can cost; the ask already
    # contains the entry spread
    from .options import max_loss_usd
    ask_x100 = bid_out.get("ask_x100") or limit_x100
    max_loss_x100 = round(max_loss_usd(ask_x100 / 100.0, comm_x100))
    strike = bid_out.get("strike")
    breakeven = None
    if strike is not None:
        ask = ask_x100 / 100.0
        breakeven = round(float(strike) + ask if call else float(strike) - ask, 2)

    out.update({
        "limit_x100": limit_x100,
        "tp_value_x100": tp_value_x100,
        "cut_value_x100": cut_value_x100,
        "profit_x100": profit_x100,
        "loss_x100": loss_x100,
        "max_loss_x100": max_loss_x100,
        "breakeven_price": breakeven,
        "friction_x100": friction_x100,
        "reward_risk": (round(profit_x100 / loss_x100, 2)
                        if loss_x100 and loss_x100 > 0 else None),
        # index points the spot has to travel before the trade is level
        "breakeven_move": round(friction_x100 / delta_pts_x100, 2),
        "commission_rt_x100": comm_x100,
    })
    return out


# ------------------------------------------------------------------ assemble

def _live_spot(symbol: str, fallback: float | None,
               now: datetime | None = None) -> tuple[float | None, str]:
    """The price a trade would actually be struck at, right now.

    Falls back to the record's spot only when every feed is down, and says which
    one it used so the caller can see the difference.

    "live" is NOT one thing, and three separate ways of getting this wrong have
    now been seen in production on ^XSP:

    1. The native feed lags. Yahoo does not stream indices intraday; on
       2026-12-28 at 09:46 the last ^XSP bar was 09:31 — 15.7 minutes old — and
       quality.check_feed() says so. The ticket was printing that stale number
       labelled "live" while the session panel two cards down showed the bridged
       price, because the bridge lives in quality.py and this function never
       called it. The bridge is preferred whenever the native feed is lagging.

    2. The daily bar has not published yet. At 09:45 the newest DAILY close was
       2026-12-24's 743.09 — a prior session — and the frozen-feed repair in
       data.fetch_quote only fires when fast_info equals the SECOND-newest
       close, so it did not fire and 743.09 was returned labelled "live". A
       prior session's close is now detected by date and reported as
       "prior_close", never as "live".

    3. A model number is passed off as a market number. That is "record".

    A ticket that strikes a contract and sets a bid off any of these without
    naming it is pricing a day trade at a price the trader cannot see."""
    now = now or datetime.now(ET)

    # 1. the native feed, and whether it is actually fresh
    last = src = None
    bar_date = None
    try:
        from . import data as data_mod
        q = data_mod.fetch_quote(symbol) or {}
        last = q.get("last_price")
        bar_date = q.get("last_bar_date")
        if last:
            src = "daily_close" if q.get("price_source") == "daily" else "live"
            # A price equal to a daily close from an EARLIER session is not a
            # quote for today, however fresh the fetch was. Yahoo publishes the
            # session's daily bar some minutes into the session, so early in the
            # day last_bar_date is yesterday and last_price is yesterday's close.
            if src == "live" and bar_date and bar_date != now.date().isoformat() \
                    and config.is_trading_day(now.date()):
                src = "prior_close"
    except Exception:
        pass

    # 2. the bridge, when the native feed cannot be trusted to be current
    try:
        from . import quality as quality_mod
        feed = quality_mod.check_feed(symbol) or {}
        lagging = bool(feed.get("lagging")) or bool(feed.get("no_intraday"))
        if lagging or src in (None, "daily_close", "prior_close"):
            bridged, note = quality_mod.bridged_price(symbol, now)
            if bridged:
                return float(bridged), "bridged"
    except Exception:
        pass

    if last:
        return float(last), src
    if fallback:
        return float(fallback), "record"
    return None, "none"


def build(symbol: str, now: datetime | None = None,
          cfg: dict | None = None) -> dict:
    """The full ticket. Never raises; degrades to an explicit 'cannot trade'."""
    now = now or datetime.now(ET)
    symbol = (symbol or "^XSP").upper()
    from . import settings as settings_mod
    cfg = cfg or settings_mod.load().get("options", {})

    t: dict = {"symbol": symbol, "generated_at": now.isoformat(timespec="seconds"),
               "tradable": False, "reasons": []}

    sess = session_of(now)
    t["session_date"] = sess.isoformat()
    if not config.is_trading_day(now.date()):
        t["market"] = "closed"
        t["reasons"].append(
            f"{now:%A %d %b} is not a trading day — this ticket is for the "
            f"{sess:%A %d %b} session, which has not opened")
    elif now.hour * 60 + now.minute >= config.session_close_min(now.date()):
        # past the bell there is no day trade left to make; saying "out by
        # 16:00" at 16:30 would be a number with no action behind it
        t["market"] = "after-hours"
        t["reasons"].append(
            "the session has closed — this ticket describes a trade that "
            "cannot be entered today")

    # --- what is already on the table --------------------------------------
    # A ticket is an instruction to a trader, and an instruction that ignores
    # the position already open is either a duplicate ("buy a PUT" while a PUT
    # is open) or a reversal (CALL while a PUT is open) — and evaluate() has a
    # flip guard whose entire job is to stop wobbly P(up) reads flipping an
    # open position. The ticket has to report the same thing, or the trader
    # reads two pages that disagree.
    try:
        from . import options as options_mod
        pos = options_mod.open_position(symbol, now)
    except Exception:
        pos = None
    if pos:
        t["position"] = {
            "side": pos.get("side"),
            "action": pos.get("action"),
            "strike": pos.get("strike"),
            "premium": pos.get("premium"),
            "premium_source": pos.get("premium_source"),
            "target_et": pos.get("target_et"),
            "opened_at": pos.get("opened_at"),
            "exit_target": pos.get("exit_target"),
            "exit_stop": pos.get("exit_stop"),
            "expiry": (pos.get("chain") or {}).get("expiry"),
        }
        t["reasons"].append(
            f"a paper {str(pos.get('side') or '?').upper()} "
            f"{pos.get('strike')} is already open from "
            f"{(pos.get('created_at') or '?')[11:16] or '?'} ET — this ticket "
            f"describes a second, separate bet; do not average into it without "
            f"deciding that first")

    rec = _day_record(symbol, now)
    consensus = _slot_consensus(symbol, now)
    d = direction(symbol, rec, consensus, cfg, now)
    t["direction"] = d

    if not rec:
        t["reasons"].extend(d["reasons"])
        t["bid"] = bid(d["side"], None, None, cfg, None)
        t["exit"] = exit_plan(d["side"], None, None, t["bid"], cfg, now)
        return t

    feats = rec.get("features") or {}
    snap = rec.get("snapshot_at_analysis") or {}
    rec_spot = feats.get("spot") or snap.get("spot")
    sigma_pct = feats.get("horizon_sigma_pct") or snap.get("sigma_pct")
    t["sigma_pct"] = sigma_pct
    t["sigma_minutes"] = (rec.get("horizon") or {}).get("trading_minutes_ahead")
    t["spot_as_of"] = rec.get("created_at")

    # The strike you buy and the levels you exit at are a function of the
    # price NOW, not the price when the model last spoke. Pricing a chain
    # slice against a stale spot picks a strike that is no longer at the
    # money, so the live quote leads and the record's spot is kept only to
    # say how far the thesis has moved since it was made.
    spot, spot_src = _live_spot(symbol, rec_spot)
    t["spot"] = spot
    t["spot_source"] = spot_src
    t["record_spot"] = rec_spot
    # "live", "daily_close", "bridged" and "prior_close" are all prices fetched
    # now, however stale; only "record" is the model's own number, and comparing
    # that against itself is meaningless
    if rec_spot and spot and spot_src != "record":
        drift = round((spot - rec_spot) / rec_spot * 100.0, 2)
        t["spot_drift_pct"] = drift
        if abs(drift) >= 0.5:
            t["reasons"].append(
                f"the model's price has moved {drift:+.2f}% since it spoke — "
                f"re-run the analysis before acting on this ticket")

    chain = None
    try:
        from . import data as data_mod
        chain = data_mod.fetch_chain_slice(symbol, spot)
    except Exception:
        chain = None
    t["chain"] = ({k: v for k, v in chain.items() if k != "rows"} if chain else None)

    b = bid(d["side"], chain, spot, cfg, sigma_pct)
    t["bid"] = b
    t["exit"] = exit_plan(d["side"], spot, sigma_pct, b, cfg, now)

    # --- account size and position sizing -----------------------------------
    # The ticket gives a price but never a quantity, and on a small account the
    # count is the whole position. Saying it out loud leaves no ambiguity, and
    # restating the worst case as a share of the account turns "−$165/ct" into
    # "−$165/ct (83% of account)" so the concentration is visible before the
    # trade rather than after.
    #
    # UNITS, which is the part that is easy to get wrong: bid_x100, limit_x100
    # and max_loss_x100 are all CENTS PER SHARE (the chain quotes per share).
    # One contract is CONTRACT_MULT shares, so one contract costs
    # x100 * CONTRACT_MULT cents, i.e. x100 * CONTRACT_MULT / 100 dollars. At
    # the standard 100 multiplier that is numerically x100 again, but written
    # through CONTRACT_MULT it stays right if the multiplier ever changes.
    try:
        acct_size = float(settings_mod.load().get("predict", {}).get(
            "account_size", config.ACCOUNT_SIZE))
    except Exception:
        acct_size = config.ACCOUNT_SIZE
    if acct_size > 0:
        limit_x100 = b.get("limit_x100") or 0
        if limit_x100 > 0:
            cost_per_ct = limit_x100 * CONTRACT_MULT / 100.0
            # Not clamped to 1: if the account cannot buy a single contract,
            # the ticket should read "0 contracts", not imply it can.
            t["qty_affordable"] = int(acct_size / cost_per_ct)
            # Worst case is the premium plus the round-trip friction, and on a
            # one-contract account that IS the whole account at risk.
            max_loss_x100 = t["exit"].get("max_loss_x100") or 0
            if max_loss_x100 > 0:
                risk_usd = max_loss_x100 * CONTRACT_MULT / 100.0
                t["max_loss_pct_of_account"] = round(risk_usd / acct_size * 100)

    # --- can this actually be traded? --------------------------------------
    if d["action"] != "SKIP":
        t["reasons"].extend(d["reasons"])
    if b["action"] != "quote":
        t["reasons"].extend(b["reasons"])
    if t["exit"].get("action") != "plan":
        t["reasons"].extend(t["exit"]["reasons"])

    # --- is the price current? ---------------------------------------------
    # A 30-minute call on a 15-minute-old price is half over before it starts.
    # Only asked while the market is open; overnight the last bar is the price.
    age = limit = None
    if "market" not in t and now.hour * 60 + now.minute >= config.MARKET_OPEN_MIN:
        from . import quality as quality_mod
        try:
            limit = float(settings_mod.load()["predict"]["price_max_age_sec"])
        except Exception:
            limit = 60.0
        age = quality_mod.price_age_sec(symbol, now)
        t["price_delayed"] = age is None or age > limit
        try:
            q_age = (now - datetime.fromisoformat(chain["fetched_at"])).total_seconds()
            t["quote_fetched_sec_ago"] = round(max(q_age, 0.0))
        except Exception:
            pass
    t["price_age_sec"] = age
    if t.get("price_delayed"):
        t["reasons"].append(
            "price delayed — the newest price is "
            + (f"{age:.0f} seconds old" if age is not None else "unavailable")
            + f" and the limit is {limit:.0f}")

    if d["action"] != "SKIP" and b["action"] == "quote" \
            and not t.get("price_delayed") and "market" not in t:
        t["tradable"] = True
        x = t["exit"]
        # Does the move the model actually claims pay for the trade? The
        # bar is the FRICTION it costs to be in and out, measured off this
        # quote — not a percentage of the premium. Requiring a 1σ move to be
        # worth more than the whole contract costs is a different question
        # (it is the old verdict-layer gate) and it is unreachable for any
        # horizon shorter than a week, which is why this system has never
        # once produced a trade. The premium is the RISK, and the exit plan
        # prices that separately as max_loss_x100.
        friction = x.get("friction_x100")
        rr = x.get("reward_risk")
        t["edge_check"] = {
            "gain_x100": round(ATM_DELTA * (sigma_pct / 100.0 * spot) * CONTRACT_MULT)
            if sigma_pct else None,
            "friction_x100": friction,
            "reward_risk": rr,
            "passes": bool(friction and (x.get("profit_x100") or 0) > 0
                           and (rr or 0) >= 1.0),
            "note": "the 1σ move must pay the round-trip friction and give at "
                    "least 1:1 back-to-risk; max loss is the premium, stated "
                    "on the ticket — nothing here is risk free",
        }
        if not t["edge_check"]["passes"]:
            t["tradable"] = False
            t["reasons"].append(
                f"the 1σ move does not pay for itself: ~${friction}/ct of "
                f"friction against a reward:risk of {rr}"
                if rr is not None else
                f"the 1σ move does not pay for itself: ~${friction}/ct of "
                f"friction against the reward on offer")

    return t


def now_day(t: dict) -> str | None:
    """The ticket's own calendar day, so 'out by' can say so only when it is
    not today."""
    ga = t.get("generated_at") or ""
    return ga[:10] if len(ga) >= 10 else None


def ticket_line(t: dict) -> str:
    """The ticket as three plain-text lines, for Telegram and the console."""
    d, b, x = t.get("direction") or {}, t.get("bid") or {}, t.get("exit") or {}
    side = d.get("side") or "—"
    glyph = {"CALL": "📈", "PUT": "📉"}.get(side, "⏸")
    prob = f"P(up) {d['prob_up']:.2f}" if d.get("prob_up") is not None else "P(up) —"
    head = f"{glyph} {t.get('symbol')} — {side}  ({prob}, {d.get('source') or 'no model'})"

    if b.get("action") == "quote":
        # Explicit `is not None`: a zero must survive, because "the account
        # cannot buy one contract" is worth more than a missing note.
        qty = t.get("qty_affordable")
        if qty is None:
            qty_note = ""
        elif qty <= 0:
            qty_note = " · ⚠️ 0 contracts affordable at this price"
        else:
            qty_note = f" · {qty} contract{'s' if qty != 1 else ''}"
        line2 = (f"   BID  work a limit at ${b['limit_x100']}/ct "
                 f"(mid ${b['mid_x100']}, {b.get('spread_pct')}% spread) · "
                 f"never above ${b['never_above_x100']} · "
                 f"{b.get('expiry')} {b.get('strike')}{side[0]}{qty_note}")
    else:
        line2 = f"   BID  {b['reasons'][0] if b.get('reasons') else 'no quote'}"

    if x.get("action") == "plan":
        if x.get("limit_x100") is not None:
            out_by = x["out_by"]
            if x.get("out_by_date") and x["out_by_date"] != now_day(t):
                out_by += f" {x['out_by_date'][5:]}"
            line3 = (f"   EXIT SELL at ${x['tp_value_x100']}/ct when spot ≥ "
                     f"{x['take_profit']} · CUT at ${x['cut_value_x100']}/ct when "
                     f"spot ≤ {x['cut']} · OUT BY {out_by}")
            acct_note = f" ({t['max_loss_pct_of_account']:.0f}% of account)" \
                        if t.get("max_loss_pct_of_account") is not None else ""
            line4 = (f"        win ${x['profit_x100']} / lose ${x['loss_x100']} "
                     f"→ {x['reward_risk']}:1 · worst case −${x['max_loss_x100']}/ct "
                     f"(the ask + commission)"
                     f"{acct_note} · breakeven {x['breakeven_move']} pts")
        else:
            # points are known, dollars are not — the contract is unpriced
            line3 = (f"   EXIT at {x['take_profit']} · cut {x['cut']} · "
                     f"out by {x['out_by']} (no contract quote, so no dollars)")
            line4 = None
    else:
        line3 = f"   EXIT {x['reasons'][0] if x.get('reasons') else 'no plan'}"
        line4 = None

    out = [head, line2, line3]
    if line4:
        out.append(line4)
    if not t.get("tradable"):
        out.append("   ⚠️  NOT TRADEABLE — " +
                   ("; ".join(t.get("reasons") or ["see above"]))[:180])
    return "\n".join(out)