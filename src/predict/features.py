"""Stage 2: deterministic feature extraction — vol math, bands, trend flags.

These numbers are computed in Python (not by the LLM) and handed to the model
as ground-truth anchors so the prediction can't hallucinate arithmetic.
"""
from __future__ import annotations

import re
from datetime import datetime, time as dtime, timedelta
from zoneinfo import ZoneInfo

from . import config

ET = ZoneInfo("America/New_York")

# The shortest stretch of session a day-horizon may name and still be a
# forecast. options.py refuses to price a move under min_move_pct = 0.15%, and
# at ~12% annualized vol that 0.15% is about 15 trading minutes: below it the
# expected move is inside the round-trip cost of any contract and inside the
# index's own tick. Round the horizon up to the next session instead of
# publishing a corridor of ±0.0 points.
MIN_TRADEABLE_MINUTES = 15.0

# Below this the record is a slot call, not the day, and telegram prints no DAY
# TICKET under it. Named here so the horizon label can say so out loud rather
# than letting the trader discover it by absence.
DAY_TICKET_MINUTES = 120.0


def is_day_horizon(rec: dict) -> bool:
    """Does this record describe a full session's close, rather than a slot?

    THE ONE TEST, because three callers used to each have their own and they
    had already drifted apart. telegram asked "is the target the bell AND was
    it created today"; the ticket asked "does the label not start with 'in '",
    which is a string the model is free to reword and which no 30-minute record
    clamped to the bell fails; options asked nothing at all and opened paper
    positions off whatever horizon had just been analysed.

    Three conditions, all about the record's own computed horizon rather than
    any label text:
      1. the target is a real closing bell on a trading day
      2. the target time IS that bell — not "close-ish", not "long"
      3. it SPANS the day: at least DAY_TICKET_MINUTES of session ahead. A
         30-minute slot fired at 15:33 is clamped to the same bell, so the
         bell alone is not enough.

    Deliberately NOT asked here: whether the record was created today. An
    evening run aiming at the next session's bell is still a day call for that
    session — `ticket.session_of` decides which day is being traded, and
    telegram adds the created-date test on top for its own "today's ticket"
    purpose. Putting it in here would have made the trading gate reject
    exactly the records it exists to trade.
    """
    hz = rec.get("horizon") or {}
    tgt = hz.get("target_et")
    if not tgt:
        return False
    try:
        t = datetime.fromisoformat(str(tgt))
    except (TypeError, ValueError):
        return False
    if t.tzinfo is None:
        t = t.replace(tzinfo=ET)
    d = t.date()
    if not config.is_trading_day(d):
        return False
    cm = config.session_close_min(d)
    if t.hour * 60 + t.minute != cm:
        return False
    try:
        return float(hz.get("trading_minutes_ahead") or 0) >= DAY_TICKET_MINUTES
    except (TypeError, ValueError):
        return False


def parse_horizon(horizon: str, now_et: datetime | None = None) -> dict:
    """Parse a horizon string into a target datetime (ET) and minutes-of-session math.

    Supported forms:
      "close"            -> today 16:00 ET
      "12:30" / "12:30pm"-> today at that clock time (ET)
      "tomorrow close"   -> next trading day 16:00 ET
      "1d" / "2d" / "1w" / "2w" / "1mo" -> N trading days ahead at 16:00 ET
    Returns dict with: label, target_et (iso), minutes_ahead, trading_days_ahead.
    """
    now_et = now_et or datetime.now(ET)
    h = (horizon or "close").strip().lower()

    target = None
    label = horizon

    # relative minutes/hours ahead, e.g. "30m" / "45min" / "1h"
    m3 = re.match(r"^(\d+)\s*(m|min|mins|h|hr|hour)s?$", h)
    if m3:
        n_mins = int(m3.group(1)) * (60 if m3.group(2)[0] == "h" else 1)
        target, label = _relative_in_session(now_et, n_mins)

    # explicit clock time today, e.g. "12:30" or "12:30pm" or "12:30 ET"
    m = re.match(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)?( et)?$", h)
    if m3:
        pass  # target already set above
    elif m and ("close" not in h) and ("d" not in re.sub(r"[ap]m", "", h)) and ("w" not in h) and ("mo" not in h):
        hour = int(m.group(1))
        minute = int(m.group(2) or 0)
        if m.group(3) == "pm" and hour < 12:
            hour += 12
        if m.group(3) == "am" and hour == 12:
            hour = 0
        if hour > 23 or minute > 59:
            raise ValueError(f"unrecognized horizon format: {horizon!r}")
        target, rolled = _next_session_at(now_et, hour, minute)
        label = f"{hour:02d}:{minute:02d} ET"
        if rolled:
            label += f" (next session {target:%a %m-%d})"

    elif h in ("close", "today", ""):
        # "today's close" has to mean a session that has a tape. Asked on a
        # holiday, or after the bell on a trading day, the naive reading is a
        # target in the past or on a closed day — zero trading minutes ahead,
        # a sigma that rounds to nothing, and a record with no bands.
        cm0 = config.session_close_min(now_et.date())
        target, rolled = _next_session_at(now_et, cm0 // 60, cm0 % 60)
        # the session it landed on may be a HALF day, so re-read the bell there
        cm = config.session_close_min(target.date())
        target = target.replace(hour=cm // 60, minute=cm % 60)
        # A session that is already effectively over is the same problem one
        # step later: "close" asked at 15:59 resolves to 16:00 today, one
        # trading minute ahead, and the sigma it produces rounds to nothing —
        # a ±0.0-pt corridor and a forecast nobody can act on. _next_session_at
        # only rolls when the clock time is unreachable, so roll here too when
        # what is left is shorter than the smallest move worth pricing.
        if _trading_minutes_between(now_et, target) < MIN_TRADEABLE_MINUTES:
            nxt = _add_trading_days(target.replace(
                hour=0, minute=0, second=0, microsecond=0), 1)
            ncm = config.session_close_min(nxt.date())
            target = nxt.replace(hour=ncm // 60, minute=ncm % 60)
            cm, rolled = ncm, True
        label = (f"today's close ({cm // 60:02d}:{cm % 60:02d} ET)" if not rolled
                 else f"{target:%a %m-%d} close ({cm // 60:02d}:{cm % 60:02d} ET)")
        # Say how much session is left. telegram._is_day_horizon withholds the
        # DAY TICKET below 120 trading minutes, so a "close" asked at 12:12 on
        # a half-day was labelled "today's close (13:00 ET)" — the words of the
        # day ticket — and then shipped no ticket at all. The label now carries
        # the thing that decides it, so the trader can see it is a short one.
        left = _trading_minutes_between(now_et, target)
        if left < DAY_TICKET_MINUTES:
            label += f" · {left:.0f} min of session left"

    elif "tomorrow" in h:
        target = _session_close_ahead(now_et, 1)
        label = "tomorrow's close"

    else:
        # Nd / Nw / Nmo
        m2 = re.match(r"^(\d+)\s*(d|w|mo|day|week|month)", h)
        if not m2:
            # An unrecognized string used to fall through to "1 day" here: the
            # n stayed at its default and the unit at "d". A typo in a horizon
            # therefore produced a confident, plausible, completely different
            # prediction instead of an error.
            raise ValueError(f"unrecognized horizon format: {horizon!r}")
        n = int(m2.group(1))
        unit = m2.group(2)
        days = {"d": 1, "day": 1, "w": 5, "week": 5, "mo": 21, "month": 21}[unit] * n
        target = _session_close_ahead(now_et, days)
        label = f"close in {n} {unit}"

    minutes_ahead = max(0.0, (target - now_et).total_seconds() / 60.0)
    # convert wall-clock minutes ahead into trading minutes ahead
    trading_minutes = _trading_minutes_between(now_et, target)
    trading_days = trading_minutes / config.TRADING_MINUTES_PER_DAY

    # U-shaped intraday vol correction (single-session windows only):
    # uniform sqrt(t) scaling calls 11:00 as volatile as 09:30; the ladder
    # used by the session board lives in session.py — one source of truth.
    try:
        from . import session as session_mod
        u_factor = round(session_mod.intraday_factor(now_et, target), 4)
    except Exception:
        u_factor = 1.0

    return {
        "label": label,
        "target_et": target.isoformat(),
        "minutes_ahead": round(minutes_ahead, 1),
        "trading_minutes_ahead": round(trading_minutes, 1),
        "trading_days_ahead": round(trading_days, 3),
        "intraday_factor": u_factor,
    }


def _session_bounds(d) -> tuple[datetime, datetime]:
    """(open, close) as ET datetimes for trading day `d`."""
    o, c = config.MARKET_OPEN_MIN, config.session_close_min(d)
    day = datetime(d.year, d.month, d.day, tzinfo=ET)
    return (day + timedelta(minutes=o), day + timedelta(minutes=c))


def _next_session_at(now_et: datetime, hour: int, minute: int) -> tuple[datetime, bool]:
    """The next occurrence of a CLOCK TIME that falls inside a live session.

    Returns (target, rolled). `rolled` is True when the answer is not today,
    so the label can say so — a trader reading "15:30 ET" on a holiday needs
    to know it means Monday, not that the market is open at 15:30 today.

    A clock time on a day with no tape is not a time. Asked at 12:27 on a
    holiday, "close" used to resolve to 16:00 the same day: zero trading
    minutes ahead, a sigma of nothing, and a record stored with no bands. The
    same hole existed after the bell on an ordinary day, where 16:00 was
    already in the past and was never rolled at all."""
    from datetime import timedelta
    d = now_et.date()
    cand = datetime(d.year, d.month, d.day, hour, minute, tzinfo=ET)
    if not config.is_trading_day(d) or cand <= now_et:
        # walk forward to the next session, keeping the clock time
        d = d + timedelta(days=1)
        while not config.is_trading_day(d):
            d = d + timedelta(days=1)
        cand = datetime(d.year, d.month, d.day, hour, minute, tzinfo=ET)
        return cand, True
    return cand, False


def _next_session_start(now_et: datetime) -> datetime:
    """The opening bell of the next session that actually has a tape.

    A weekday that is not in the calendar is skipped too, so a holiday never
    becomes the anchor for an intraday horizon."""
    d = now_et.date()
    open_t, _ = _session_bounds(d)
    if config.is_trading_day(d) and now_et < open_t:
        return open_t                      # pre-market on a live session day
    d = d + timedelta(days=1)
    while not config.is_trading_day(d):
        d = d + timedelta(days=1)
    return _session_bounds(d)[0]


def _relative_in_session(now_et: datetime, n_mins: int) -> tuple[datetime, str]:
    """Target for "N minutes from now", measured in TRADING minutes.

    Wall-clock arithmetic here produced degenerate horizons. "30m" asked at
    17:00, on a weekend, or on a holiday landed 30 minutes later with ZERO
    trading minutes ahead; the sigma that follows from a zero-length horizon
    rounds to nothing, and the record comes out with no bands at all. Rolling
    the anchor to the next opening bell makes "30m" mean what a trader means
    by it — half an hour into the session that is actually being traded.
    """
    d = now_et.date()
    if not config.is_trading_day(d) or now_et >= _session_bounds(d)[1]:
        base = _next_session_start(now_et)
        target = base + timedelta(minutes=n_mins)
        opened, close_t = _session_bounds(base.date())
        if target > close_t:
            target = close_t
            return (target, f"in {n_mins} min (clamped to the "
                            f"{base:%Y-%m-%d} close)")
        roll = "" if base.date() == d else f" (next session {base:%a %m-%d})"
        return (target, f"in {n_mins} min{roll}")

    open_t, close_t = _session_bounds(d)
    base = max(now_et, open_t)             # before the bell: count from 09:30
    target = base + timedelta(minutes=n_mins)
    if target > close_t:
        return (close_t, f"in {n_mins} min (clamped to the "
                         f"{close_t:%H:%M} close)")
    return (target, f"in {n_mins} min")


def _add_trading_days(dt: datetime, n: int) -> datetime:
    from datetime import timedelta
    added = 0
    while added < n:
        dt = dt + timedelta(days=1)
        if config.is_trading_day(dt.date()):  # skips weekends AND holidays
            added += 1
    return dt


def _session_close_ahead(now_et: datetime, trading_days: int) -> datetime:
    """Close time `trading_days` trading days ahead — half-day aware, so
    'tomorrow close' on Dec 23 means Dec 24 13:00, not 16:00."""
    base = now_et.replace(hour=0, minute=0, second=0, microsecond=0)
    day = _add_trading_days(base, trading_days)
    cm = config.session_close_min(day.date())
    return day.replace(hour=cm // 60, minute=cm % 60, second=0, microsecond=0)


def _trading_minutes_between(start: datetime, end: datetime) -> float:
    """Trading minutes between two ET datetimes (session-aware, monotonic,
    half-day and holiday aware)."""
    if end <= start:
        return 0.0
    from datetime import timedelta
    total = 0.0
    cur = start
    while cur.date() <= end.date():
        if config.is_trading_day(cur.date()):
            cm = config.session_close_min(cur.date())
            open_dt = cur.replace(hour=9, minute=30, second=0, microsecond=0)
            close_dt = cur.replace(hour=cm // 60, minute=cm % 60,
                                   second=0, microsecond=0)
            s = max(cur, open_dt)
            e = min(end, close_dt)
            if e > s:
                total += (e - s).total_seconds() / 60.0
        cur = (cur + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return total


def compute_features(data: dict, horizon: dict) -> dict:
    """Build the deterministic anchor numbers for the LLM briefing."""
    q = data.get("quote", {})
    vp = data.get("vol_proxies", {})
    spot = q.get("last_price")
    prev = q.get("previous_close")

    feats: dict = {"horizon": horizon}
    if spot is None:
        return {"error": "no spot price available", "horizon": horizon}

    # --- volatility source selection ---
    # Prefer symbol-specific ATM IV (single stocks); for indices/ETFs use VIX1D
    # (1-day) or VIX (30-day) as the vol anchor.
    vol_annual = None
    vol_source = None
    is_index = horizon_symbol_is_index(data.get("symbol", ""))
    if not is_index and data.get("atm_iv_pct"):
        vol_annual = data["atm_iv_pct"]
        vol_source = "ATM options IV (nearest expiry)"
    elif vp.get("^VIX1D"):
        vol_annual = vp["^VIX1D"]
        vol_source = "VIX1D (1-day implied)"
    elif vp.get("^VIX"):
        vol_annual = vp["^VIX"]
        vol_source = "VIX (30-day implied)"

    horizon_trading_days = max(horizon["trading_days_ahead"], 1e-6)
    sigma = None
    if vol_annual:
        # scale annualized vol to the horizon: sigma_hor = vol * sqrt(T_years)
        sigma_pct = vol_annual * (horizon_trading_days / config.TRADING_DAYS_PER_YEAR) ** 0.5
        # U-shaped intraday correction: windows concentrated on the open/close
        # edges carry more variance than uniform scaling assumes (and midday
        # windows less). Single-session windows only; factor 1.0 otherwise.
        u_factor = horizon.get("intraday_factor") or 1.0
        sigma_pct *= u_factor
        sigma = round(sigma_pct, 3)

    feats.update({
        "spot": spot,
        "previous_close": prev,
        "day_open": q.get("open"),
        "day_high": q.get("day_high"),
        "day_low": q.get("day_low"),
        "year_high": q.get("year_high"),
        "year_low": q.get("year_low"),
        "change_pct_from_prev_close": round((spot / prev - 1) * 100, 3) if prev else None,
        "vol_annual_pct": round(vol_annual, 2) if vol_annual else None,
        "vol_source": vol_source,
        "horizon_sigma_pct": sigma,
        "intraday_factor": horizon.get("intraday_factor", 1.0),
        "vol_proxies": vp,
        "atm_iv_pct": data.get("atm_iv_pct"),
    })

    # --- statistical bands around spot for the horizon ---
    # eighty_five uses z=1.44 (the true 85% two-sided quantile) — never label
    # a 1σ band as 85%; that under-covers by ~17 points.
    if sigma:
        z85 = 1.44
        lo1 = spot * (1 - sigma / 100)
        hi1 = spot * (1 + sigma / 100)
        lo2 = spot * (1 - 2 * sigma / 100)
        hi2 = spot * (1 + 2 * sigma / 100)
        feats["bands"] = {
            "one_sigma": [round(lo1, 2), round(hi1, 2)],
            "eighty_five": [round(spot * (1 - z85 * sigma / 100), 2),
                            round(spot * (1 + z85 * sigma / 100), 2)],
            "two_sigma": [round(lo2, 2), round(hi2, 2)],
        }

    # --- drift prior: holiday/late-day sessions drift slightly; keep neutral ---
    # (documented assumption; the LLM may override with news-based reasoning)
    feats["position_in_day_range"] = (
        round((spot - q["day_low"]) / (q["day_high"] - q["day_low"]), 2)
        if q.get("day_high") and q.get("day_low") and q["day_high"] > q["day_low"]
        else None
    )

    # --- 1-month trend context ---
    closes = q.get("recent_closes_1mo") or []
    if len(closes) >= 5:
        feats["trend"] = {
            "last": closes[-1],
            "5d_ago": closes[-5],
            "1mo_ago": closes[0],
            "pct_5d": round((closes[-1] / closes[-5] - 1) * 100, 2),
            "pct_1mo": round((closes[-1] / closes[0] - 1) * 100, 2),
        }
    return feats


def horizon_symbol_is_index(symbol: str) -> bool:
    s = symbol.upper()
    return s.startswith("^") or s in config.INDEX_NAMES or s in ("SPX", "SPY", "QQQ", "XSP")
