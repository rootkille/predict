"""Advanced signal layer — the deterministic accuracy stack.

Four corrections applied on top of raw quotes, each attacking a specific
error source observed in grading:

1. FUTURES LEAD-LAG ANCHOR: the cash index feed lags; ES futures lead it.
   We adjust the stale cash price by the futures' move since the last common
   bar. (Attacks: 15-min stale-spot errors.)
2. REALIZED VOL BLEND: EWMA realized vol (2-session half-life) from 1-min
   returns, blended 60/40 with the VIX anchor. The half-life matters: a flat
   5-day window kept XSP bands ~35% too wide for days after the Dec-17 spike
   (23.8% RV day still fully weighted), while VIX1D and the last sessions
   both said ~10. Exponential decay makes the estimator react within a day.
   (Attacks: wrong sigma in changing regimes.)
3. INTRADAY SEASONALITY: markets have measurable time-of-day drift (lunch
   fade, MOC flow). A 1-year hourly profile gives an expected drift term
   from now to the horizon target. (Attacks: under-called lunch drift.)
4. The scoring module adds residual bias correction + naive-benchmark skill
   (see scoring.py).
"""
from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import yfinance as yf

from . import quality
from .cache import TTLCache, MISSING

ET = ZoneInfo("America/New_York")

# cash symbol -> liquid futures that lead it
FUTURES_MAP = {
    "^XSP": "ES=F", "^GSPC": "ES=F", "SPX": "ES=F", "XSP": "ES=F",
    "^DJI": "YM=F", "DJX": "YM=F",
    "^IXIC": "NQ=F", "^NDX": "NQ=F", "XND": "NQ=F",
    "^RUT": "RTY=F",
}

DRIFT_CAP_PCT = 0.6  # never trust seasonality beyond +/-0.6% over a horizon
# Lead-lag cap. The futures anchor exists to correct a STALE cash print by a
# few basis points; it is not a second price feed. Uncapped, one bad or badly
# timestamped futures bar re-prices spot by whatever that bar says — and every
# downstream number (sigma, strike choice, the cost gate, the ticket's bid) is
# computed from it. A cap turns a corrupt input into a slightly-wrong input.
FUTURES_ADJ_MAX_PCT = 1.0
RV_WEIGHT = 0.6      # blend weight on realized vol vs the VIX/IV anchor
RV_HALFLIFE_DAYS = 2.0  # EWMA decay: a vol spike fades instead of poisoning
                        # the whole 5-day window (RiskMetrics-style, faster)

# Bounded and evicting, for the reason cache.py states: the key arrives from a
# symbol that can arrive off the wire.
_BARS_TTL_S = 300.0
_bars_cache = TTLCache(_BARS_TTL_S)


def _bars(symbol: str, period: str = "1d", interval: str = "1m"):
    """Historical bars, cached when they are history and not when they are a
    price.

    enrich() pulls three frames per analysis: a YEAR of 1h bars for the
    seasonal drift table, seven days of 1-min bars for realized vol, and
    ES=F's day for the lead-lag anchor. session.board() re-pulls the 7-day
    frame every couple of minutes. None of the first two changes on a minutes
    scale — the drift table is a yearly mean and the RV window is seven days —
    so five minutes off the newest bar is noise inside the estimate.

    The 1-day 1-min frame is different: it is the anchor's entire input, and
    the anchor exists to correct a stale cash print by a few basis points.
    Caching it would make the correction stale by the same amount as the price
    it is correcting, so period="1d" is deliberately left uncached."""
    cacheable = period != "1d"
    key = (symbol.upper(), period, interval)
    if cacheable:
        hit = _bars_cache.get(key)
        if hit is not MISSING:
            return hit
    h = yf.Ticker(symbol).history(period=period, interval=interval)
    if h is None or h.empty:
        h = None
    # a miss is cached too, for the reason cache.py gives: a feed that came
    # back empty is a fact worth remembering for five minutes, and re-fetching
    # a year of hourly bars on every board poll is the hammering this stops
    if cacheable:
        _bars_cache.set(key, h)
    return h


# ---------------------------------------------------------------- 1. futures anchor

def futures_adjusted_spot(symbol: str, stale_price: float | None) -> tuple[float | None, str | None]:
    """Adjust a (possibly stale) cash price by the futures move since the last
    common 1-min bar between the two feeds."""
    fut = FUTURES_MAP.get(symbol.upper())
    if not fut or stale_price is None:
        return stale_price, None
    try:
        hs = quality.minute_bars(symbol)
        hf = _bars(fut)
        if hs is None or hf is None:
            return stale_price, None
        common = hs.index.intersection(hf.index)
        if common.empty:
            return stale_price, None
        t = common[-1]
        base = float(hf.Close.loc[t])
        nowp = float(hf.Close.iloc[-1])
        if base <= 0:
            return stale_price, None
        raw = nowp / base - 1.0
        capped = max(-FUTURES_ADJ_MAX_PCT / 100.0,
                     min(FUTURES_ADJ_MAX_PCT / 100.0, raw))
        if abs(capped - raw) > 1e-12:
            # say so rather than silently reporting a truncated adjustment
            return stale_price, (f"{fut} {raw*100:+.2f}% since "
                                 f"{t.strftime('%H:%M')} ET — beyond the "
                                 f"+/-{FUTURES_ADJ_MAX_PCT}% lead-lag cap, "
                                 f"anchor refused")
        move = capped
        if move == 0.0:
            # the feeds agree: there is no staleness to correct, and a note
            # claiming "spot adjusted 742.30 -> 742.30" is noise in the report
            return stale_price, None
        implied = stale_price * (1.0 + move)
        note = (f"{fut} {move*100:+.3f}% since {t.strftime('%H:%M')} ET "
                f"-> spot adjusted {stale_price:.2f} -> {implied:.2f}")
        return round(implied, 2), note
    except Exception:
        return stale_price, None


# ---------------------------------------------------------------- 2. realized vol

def realized_vol_pct(symbol: str) -> float | None:
    """EWMA realized vol (annualized %) from 1-min returns during regular hours.

    Exponentially weighted by bar age (half-life = RV_HALFLIFE_DAYS sessions)
    so an old vol spike decays instead of dominating the estimate for five
    straight days. For indices, uses the liquid proxy (SPY/QQQ...) since %
    returns are ~identical."""
    src = quality.BRIDGE_MAP.get(symbol.upper(), symbol)
    try:
        h = _bars(src, period="7d")
        if h is None:
            return None
        h = h[h.index.weekday < 5]
        # regular hours only: 09:30–15:59 (hour>=9 would include thin 9:00-9:29
        # pre-market bars and inflate realized vol)
        in_session = (((h.index.hour == 9) & (h.index.minute >= 30))
                      | ((h.index.hour > 9) & (h.index.hour < 16)))
        h = h[in_session]
        rets = (h.Close.pct_change().dropna() * 100)
        if len(rets) < 200:
            return None
        vals = rets.tolist()
        n = len(vals)
        hl_bars = RV_HALFLIFE_DAYS * 390
        num = den = 0.0
        for i, r in enumerate(vals):
            w = 0.5 ** ((n - 1 - i) / hl_bars)  # age in bars from the newest
            num += w * r * r
            den += w
        rv_per_min = (num / den) ** 0.5
        return round(rv_per_min * (390 * 252) ** 0.5, 2)
    except Exception:
        return None


# ---------------------------------------------------------------- 3. seasonality

def hourly_drift_table(symbol: str):
    """Mean % return per hour-of-session from ~1 year of 1h bars.

    Returns are computed WITHIN each session. The obvious version — filter to
    session hours, then pct_change the whole frame — measures the first bar of
    every day against the LAST bar of the previous day, so the overnight gap
    lands in the 09:00 bucket. Overnight gaps are a different phenomenon
    (bigger, and driven by news rather than by time of day), and counting them
    in the 09:00 mean both inflates that hour and double-counts the day's
    return. Dropping each day's first bar costs one bar in ~250 and makes the
    table mean what its name says."""
    try:
        h = _bars(symbol, period="1y", interval="1h")
        if h is None or len(h) < 100:
            return None
        h = h[h.index.weekday < 5]
        h = h[(h.index.hour >= 9) & (h.index.hour <= 15)]
        if h.empty:
            return None
        # first bar of each calendar day -> no within-session predecessor
        first_of_day = h.index.normalize() != h.index.normalize().shift(1)
        h = h[~first_of_day]
        rets = h.Close.pct_change().dropna() * 100
        table = rets.groupby(rets.index.hour).mean()
        return table if len(table) >= 4 else None
    except Exception:
        return None


def expected_drift(symbol: str, now: datetime, target: datetime, table=None) -> tuple[float | None, str | None]:
    """Expected seasonal drift (%) from now to target, summing hourly-profile
    means over the hours actually held. Capped at +/-DRIFT_CAP_PCT.

    Each hour is weighted by the FRACTION of it inside [now, target], clamped
    to the session. Summing whole hourly means over every hour the cursor
    passes overcharged both ends: a trade taken at 10:20 paid for 10:00–10:20
    it would never hold, and a horizon ending 11:10 paid for 11:10–12:00. The
    09:00 bucket is also halved — the session opens at 09:30, so that profile
    entry describes at most half an hour of tradable time."""
    if table is None:
        table = hourly_drift_table(symbol)
    if table is None or target <= now:
        return None, None
    total = 0.0
    cur = now.replace(minute=0, second=0, microsecond=0)
    guard = 0
    while cur < target and guard < 500:
        if cur.weekday() < 5 and 9 <= cur.hour <= 15:
            h0 = cur
            h1 = cur + timedelta(hours=1)
            # the session opens at 09:30, so the 09:00 profile bucket spans at
            # most half an hour of tradable time even on a full-day horizon
            lo = max(h0, now, h0.replace(hour=9, minute=30) if cur.hour == 9 else h0)
            hi = min(h1, target)
            frac = max((hi - lo).total_seconds(), 0.0) / 3600.0
            total += float(table.get(cur.hour, 0.0)) * frac
        cur += timedelta(hours=1)
        guard += 1
    total = max(-DRIFT_CAP_PCT, min(DRIFT_CAP_PCT, total))
    return round(total, 3), f"seasonal drift {total:+.3f}% over horizon (1y hourly profile)"


# ---------------------------------------------------------------- orchestration

def enrich(symbol: str, feats: dict, hz: dict) -> dict:
    """Apply all corrections to a features dict in place. Returns notes."""
    notes: dict = {}
    spot = feats.get("spot")
    if spot is None:
        return notes
    tdays = max(hz.get("trading_days_ahead") or 0, 1e-6)

    # 1) futures lead-lag anchor
    adj, note = futures_adjusted_spot(symbol, spot)
    if adj is not None and note:
        feats["spot_raw"] = spot
        feats["spot"] = adj
        notes["futures_anchor"] = note

    # 2) realized-vol blend
    rv = realized_vol_pct(symbol)
    anchor = feats.get("vol_annual_pct")
    if rv is not None and anchor is not None:
        blended = round(RV_WEIGHT * rv + (1 - RV_WEIGHT) * anchor, 2)
        notes["vol_blend"] = f"RV-EWMA({RV_HALFLIFE_DAYS:g}d)={rv}% blended {int(RV_WEIGHT*100)}/{int((1-RV_WEIGHT)*100)} with {feats.get('vol_source')}={anchor}%"
    elif rv is not None:
        blended = rv
        notes["vol_blend"] = f"RV-EWMA({RV_HALFLIFE_DAYS:g}d)={rv}% (no VIX/IV anchor available)"
    else:
        blended = anchor
    if blended:
        feats["vol_annual_pct"] = blended
        feats["vol_source"] = (feats.get("vol_source") or "") + " [RV-blended]"
        sigma = blended * (tdays / 252) ** 0.5
        feats["horizon_sigma_pct"] = round(sigma, 3)

    # 3) seasonal drift -> adjusted center
    target = datetime.fromisoformat(hz["target_et"])
    drift, dnote = expected_drift(symbol, datetime.now(ET), target)
    if drift is not None:
        feats["seasonal_drift_pct"] = drift
        notes["seasonality"] = dnote

    center = feats["spot"] * (1.0 + (feats.get("seasonal_drift_pct") or 0.0) / 100.0)
    feats["center"] = round(center, 2)

    # rebuild bands around the adjusted center with the blended sigma
    sigma = feats.get("horizon_sigma_pct")
    if sigma:
        s = sigma / 100.0
        feats["bands"] = {
            "one_sigma": [round(center * (1 - s), 2), round(center * (1 + s), 2)],
            "eighty_five": [round(center * (1 - 1.44 * s), 2), round(center * (1 + 1.44 * s), 2)],
            "two_sigma": [round(center * (1 - 2 * s), 2), round(center * (1 + 2 * s), 2)],
        }
    feats["signals"] = notes
    return notes
