"""Data-quality layer: detect feed lag, reconcile sources, bridge stale feeds.

Accuracy principle: a prediction anchored on a 15-minute-old price is wrong
before the LLM even sees it. This module detects and repairs input problems
and surfaces what it could not repair as warnings.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from . import config
from .cache import TTLCache, MISSING

import yfinance as yf

ET = ZoneInfo("America/New_York")

# index/ETF -> liquid proxy used to bridge a lagged feed
BRIDGE_MAP = {
    "^XSP": "SPY",
    "^GSPC": "SPY",
    "SPX": "SPY",
    "XSP": "SPY",
    "^DJI": "DIA",
    "^IXIC": "QQQ",
}

MAX_LAG_MIN = 10  # a feed older than this during market hours is "lagging"

# How old the PROXY's last bar may be before a bridged price stops being a
# price. Looser than MAX_LAG_MIN because the bridge is a fallback and a 1-min
# index feed is legitimately sparse — but bounded, because "bridged" is a
# provenance label, not a freshness guarantee, and nothing downstream could
# tell a live bridge from yesterday's.
BRIDGE_MAX_AGE_MIN = 45


def _in_session(when: datetime) -> bool:
    """Is `when` inside a trading session, counted from the open to the post-
    close settle margin? Half days and holidays come from the same calendar
    everything else uses."""
    win = config.session_window_min(when.date())
    if win is None:
        return False
    m = when.hour * 60 + when.minute
    return win[0] <= m <= win[1]

# short-TTL cache: a board refresh asks for the same 1-min feed several times
# (levels, slot moves, feed check, bridge). 15s is far inside any decision
# cadence (board polls 2 min, predictions 30 min) and dedupes the fetches.
_BARS_TTL_S = 15.0
# Bounded and evicting: the symbol is a URL query parameter, so this dict was
# growing without limit on keys a stranger could choose.
_bars_cache = TTLCache(_BARS_TTL_S)


def minute_bars(symbol: str, period: str = "1d", use_cache: bool = True):
    key = (symbol.upper(), period)
    if use_cache:
        hit = _bars_cache.get(key)
        if hit is not MISSING:
            return hit
    h = yf.Ticker(symbol).history(period=period, interval="1m")
    if h.empty:
        h = None
    else:
        h.index = h.index.tz_convert(ET)
    if use_cache:
        _bars_cache.set(key, h)
    return h


def realized_vol_pct(symbol: str, lookback: int = 60) -> tuple[float | None, str | None]:
    """Annualized realized vol (%) from the freshest 1-min tape.

    The symbol's own feed when fresh, else the bridge proxy's: 1-min RETURNS
    are scale-free and XSP~SPY daily-return correlation is ~0.998, so the
    proxy's tape is an honest stand-in for the index's vol. The second return
    says which tape was used — an unlabeled proxy vol is a lie by omission."""
    syms = [(symbol.upper(), None)]
    bridge = BRIDGE_MAP.get(symbol.upper())
    if bridge:
        syms.append((bridge, "via " + bridge))
    from .options import MINUTES_PER_SESSION, SESSIONS_PER_YEAR
    for sym, via in syms:
        try:
            h = minute_bars(sym)
        except Exception:
            continue
        if h is None or len(h) < lookback + 1:
            continue
        lag_min = (datetime.now(ET) - h.index[-1]).total_seconds() / 60.0
        if lag_min > MAX_LAG_MIN:
            continue                      # stale tape: omit, never guess vol
        rets = h["Close"].tail(lookback + 1).pct_change().dropna()
        if len(rets) < 20:
            continue
        vol = float(rets.std()) * (MINUTES_PER_SESSION * SESSIONS_PER_YEAR) ** 0.5 * 100.0
        return round(vol, 2), via
    return None, None


def _daily_basis(symbol: str, bridge: str) -> tuple[float | None, str | None]:
    """Ratio of symbol/bridge daily closes on the most recent day BOTH have a
    bar — the fallback bridge basis when the symbol has no (fresh) 1-min feed.

    Indices like ^XSP aren't streamed intraday by Yahoo: their 1-min feed is
    sparse and freezes at the open while a liquid proxy (SPY) streams live.
    XSP and SPY track the same index (SPX; daily-return correlation ~0.998),
    so the last common daily close ratio is a stable scale factor that maps the
    proxy's live path onto the symbol's own level."""
    try:
        hs = yf.Ticker(symbol).history(period="5d", interval="1d")
        hb = yf.Ticker(bridge).history(period="5d", interval="1d")
        if hs is None or hb is None or hs.empty or hb.empty:
            return None, None
        xmap = {str(d)[:10]: float(c) for d, c in hs["Close"].items()}
        smap = {str(d)[:10]: float(c) for d, c in hb["Close"].items()}
        common = sorted(set(xmap) & set(smap))
        if not common:
            return None, None
        last = common[-1]
        basis = xmap[last] / smap[last]
        if basis <= 0:
            return None, None
        return round(basis, 6), f"daily basis {basis:.5f} @ {last}"
    except Exception:
        return None, None


def _bridge_ratio(symbol: str, bridge: str) -> tuple[float | None, str | None]:
    """Scale factor mapping the proxy's live path onto the symbol's level.

    Prefers the ratio at the last COMMON 1-min bar — two actual contemporaneous
    prints, the most direct measurement — and falls back to the daily-close
    basis when the symbol has no 1-min feed to intersect. One ratio, used by
    both bridged_price (spot) and effective_bars (path), so the board anchor
    and the analysis spot-anchor never disagree about the bridge."""
    hs = minute_bars(symbol)
    hb = minute_bars(bridge)
    if hs is not None and not hs.empty and hb is not None and not hb.empty:
        common = hs.index.intersection(hb.index)
        if not common.empty:
            t = common[-1]
            hb_close = float(hb.Close.loc[t])
            if hb_close:
                ratio = float(hs.Close.loc[t]) / hb_close
                if ratio > 0:
                    return ratio, f"ratio {ratio:.5f} @ {t.strftime('%H:%M')}"
    return _daily_basis(symbol, bridge)


def effective_bars(symbol: str):
    """Freshest 1-min path for a symbol — its own feed when that is at least
    as fresh as its liquid proxy's, otherwise the proxy's live bars rescaled
    onto the symbol's level via the bridge ratio.

    Without this the session board grades realized slot moves against XSP's
    frozen open-time feed. Returns (bars, source_note); bars is None when no
    feed has data. The note carries provenance ('native' or 'bridged:SPY …')."""
    try:
        native = minute_bars(symbol)
    except Exception:
        native = None
    bridge = BRIDGE_MAP.get(symbol.upper())
    proxy = None
    if bridge:
        try:
            proxy = minute_bars(bridge)
        except Exception:
            proxy = None
    native_ok = native is not None and not native.empty
    proxy_ok = proxy is not None and not proxy.empty
    # own feed wins when present and no staler than the proxy's
    if native_ok and (not proxy_ok or native.index[-1] >= proxy.index[-1]):
        return native, "native"
    if proxy_ok:
        ratio, note = _bridge_ratio(symbol, bridge)
        if ratio:
            scaled = proxy.copy()
            for col in ("Open", "High", "Low", "Close"):
                if col in scaled.columns:
                    scaled[col] = scaled[col] * ratio
            scaled.attrs["bars_source"] = f"bridged:{bridge}"
            scaled.attrs["basis"] = ratio
            return scaled, f"bridged:{bridge} ({note})"
    if native_ok:
        return native, "native"
    return None, None


def check_feed(symbol: str) -> dict:
    """Assess freshness of the symbol's 1-min feed. Returns quality report."""
    q = {"symbol": symbol, "lagging": False, "no_intraday": False,
         "lag_min": None, "last_bar": None, "bridge": None, "warnings": []}
    now = datetime.now(ET)
    try:
        h = minute_bars(symbol)
    except Exception as e:
        q["warnings"].append(f"{symbol}: history fetch failed ({e})")
        return q
    if h is None or h.empty:
        # no intraday feed AT ALL (index — Yahoo doesn't stream these): the
        # bridge is the only live source, so flag it explicitly
        q["no_intraday"] = True
        bridge = BRIDGE_MAP.get(symbol.upper())
        if bridge:
            q["bridge"] = bridge
            q["warnings"].append(
                f"{symbol}: no intraday bars (index not streamed live); "
                f"using {bridge} bridge for price + slot grading")
        else:
            q["warnings"].append(f"{symbol}: no intraday bars returned")
        return q
    last_bar = h.index[-1]
    q["last_bar"] = last_bar.strftime("%H:%M")
    # weekday session check: only flag lag while market should be open
    cm = config.session_close_min(now.date())
    market_open = now.replace(hour=9, minute=30, second=0, microsecond=0)
    market_close = now.replace(hour=cm // 60, minute=cm % 60,
                               second=0, microsecond=0)
    in_session = config.is_trading_day(now.date()) and market_open <= now <= market_close
    lag = (now - last_bar).total_seconds() / 60.0
    q["lag_min"] = round(lag, 1)
    if in_session and lag > MAX_LAG_MIN:
        q["lagging"] = True
        bridge = BRIDGE_MAP.get(symbol.upper())
        if bridge:
            q["bridge"] = bridge
            q["warnings"].append(
                f"{symbol} feed lagging ~{lag:.0f} min (last bar {q['last_bar']}); "
                f"bridge via {bridge} available"
            )
        else:
            q["warnings"].append(f"{symbol} feed lagging ~{lag:.0f} min; no bridge configured")
    return q


def bridged_price(symbol: str, target: datetime | None = None) -> tuple[float | None, str | None]:
    """Estimate symbol price at `target` (default now) via its liquid proxy.

    Prefers the ratio at the last common 1-min bar (most precise); when the
    symbol has no 1-min feed at all — an index Yahoo doesn't stream intraday —
    falls back to the daily-close basis, so the bridge still repairs the price
    from the proxy's live path. Returns (price, method-note).

    The bridge is only as live as the proxy it rides on, and this had no guard
    for that while realized_vol_pct() two functions up refuses a tape older
    than MAX_LAG_MIN. A dead proxy feed meant cand.Close.iloc[-1] was an older
    print, returned as "the live bridged price", shown in the topbar at 34px
    with no marker, and used to anchor the analysis. Returning None is the
    honest answer: the caller falls back to the native feed and says it is
    lagging, which is a thing the UI knows how to show.

    The guard applies only DURING a session. Overnight, on a weekend or on a
    holiday the last bar of the previous session IS the right answer, and an
    unconditional age check would have switched bridging off for every hour the
    market is shut — which is most of the time this tool runs."""
    target = target or datetime.now(ET)
    bridge = BRIDGE_MAP.get(symbol.upper())
    if not bridge:
        return None, None
    try:
        hb = minute_bars(bridge)
        if hb is None or hb.empty:
            return None, None
        cand = hb[hb.index <= target + timedelta(minutes=1)]
        if cand.empty:
            return None, None
        if _in_session(target):
            age_min = (target - cand.index[-1]).total_seconds() / 60.0
            if age_min > BRIDGE_MAX_AGE_MIN:
                return None, None
        proxy_price = float(cand.Close.iloc[-1])
        ratio, note = _bridge_ratio(symbol, bridge)
        if ratio is None:
            return None, None
        return round(proxy_price * ratio, 2), f"bridged via {bridge} ({note})"
    except Exception:
        return None, None


def reconcile_prev_close(symbol: str, fast_info_close, history_closes: list[float]) -> tuple[float | None, list[str]]:
    """Cross-check previous close across sources.

    Preference order when they disagree: fast_info (the quote API's official
    prior-close field) over history[-2], because daily history can silently
    omit a session (observed: missing Dec 22 bar made history[-2] two days old).
    """
    warnings = []
    candidates = []
    if fast_info_close:
        candidates.append(("fast_info", float(fast_info_close)))
    if len(history_closes) >= 2:
        candidates.append(("history", float(history_closes[-2])))
    if not candidates:
        return None, ["previous_close unavailable from all sources"]
    if len(candidates) == 1:
        return candidates[0][1], warnings
    vals = [v for _, v in candidates]
    spread = max(vals) - min(vals)
    if spread / max(vals) > 0.0005:  # >0.05% disagreement
        names = " vs ".join(f"{n}={v:.2f}" for n, v in candidates)
        warnings.append(f"previous_close disagreement ({names}); using fast_info (official quote field)")
        return dict(candidates).get("fast_info", vals[0]), warnings
    return vals[0], warnings


def full_quality_report(symbol: str) -> dict:
    report = {"feed": check_feed(symbol), "checked_at": datetime.now(ET).isoformat(timespec="seconds")}
    feed = report["feed"]
    # bridge whenever the native feed can't be trusted for a live price:
    # lagging bars OR no intraday feed at all (index)
    if feed.get("lagging") or feed.get("no_intraday"):
        price, method = bridged_price(symbol)
        report["bridged_now_price"] = price
        report["bridge_method"] = method
    return report


def price_age_sec(symbol: str, now: datetime | None = None) -> float | None:
    """Age of the freshest price in use, native or bridged.

    A 1-minute bar is stamped with its START, and its close is up to a minute
    newer, so the age counts from the bar's end."""
    now = now or datetime.now(ET)
    try:
        h, _src = effective_bars(symbol)
        if h is None or h.empty:
            return None
        return round(max((now - h.index[-1]).total_seconds() - 60.0, 0.0), 1)
    except Exception:
        return None
