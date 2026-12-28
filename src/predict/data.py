"""Stage 1: data collection — quotes, volatility proxies, options IV, news RSS."""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import feedparser
import yfinance as yf

from . import config
from .cache import TTLCache, MISSING


def _http_get(url: str, timeout: int = 15) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (predict-tool)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


# ---------------------------------------------------------------- quotes

def fetch_quote(symbol: str) -> dict:
    """Live snapshot for the input symbol via yfinance fast_info + history."""
    t = yf.Ticker(symbol)
    fi = t.fast_info
    out = {
        "symbol": symbol,
        "last_price": _f(fi.last_price),
        "previous_close": _f(fi.previous_close),
        "open": _f(getattr(fi, "open", None)),
        "day_high": _f(fi.day_high),
        "day_low": _f(fi.day_low),
        "year_high": _f(fi.year_high),
        "year_low": _f(fi.year_low),
        "market_state": getattr(fi, "market_state", None),
        "currency": getattr(fi, "currency", None),
    }
    # previous_close is often None on fast_info for indices; pull from history
    if out["previous_close"] is None:
        try:
            h = t.history(period="5d", interval="1d")
            if len(h) >= 2:
                out["previous_close"] = _f(float(h["Close"].iloc[-2]))
        except Exception:
            pass
    # derive 1mo history for trend context + frozen-feed freshness repair
    try:
        h = t.history(period="1mo", interval="1d")
        closes = [round(float(c), 2) for c in h["Close"].tolist()]
        out["recent_closes_1mo"] = closes
        # The DATE of the newest bar, not only its value. An undated close cannot
        # be told from today's: at 09:45 ET on 2026-12-28 the newest bar was
        # 2026-12-24's 743.09, because Yahoo had not published today's yet, and
        # the repair below could not see that it was a prior session. A caller
        # that has to decide whether this price is from today needs the date.
        #
        # The raw stamp, NOT converted to New York: yfinance stamps a daily bar
        # at midnight in the exchange's zone, so .date() is the session date
        # whether that zone is America/New_York or UTC. Converting would move a
        # UTC-midnight stamp back a day and report every bar as a prior session.
        if len(h):
            out["last_bar_date"] = h.index[-1].date().isoformat()
        # Frozen-feed repair: for symbols Yahoo doesn't stream intraday
        # (indices), fast_info.last_price freezes at the PRIOR session's close.
        # When it matches an older daily close while a newer one exists — or is
        # missing entirely — the daily bar is the fresher native print, so use
        # it. For liquid stocks the real-time quote won't equal a past close,
        # so this never fires and fast_info is kept.
        if closes:
            latest = closes[-1]
            if out["last_price"] is None:
                out["last_price"] = latest
                out["price_source"] = "daily"
            elif len(closes) >= 2:
                prev = closes[-2]
                if (abs(out["last_price"] - prev) <= 0.02
                        and abs(latest - prev) > 0.02):
                    out["last_price"] = latest
                    out["price_source"] = "daily"
    except Exception:
        out["recent_closes_1mo"] = []
    return out


def fetch_vol_proxies() -> dict:
    out = {}
    for s in config.VOL_SYMBOLS:
        try:
            fi = yf.Ticker(s).fast_info
            out[s] = _f(fi.last_price)
        except Exception:
            out[s] = None
    return out


def fetch_atm_iv(symbol: str) -> float | None:
    """ATM implied vol (annualized, %) from nearest-expiry options chain. Stocks only."""
    try:
        t = yf.Ticker(symbol)
        exps = t.options
        if not exps:
            return None
        spot = t.fast_info.last_price
        if not spot:
            return None
        chain = t.option_chain(exps[0])
        ivs = []
        for df in (chain.calls, chain.puts):
            if df.empty or "impliedVolatility" not in df:
                continue
            df = df[df["strike"] > 0].copy()
            if df.empty:
                continue
            df["dist"] = (df["strike"] - spot).abs()
            row = df.loc[df["dist"].idxmin()]
            if row["impliedVolatility"] > 0:
                ivs.append(float(row["impliedVolatility"]) * 100)
        return round(sum(ivs) / len(ivs), 2) if ivs else None
    except Exception:
        return None


# ---------------------------------------------------------------- option chain
#
# The trade ticket's "what do I actually bid" step needs REAL bid/ask, not a
# model premium. Yahoo serves index chains (verified live on ^XSP: 39
# expirations, penny-grade strikes near ATM). Two honesty rules govern this
# layer:
#   1. quotes are labelled "chain — verify with broker" everywhere they render:
#      the IV column has been observed disagreeing with VIX proxies, and a
#      holiday-stale print must never masquerade as a live quote;
#   2. a 120s TTL cache keeps the 30-min cadence (and the dashboard polling
#      latest_signals()) from hammering Yahoo — one fetch per window, shared
#      by every consumer.

_CHAIN_TTL_S = 120.0
# symbol -> payload. Bounded: the key arrives as a URL query parameter, so an
# unbounded dict here is a slow leak with a stranger choosing the keys.
_CHAIN_CACHE = TTLCache(lambda: _CHAIN_TTL_S)   # read at call time, not captured

# the strike band is a fraction of spot with a dollar floor, not a flat $3:
# $3 of a 743 index is 0.40%, of a $50 stock it is 6%, of a 6000 index 0.05% —
# three different answers to "what counts as near the money". The floor keeps
# cheap symbols bracketed by at least one strike either side.
_CHAIN_BAND_PCT = 0.004
_CHAIN_BAND_MIN = 3.0


def strike_band_for(spot: float, override: float | None = None) -> float:
    """How far from spot the near-ATM slice reaches, in dollars."""
    if override is not None:
        return float(override)
    return max(_CHAIN_BAND_MIN, round(float(spot) * _CHAIN_BAND_PCT, 2))


def fetch_chain_slice(symbol: str, spot: float | None,
                      strike_band: float | None = None) -> dict | None:
    """Near-ATM slice of the nearest-expiry chain: {strike, call/put bid·ask,
    iv, volume} for strikes within +/- strike_band of spot, plus the expiry.

    strike_band defaults to strike_band_for(spot) — a fraction of spot with a
    dollar floor, so the same call means "near the money" for a $50 stock and
    for a 6000 index.

    Returns None on any failure — the chain is an enhancement to the verdict,
    never a dependency (the model-premium path must survive its absence)."""
    if not spot:
        return None
    band = strike_band_for(spot, strike_band)
    hit = _CHAIN_CACHE.get(symbol)
    if hit is not MISSING:
        # The rows in a cached slice were SELECTED around the spot it was
        # fetched at. Handing that slice to a caller pricing at a price that
        # has since moved outside the band returns rows that do not bracket
        # the price the strike is being chosen for — and the ticket then
        # reports "no quote" for a chain that does exist. Within the band the
        # rows still cover it, so the cache still earns its 120s.
        ref = hit.get("spot_ref")
        if ref is None or abs(float(ref) - float(spot)) <= band:
            return hit
    try:
        t = yf.Ticker(symbol)
        exps = t.options
        if not exps:
            return None
        expiry = exps[0]
        chain = t.option_chain(expiry)
        rows = []
        for side, df in (("call", chain.calls), ("put", chain.puts)):
            if df is None or df.empty or "strike" not in df.columns:
                continue
            for _, r in df.iterrows():
                k = float(r["strike"])
                if abs(k - spot) > band:
                    continue
                rows.append({
                    "strike": k,
                    "side": side,
                    "bid": _f(r.get("bid")),
                    "ask": _f(r.get("ask")),
                    "last": _f(r.get("lastPrice")),
                    "volume": int(r["volume"]) if r.get("volume") == r.get("volume") else None,
                    "iv": (float(r["impliedVolatility"]) * 100
                           if r.get("impliedVolatility") == r.get("impliedVolatility")
                           and r.get("impliedVolatility") else None),
                })
        if not rows:
            return None
        payload = {"symbol": symbol, "expiry": expiry, "spot_ref": round(float(spot), 2),
                   "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "source": "yahoo-chain", "rows": rows}
        _CHAIN_CACHE.set(symbol, payload)
        return payload
    except Exception as e:
        # The chain is an enhancement and must never break an analysis — but a
        # silent None here is indistinguishable from "Yahoo has no chain for
        # this symbol", and it cost an afternoon to find a bug hiding behind
        # exactly this line. The caller still gets None; the log learns why.
        print(f"[chain] {symbol} fetch failed: {type(e).__name__}: {e}", flush=True)
        return None


def chain_row_for(chain: dict | None, strike: float, side: str) -> dict | None:
    """The chain row matching (strike, side) — exact strike, else None."""
    if not chain:
        return None
    for r in chain.get("rows") or []:
        if r.get("side") == side and abs(float(r.get("strike") or 0) - strike) < 0.51:
            return r
    return None


# ---------------------------------------------------------------- news

def news_query(symbol: str) -> str:
    name = config.INDEX_NAMES.get(symbol.upper())
    if name:
        return f'"{name}" when:2d'
    sym = symbol.lstrip("^").upper()
    return f"({sym} OR \"${sym}\") when:2d"


def fetch_news(symbol: str, limit: int = 20) -> list[dict]:
    """Google News RSS for the symbol + a market-wide feed, deduped and sorted by recency."""
    queries = [news_query(symbol)]
    # always add a broad market feed for macro context
    queries.append('"stock market" OR Fed OR inflation when:1d')
    seen, items = set(), []
    for q in queries:
        url = (
            "https://news.google.com/rss/search?q="
            + urllib.parse.quote(q)
            + "&hl=en-US&gl=US&ceid=US:en"
        )
        try:
            feed = feedparser.parse(url)
        except Exception:
            continue
        for e in feed.entries:
            title = (e.get("title") or "").strip()
            if not title or title in seen:
                continue
            seen.add(title)
            published = None
            for attr in ("published_parsed", "updated_parsed"):
                if e.get(attr):
                    published = datetime(*e[attr][:6], tzinfo=timezone.utc)
                    break
            items.append({
                "title": title,
                "source": e.get("source", {}).get("title", ""),
                "published": published.isoformat() if published else None,
            })
    # sort newest first, keep limit
    items.sort(key=lambda x: x["published"] or "", reverse=True)
    return items[:limit]


# Fast, low-latency direct network feeds (faster than Google News aggregation)
FAST_FEEDS = [
    ("CNBC Top News", "https://www.cnbc.com/id/100003114/device/rss/rss.html"),
    ("MarketWatch", "https://feeds.content.dowjones.io/public/rss/mw_topstories"),
    ("Yahoo Finance", "https://finance.yahoo.com/news/rssindex"),
]


def fetch_fast_news(limit_per_feed: int = 10) -> list[dict]:
    """Direct network RSS feeds — lower latency than search-aggregated news."""
    items = []
    for name, url in FAST_FEEDS:
        try:
            feed = feedparser.parse(url)
        except Exception:
            continue
        for e in feed.entries[:limit_per_feed]:
            title = (e.get("title") or "").strip()
            if not title:
                continue
            published = None
            for attr in ("published_parsed", "updated_parsed"):
                if e.get(attr):
                    published = datetime(*e[attr][:6], tzinfo=timezone.utc)
                    break
            items.append({
                "title": title,
                "source": name,
                "published": published.isoformat() if published else None,
            })
    items.sort(key=lambda x: x["published"] or "", reverse=True)
    return items


def news_velocity(items: list[dict], burst_window_min: int = 60,
                  burst_threshold: int = 6) -> dict:
    """Detect headline bursts — a spike in fresh headlines in a short window
    signals an active news event the vol surface may not have priced yet.

    Returns {latest_age_min, count_window, burst, burst_sources, verdict}.
    """
    now = datetime.now(timezone.utc)
    ages = []
    srcs = set()
    for it in items:
        p = it.get("published")
        if not p:
            continue
        try:
            dt = datetime.fromisoformat(p)
        except ValueError:
            continue
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        age = (now - dt).total_seconds() / 60.0
        ages.append(age)
        if age <= burst_window_min and it.get("source"):
            srcs.add(str(it["source"]))
    if not ages:
        return {"latest_age_min": None, "count_window": 0, "burst": False,
                "burst_sources": 0, "burst_window_min": burst_window_min,
                "verdict": "no timestamped headlines"}
    latest = min(ages)
    in_window = sum(1 for a in ages if a <= burst_window_min)
    burst = in_window >= burst_threshold
    # composition matters: a burst of gift-column/Christmas-town headlines is
    # NOT a market event, but the raw count cannot tell — so the verdict states
    # the spread (distinct sources) and leaves classification to the digest,
    # which reads the headlines (news_burst_class on the prediction).
    if burst:
        verdict = (f"BURST: {in_window} headlines in {burst_window_min} min "
                   f"across {len(srcs)} source{'s' if len(srcs) != 1 else ''} — "
                   "check composition: columns/op-eds count toward this trigger")
    elif latest <= 15:
        verdict = f"fresh headline {latest:.0f} min ago; normal flow"
    else:
        verdict = f"quiet tape; latest headline {latest:.0f} min ago"
    return {"latest_age_min": round(latest, 1), "count_window": in_window,
            "burst": burst, "burst_sources": len(srcs),
            "burst_window_min": burst_window_min, "verdict": verdict}


# ---------------------------------------------------------------- orchestration

def collect_all(symbol: str) -> dict:
    """Run all data collection in parallel; degrade gracefully per source."""
    result: dict = {"symbol": symbol, "fetched_at": datetime.now(timezone.utc).isoformat()}
    with ThreadPoolExecutor(max_workers=6) as ex:
        fq = ex.submit(fetch_quote, symbol)
        fv = ex.submit(fetch_vol_proxies)
        fi = ex.submit(fetch_atm_iv, symbol)
        fn = ex.submit(fetch_news, symbol)
        ff = ex.submit(fetch_fast_news)
        result["quote"] = _safe(fq, {"error": "quote fetch failed"})
        result["vol_proxies"] = _safe(fv, {})
        result["atm_iv_pct"] = _safe(fi, None)
        result["news"] = _safe(fn, [])
        # near-ATM real bid/ask slice — the trade ticket's bid step (None-safe:
        # the model-premium path must survive its absence). Spot comes from the
        # daily-bar repair inside fetch_quote, so use the repaired last_price.
        _spot = result["quote"].get("last_price")
        fc = ex.submit(fetch_chain_slice, symbol, _spot)
        fast = _safe(ff, [])
        result["fast_news"] = fast
        # merge: fast feeds first (fresher), then symbol news, dedupe by title
        seen, merged = set(), []
        for it in fast + result["news"]:
            if it["title"] in seen:
                continue
            seen.add(it["title"])
            merged.append(it)
        result["news_merged"] = merged[:25]
        result["chain_slice"] = _safe(fc, None)
        try:
            result["news_velocity"] = news_velocity(merged)
        except Exception as e:
            result["news_velocity"] = {"latest_age_min": None, "count_window": 0,
                                       "burst": False, "burst_sources": 0,
                                       "verdict": f"velocity check failed: {e}"}
    return result


def _safe(fut, default):
    try:
        return fut.result()
    except Exception as e:
        if isinstance(default, dict):
            return {**default, "error": str(e)}
        return default


def _f(x):
    try:
        if x is None:
            return None
        return round(float(x), 2)
    except Exception:
        return None
