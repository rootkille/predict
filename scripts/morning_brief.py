"""Pre-market morning brief — pushed to Telegram before the open.

Deterministic context first (prev close, overnight futures, VIX, realized
vol, top headlines), then a short LLM recommendation (direction, confidence,
thesis, catalysts, close-range estimate) grounded in that context.

Scheduled via automation (weekdays ~09:05 ET). Never raises.
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

sys.path.insert(0, "src")
from predict import config, data as data_mod, llm, signals, telegram  # noqa: E402

ET = ZoneInfo("America/New_York")
SYMBOL = "^XSP"


def _extract_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        j = json.loads(m.group(0))
        return j if isinstance(j, dict) else None
    except Exception:
        return None


def main() -> int:
    now = datetime.now(ET)
    # calendar honesty: the Mon-Fri cron cannot know holidays — a brief for
    # a closed market would narrate stale data as if it were live
    if not config.is_trading_day(now.date()):
        print(f"[{now:%H:%M:%S} ET] {now.date()} is not a trading day — no brief")
        return 0
    # one brief per day: the container scheduler may re-spawn this after a
    # restart later the same morning — the marker makes the re-run a no-op
    marker = config.DATA_DIR / f".brief_sent_{now.date().isoformat()}"
    if marker.exists():
        print(f"[{now:%H:%M:%S} ET] morning brief already sent today — skipping")
        return 0
    try:
        q = data_mod.fetch_quote(SYMBOL)
        prev_close = q.get("previous_close")

        # overnight futures read: ES move since yesterday's settle
        es_note, es_pct = None, None
        try:
            hf = signals._bars("ES=F", period="2d", interval="5m")
            if hf is not None and not hf.empty:
                days = sorted(set(hf.index.date))
                if len(days) >= 2:
                    prev_session = hf[hf.index.date == days[-2]]
                    today = hf[hf.index.date == days[-1]]
                    if not prev_session.empty and not today.empty:
                        settle = float(prev_session.Close.iloc[-1])
                        if settle > 0:
                            es_pct = round((float(today.Close.iloc[-1]) / settle - 1) * 100, 3)
                adj, es_note = signals.futures_adjusted_spot(SYMBOL, prev_close)
        except Exception:
            pass

        vix = None
        try:
            vq = data_mod.fetch_quote("^VIX")
            vix = vq.get("last_price")
        except Exception:
            pass

        rv = None
        try:
            rv = signals.realized_vol_pct(SYMBOL)
        except Exception:
            pass

        # headlines: fetched for LLM context only, never displayed (user preference)
        news_for_llm = []
        try:
            items = data_mod.fetch_fast_news(limit_per_feed=8)
            seen = set()
            for it in items:
                t = it["title"]
                if t not in seen:
                    seen.add(t)
                    news_for_llm.append(t)
                if len(news_for_llm) >= 4:
                    break
        except Exception:
            pass

        context_line = (f"{SYMBOL} prev close {prev_close}"
                        + (f" · ES {es_pct:+.2f}% overnight" if es_pct is not None else "")
                        + (f" · VIX {vix:.1f}" if vix else ""))

        # ---- LLM recommendation grounded in the deterministic context ----
        rec = None
        try:
            system = ("You are a precise market strategist. Reply with ONLY a JSON object, "
                      "no prose. Keys: direction ('up'|'down'|'flat'), confidence_pct (integer "
                      "50-80), thesis (<=14 words), catalysts (array of <=3 short strings), "
                      "close_range ([low, high] numbers). Be honest: if evidence is mixed, "
                      "say flat with low confidence.")
            user = (f"Pre-market brief for {SYMBOL} (S&P 500 mini) at {now:%H:%M} ET.\n"
                    f"Previous close: {prev_close}\n"
                    f"ES futures overnight move: {es_pct if es_pct is not None else 'n/a'}%\n"
                    f"VIX: {vix}\n5-day realized vol: {rv}%\n"
                    f"Latest headlines (for context only):\n" + "\n".join(f"- {h}" for h in news_for_llm) + "\n"
                    "Give today's directional call and close-range estimate.")
            resp = llm.chat(system, user, temperature=0.2, max_tokens=400)
            rec = _extract_json(resp or "")
            if rec and rec.get("direction") not in ("up", "down", "flat"):
                rec = None
        except Exception:
            pass

        # deterministic fallback direction if the LLM is unreachable
        if rec is None and es_pct is not None:
            d = "up" if es_pct > 0.15 else "down" if es_pct < -0.15 else "flat"
            rec = {"direction": d, "confidence_pct": 55,
                   "thesis": f"overnight ES {es_pct:+.2f}%, no stronger signal"}

        stats = {}
        try:
            from predict import scoring
            stats = scoring.calibration_stats()
        except Exception:
            pass

        msg = telegram.fmt_morning_brief(
            q={"date": now.strftime("%a %b %d"), "symbol": SYMBOL, "context_line": context_line},
            sig_bits=[],
            rec_json=rec,
            headlines=[],
            stats=stats,
        )
        ok = telegram.send(msg)
        if ok:
            # marker only on success — a failed send leaves the day open for
            # the next scheduled run to retry
            try:
                marker.write_text(now.isoformat())
            except Exception:
                pass
        print(f"[{now:%H:%M:%S} ET] morning brief sent: {ok} | direction: {(rec or {}).get('direction')}")
    except Exception as e:
        print(f"[{now:%H:%M:%S} ET] morning brief FAILED: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())