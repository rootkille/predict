"""Close-of-day summary — pushed to Telegram after the closing bell.

Grades anything due first, then posts: day's price action, every call
graded today with its verdict, the rolling calibration record, and the
self-healing controller state.

Scheduled via automation (weekdays 16:15 ET). Never raises.
"""
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

sys.path.insert(0, "src")
from predict import adaptive, config, data as data_mod, scoring, telegram  # noqa: E402

ET = ZoneInfo("America/New_York")
SYMBOL = "^XSP"


def main() -> int:
    now = datetime.now(ET)
    # calendar honesty: no summary for a closed market (the cron is Mon-Fri
    # and cannot know holidays), and one summary per day — a half-day can be
    # summarized early via a one-off run and the 16:15 cron must not re-post
    if not config.is_trading_day(now.date()):
        print(f"[{now:%H:%M:%S} ET] {now.date()} is not a trading day — no close summary")
        return 0
    marker = config.DATA_DIR / f".digest_sent_{now.date().isoformat()}"
    if marker.exists():
        print(f"[{now:%H:%M:%S} ET] close summary already sent today — skipping")
        return 0
    try:
        # make sure everything due is graded before summarizing
        try:
            scoring.score_all()
        except Exception:
            pass

        quote_bits = []
        try:
            q = data_mod.fetch_quote(SYMBOL)
            last, pc = q.get("last_price"), q.get("previous_close")
            if last and pc:
                chg = (last / pc - 1) * 100
                quote_bits.append(
                    f"{SYMBOL} {last} ({chg:+.2f}%) · range {q.get('day_low')}–{q.get('day_high')}")
        except Exception:
            pass

        today = now.date().isoformat()
        card = scoring.load_scorecard()
        today_scored = [e for e in card if (e.get("scored_at") or "").startswith(today)]
        stats = scoring.calibration_stats()
        # paper-loop scoreboard rides along: the only numbers that matter
        # before real money (None-safe — a broken paper log never blocks the
        # digest)
        try:
            from predict import options as options_mod
            paper = options_mod.stats()
        except Exception:
            paper = None
        # drift is per-symbol now — the summary flags it if ANY symbol drifted
        all_ad = adaptive.all_summaries()
        heal = {"drift_active": any(a.get("drift_active") for a in all_ad.values()),
                "drift_symbols": [s for s, a in all_ad.items() if a.get("drift_active")]}

        msg = telegram.fmt_close_summary(quote_bits, today_scored, stats, heal,
                                         paper=paper)
        # the traders' ledger rides the digest: everything filled today,
        # realized / reference / still open (None-safe — a broken fill store
        # never blocks the close summary; an empty ledger adds no line)
        try:
            from predict import fills as fills_mod
            ledger = telegram.fmt_user_ledger(fills_mod.ledger_today(today))
            if ledger:
                msg += "\n" + ledger
        except Exception:
            pass
        ok = telegram.send(msg)
        if ok:
            # marker written only on success: a failed send leaves the day
            # open for the next scheduled run to retry
            try:
                marker.write_text(now.isoformat())
            except Exception:
                pass
        print(f"[{now:%H:%M:%S} ET] close summary sent: {ok} | graded today: {len(today_scored)}")
    except Exception as e:
        print(f"[{now:%H:%M:%S} ET] close summary FAILED: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())