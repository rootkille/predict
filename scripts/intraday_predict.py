"""Intraday predictor — runs on a schedule during the session (launchd).

Delegates to predict.autorefresh.run_due(), which:
  * only fires on trading days inside the session (half-day-aware close,
    MARKET_HOLIDAYS respected — the old weekday-only guard missed closures)
  * runs each enabled watchlist symbol's prediction for the current 30-min
    slot, unless that slot is already covered — by the in-app auto-refresh
    thread or an earlier fire (atomic slot lock: no double predictions,
    no double Telegram pushes)
  * stores the record, pushes the 🎯 Telegram message, and lets the scoring
    pass grade it later

Never raises: a failed pass is logged and exits 0 so the scheduler isn't
disturbed.
"""
from __future__ import annotations

import pathlib
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

ET = ZoneInfo("America/New_York")


def main() -> int:
    now = datetime.now(ET)
    from predict import autorefresh
    try:
        lines = autorefresh.run_due(now, source="cron")
    except Exception as e:
        print(f"[{now:%H:%M:%S} ET] pass FAILED: {e}", flush=True)
        return 0  # don't disturb the scheduler
    if lines:
        for ln in lines:
            print(ln, flush=True)
    else:
        print(f"[{now:%H:%M:%S} ET] nothing due — outside session, slot "
              f"already covered, or claimed by the other scheduler",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
