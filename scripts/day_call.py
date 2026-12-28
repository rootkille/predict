"""Daily direction call — one per session, and the only prediction that trades.

Delegates to predict.autorefresh.run_day_call(), which:
  * fires once per trading day from autorefresh.DEFAULT_DAY_CALL_ET onward
    (the claim lock makes it once-a-day, the window only makes it not-early;
    a server down at 09:45 still gets its call later in the session)
  * stays inside the session — half-day-aware close, MARKET_HOLIDAYS respected
  * runs the 'close' horizon: "where does this session end", which is the
    question the trader's pattern starts with (direction for the day → what to
    bid → when to sell)
  * stores the record and pushes it to Telegram like any other analysis

The 30-minute tape keeps running separately (scripts/intraday_predict.py). It
feeds the session board and the exit evidence; its verdicts are informational,
because options.maybe_open only opens a position on a record that
features.is_day_horizon accepts.

Never raises: a failed call is logged and exits 0 so the scheduler isn't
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
        lines = autorefresh.run_day_call(now, source="cron")
    except Exception as e:
        print(f"[{now:%H:%M:%S} ET] day call FAILED: {e}", flush=True)
        return 0  # don't disturb the scheduler
    if lines:
        for ln in lines:
            print(ln, flush=True)
    else:
        print(f"[{now:%H:%M:%S} ET] no day call due — outside session, before "
              f"{autorefresh.DEFAULT_DAY_CALL_ET}, or already made today",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())