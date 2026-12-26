"""Scheduled mirror of the paper ledger onto the Alpaca PAPER account.

Safe to run on a schedule (every 30 min, after the scoring pass). Mirrors
whatever the simulation has decided — it never decides anything itself: an open
position with no broker order yet gets one worked, a closed position whose
order is still open gets flattened. Idempotent, so a double-spawn or a
restart mid-slot is a no-op rather than a duplicate order.

Refuses, loudly, unless broker.place_orders is on. That is the only gate, and
it is off by default: until the trader arms it this script prints one line and
does nothing. Runs in-process (no HTTP server needed) and never raises — a
failed sync is logged and exits 0 so the scheduler isn't disturbed.
"""
from __future__ import annotations

import sys
import traceback
from datetime import datetime
from zoneinfo import ZoneInfo

from predict import options

ET = ZoneInfo("America/New_York")


def main() -> int:
    now = datetime.now(ET)
    try:
        out = options.broker_sync(qty=1)
    except Exception:
        # Never let a broker failure take the scheduler down. The refusal path
        # inside broker_sync already covers the ordinary "not armed" case; this
        # is for an unexpected crash, which must still be visible.
        print(f"[{now:%H:%M:%S}] broker sync FAILED:\n{traceback.format_exc()}")
        return 0

    if not out.get("ran"):
        # Off-switch is the normal state, not an error: say so once, quietly.
        print(f"[{now:%H:%M:%S}] broker sync skipped — {out.get('reason')}")
        return 0

    opened, closed, errors = (out.get("opened") or [], out.get("closed") or [],
                              out.get("errors") or [])
    if not (opened or closed or errors):
        # Ran, found nothing to mirror. broker_sync explains why, which is more
        # use in a log than a generic "nothing to do".
        print(f"[{now:%H:%M:%S}] broker sync — {out.get('reason') or 'nothing to do'}")
        return 0

    bits = []
    if opened:
        bits.append(f"worked {len(opened)}")
    if closed:
        bits.append(f"flattened {len(closed)}")
    line = f"[{now:%H:%M:%S}] broker sync — {' · '.join(bits)}"
    if errors:
        line += f" — {len(errors)} error(s): " + "; ".join(str(e) for e in errors[:3])
    print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())