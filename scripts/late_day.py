"""The paper-only 3:30 PM signal: record it inside its window, settle it later.

The app runs this at 15:31 and 16:20 ET. Running it at any other time is safe:
it records nothing and settles only what is due.
"""
from __future__ import annotations

from datetime import datetime

from predict import lateday


def main() -> None:
    now = datetime.now(lateday.ET)
    row = lateday.record(now)
    print(f"[{now:%Y-%m-%d %H:%M:%S}] recorded {row}" if row
          else f"[{now:%Y-%m-%d %H:%M:%S}] nothing to record; settled {lateday.grade(now)} day(s)")


if __name__ == "__main__":
    main()
