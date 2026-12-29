"""Scheduled macro-event calendar — the events the market prices IN ADVANCE.

The news-burst gate catches UNEXPECTED headlines. Scheduled releases
(CPI, NFP, FOMC statements) are known weeks ahead and the options market
prices them: IV inflates into the release and crushes after it. Entering a
long-option position inside that window means paying inflated premium
seconds before a crush — direction can be right and the trade still lose.

Sources (verified 2026-12):
  * FOMC calendar — federalreserve.gov: statement 14:00 ET on day 2 of the
    two-day meeting, presser 14:30 (2027: Jan 26-27, Mar 16-17, Apr 27-28,
    Jun 8-9, Jul 27-28, Sep 14-15, Oct 26-27, Dec 7-8).
  * CPI — BLS release schedule, 08:30 ET (2027: Jan 13, Feb 11, Mar 10,
    Apr 13, May 12, Jun 10, Jul 14, Aug 11, Sep 14, Oct 14, Nov 10, Dec 10).
  * NFP (Employment Situation) — OMB principal-indicator schedule, 08:30 ET
    (2027: Jan 8, Feb 5, Mar 5, Apr 2, May 7, Jun 4, Jul 2, Aug 6, Sep 3,
    Oct 8, Nov 5, Dec 3).

The table stops where the sources stop; a missing month is simply not
gated (an absent gate is safer than a wrong one).
"""
from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")

# (date, release_time_ET, name, kind) — kind "data" = 08:30 print,
# "fomc" = 14:00 statement + 14:30 presser
EVENTS = [
    # jobs report (NFP), 08:30 ET
    ("2027-01-08", "08:30", "jobs report (NFP)", "data"),
    ("2027-02-05", "08:30", "jobs report (NFP)", "data"),
    ("2027-03-05", "08:30", "jobs report (NFP)", "data"),
    ("2027-04-02", "08:30", "jobs report (NFP)", "data"),
    ("2027-05-07", "08:30", "jobs report (NFP)", "data"),
    ("2027-06-04", "08:30", "jobs report (NFP)", "data"),
    ("2027-07-02", "08:30", "jobs report (NFP)", "data"),
    ("2027-08-06", "08:30", "jobs report (NFP)", "data"),
    ("2027-09-03", "08:30", "jobs report (NFP)", "data"),
    ("2027-10-08", "08:30", "jobs report (NFP)", "data"),
    ("2027-11-05", "08:30", "jobs report (NFP)", "data"),
    ("2027-12-03", "08:30", "jobs report (NFP)", "data"),
    # CPI inflation report, 08:30 ET
    ("2027-01-13", "08:30", "CPI inflation report", "data"),
    ("2027-02-11", "08:30", "CPI inflation report", "data"),
    ("2027-03-10", "08:30", "CPI inflation report", "data"),
    ("2027-04-13", "08:30", "CPI inflation report", "data"),
    ("2027-05-12", "08:30", "CPI inflation report", "data"),
    ("2027-06-10", "08:30", "CPI inflation report", "data"),
    ("2027-07-14", "08:30", "CPI inflation report", "data"),
    ("2027-08-11", "08:30", "CPI inflation report", "data"),
    ("2027-09-14", "08:30", "CPI inflation report", "data"),
    ("2027-10-14", "08:30", "CPI inflation report", "data"),
    ("2027-11-10", "08:30", "CPI inflation report", "data"),
    ("2027-12-10", "08:30", "CPI inflation report", "data"),
    # FOMC statement + presser, 14:00 ET on day 2
    ("2027-01-27", "14:00", "FOMC statement + presser", "fomc"),
    ("2027-03-17", "14:00", "FOMC statement + presser", "fomc"),
    ("2027-04-28", "14:00", "FOMC statement + presser", "fomc"),
    ("2027-06-09", "14:00", "FOMC statement + presser", "fomc"),
    ("2027-07-28", "14:00", "FOMC statement + presser", "fomc"),
    ("2027-09-15", "14:00", "FOMC statement + presser", "fomc"),
    ("2027-10-27", "14:00", "FOMC statement + presser", "fomc"),
    ("2027-12-08", "14:00", "FOMC statement + presser", "fomc"),
]

PRE_DATA_MIN = 45     # IV inflates into the print
POST_DATA_MIN = 20    # crush window after the print
PRE_FOMC_MIN = 30     # positioning into the statement
POST_FOMC_MIN = 90    # presser + drift after the statement


def _aware(dt):
    if dt is None:
        return None
    if isinstance(dt, str):
        try:
            dt = datetime.fromisoformat(dt)
        except ValueError:
            return None
    return dt if dt.tzinfo else dt.replace(tzinfo=ET)


def coverage() -> tuple[str, str] | None:
    """(first, last) date the table actually covers, or None if empty.

    The gate can only fire on a date it knows about, so a horizon outside this
    span is UNGUARDED rather than clear. That distinction has to be visible:
    the table was written for 2027 and the app runs in 2026, which meant the
    IV-crush gate never fired once and nothing said so."""
    if not EVENTS:
        return None
    dates = sorted(e[0] for e in EVENTS)
    return dates[0], dates[-1]


def fed_day(d) -> bool | None:
    """Is a Fed decision due at 14:00 on this date? None past the end of the
    table: unknown is not the same as no."""
    fed = [e[0] for e in EVENTS if e[3] == "fomc"]
    if not fed or d.isoformat() > fed[-1][:4] + "-12-31":
        return None
    return d.isoformat() in fed


def is_covered(when) -> bool:
    """False when `when` falls outside the table's span — including before it
    starts, which is the case that was silent."""
    span = coverage()
    if span is None:
        return False
    w = _aware(when)
    if w is None:
        return False
    d = w.astimezone(ET).date().isoformat()
    return span[0] <= d <= span[1]


def blocking_event(created, target):
    """The scheduled event whose IV window traps THIS trade, or None.

    The trap is specific: ENTRY inside the window pays inflated premium
    seconds before the crush; EXIT inside the window sells into the crush.
    So the gate fires when `created` OR `target` falls inside the event's
    IV window — deliberately NOT when an event merely lies somewhere
    between them (a weeks-out horizon containing next month's CPI already
    has the event priced into premium; that is not an entry trap, and a
    looser rule would block every long horizon forever).

    Exits and holds of existing positions are managed regardless (the
    caller only consults this for NEW entries). Naive datetimes and ISO
    strings are accepted; naive values are read as ET."""
    created, target = _aware(created), _aware(target)
    if created is None or target is None or target <= created:
        return None
    for date_s, hhmm, name, kind in EVENTS:
        y, m, d = (int(x) for x in date_s.split("-"))
        hh, mm = (int(x) for x in hhmm.split(":"))
        rel = datetime(y, m, d, hh, mm, tzinfo=ET)
        if kind == "data":
            start = rel - timedelta(minutes=PRE_DATA_MIN)
            end = rel + timedelta(minutes=POST_DATA_MIN)
        else:
            start = rel - timedelta(minutes=PRE_FOMC_MIN)
            end = rel + timedelta(minutes=POST_FOMC_MIN)
        if start <= created <= end or start <= target <= end:
            return {"name": name, "kind": kind,
                    "window": f"{start:%H:%M}–{end:%H:%M}",
                    "release_et": rel.isoformat(timespec="minutes")}
    return None
