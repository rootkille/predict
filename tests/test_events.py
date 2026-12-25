"""Scheduled macro-event calendar: the IV windows the market prices in
advance (CPI / NFP / FOMC). An absent gate is safer than a wrong one, so
the table is date-exact and stops where the sources stop."""
from datetime import datetime

from predict import events
from predict.events import blocking_event

ET = events.ET


def test_cpi_morning_horizon_blocked():
    # entering 08:00 with a 08:30 target on CPI day: the whole trade sits
    # inside the IV-inflation window
    ev = blocking_event(datetime(2027, 1, 13, 8, 0, tzinfo=ET),
                        datetime(2027, 1, 13, 8, 30, tzinfo=ET))
    assert ev and "CPI" in ev["name"]


def test_horizon_straddling_the_print_blocked():
    # 08:15 -> 09:15 crosses the 08:30 release (and its 20-min crush window)
    ev = blocking_event(datetime(2027, 1, 13, 8, 15, tzinfo=ET),
                        datetime(2027, 1, 13, 9, 15, tzinfo=ET))
    assert ev and ev["name"]


def test_clear_horizon_not_blocked():
    assert blocking_event(datetime(2027, 1, 13, 10, 0, tzinfo=ET),
                          datetime(2027, 1, 13, 10, 30, tzinfo=ET)) is None
    # day before the print
    assert blocking_event(datetime(2027, 1, 12, 10, 0, tzinfo=ET),
                          datetime(2027, 1, 12, 10, 30, tzinfo=ET)) is None


def test_fomc_statement_window():
    # statement 14:00 ET on day 2 (Jan 27 2027); window 13:30-15:30
    ev = blocking_event(datetime(2027, 1, 27, 13, 45, tzinfo=ET),
                        datetime(2027, 1, 27, 14, 15, tzinfo=ET))
    assert ev and ev["kind"] == "fomc" and ev["window"] == "13:30–15:30"


def test_naive_datetimes_accepted():
    # records store created_at naive; the horizon target carries an offset
    ev = blocking_event("2027-01-13T08:00:00", "2027-01-13T08:30:00-05:00")
    assert ev


def test_long_horizon_containing_an_event_is_not_blocked():
    """Regression: the gate fires on ENTRY or EXIT inside the window — not
    on an event lying somewhere between them. A weeks-out horizon contains
    every future print; blocking those would disable the tool permanently,
    and the event is already priced into that premium anyway."""
    assert blocking_event(datetime(2026, 12, 23, 12, 14, tzinfo=ET),
                          datetime(2027, 6, 1, 16, 0, tzinfo=ET)) is None
    # but a trade EXITING into the crush is still trapped
    assert blocking_event(datetime(2027, 3, 5, 8, 0, tzinfo=ET),
                          datetime(2027, 3, 5, 8, 40, tzinfo=ET)) is not None


def test_table_integrity():
    # every entry parses, is chronologically sane, and FOMC rows land on
    # statement days (day 2 of the two-day meetings)
    from datetime import timedelta
    fomc_2027 = {"2027-01-27", "2027-03-17", "2027-04-28", "2027-06-09",
                 "2027-07-28", "2027-09-15", "2027-10-27", "2027-12-08"}
    seen_fomc = set()
    for date_s, hhmm, name, kind in events.EVENTS:
        y, m, d = (int(x) for x in date_s.split("-"))
        hh, mm = (int(x) for x in hhmm.split(":"))
        rel = datetime(y, m, d, hh, mm, tzinfo=ET)
        assert rel.year == 2027
        if kind == "fomc":
            seen_fomc.add(date_s)
            assert hhmm == "14:00"          # statement time
            assert rel.weekday() == 2       # every 2027 statement is a Wednesday
        else:
            assert hhmm == "08:30"          # data prints are 08:30
    assert seen_fomc == fomc_2027
