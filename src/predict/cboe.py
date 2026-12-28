"""Cboe's published volatility indices — thirty-six years of them, no key.

Why this exists rather than yfinance
    Every volatility backtest in this repo was capped at ten years, because that
    is what the yfinance fetch returned. The cap was never a property of the
    data. Cboe publishes daily OHLC for twelve volatility series as plain CSV at

        https://cdn-api.cboe.com/api/global/us_indices/daily_prices/<SYMBOL>_History.csv

    with no signup, no key and no rate limit observed. VIX there runs from
    1990-01-02. Ten years beginning 2016-12-28 contains no crash; thirty-six
    years contains 2000-02, 2008-09, 2011, 2018Q4, 2020 and 2022, and a claim
    about whether implied vol is unbiased means something different in each of
    those.

THE TRAP THIS MODULE IS MOSTLY HERE TO DEFEND AGAINST
    Cboe's older data URLs — cboe.com/publish/scheduledtask/mktdata/datahouse/*.csv
    — are dead, and they are dead in the worst possible way: they answer 200 with
    a 343 KB HTML application shell. A fetch that checks the status code sees
    success, and a parser that splits on commas produces nonsense it cannot
    distinguish from data.

    So fetch() does not trust the status. parse_rows() requires a header row and
    at least one row it can read as a date and a positive number, and raises
    CboeError when it finds none. A silently empty series is the failure that
    would produce a confident wrong answer.

TWO FILE SHAPES, NOT ONE
    Nine series are `DATE,OPEN,HIGH,LOW,CLOSE`. Three are not: VVIX, OVX and
    GVZ publish `DATE,<SYMBOL>` and nothing else. The first version of this
    parser assumed five columns, and the guard above did its job — it raised
    rather than returning an empty dict — but the right response was to read the
    header. Which column holds the number is now decided from the header, not
    assumed from a column count.

WHICH SERIES
    VIX      30-day S&P 500 implied vol          from 1990-01-02
    VVIX     volatility of VIX                   from 2006-03-06
    VIX6M    6-month leg                         from 2008-01-02
    VIX3M    3-month leg                         from 2009-09-18
    VXN      Nasdaq-100                          from 2009-09-14
    OVX      crude oil                           from 2009-09-18
    GVZ      gold                                from 2009-09-18
    VIX9D    9-day leg                           from 2011-01-04
    VXAPL    Apple                               from 2011-01-07
    VXAZN    Amazon                              from 2011-01-07
    VXEEM    emerging markets                    from 2011-03-16
    VIX1D    1-day, the only honest tenor for a
             day trade                           from 2022-05-13

    VIX1D's start is a property of the index, not of this module's access, and
    no amount of money moves it. A one-day-tenor test is permanently capped near
    1,159 sessions and contains no crash.

KNOWN DISAGREEMENT WITH YFINANCE
    Over the 2,515 days both sources covered as of 2026-12-28 they agree to a
    mean absolute difference of 0.0013 — rounding level. Seven days differ by
    more than a hundredth, six of them by 0.05 to 0.11. One does not:

        2026-02-06   Cboe 17.76   yfinance 20.37

    Cboe is the primary source and yfinance is a redistribution of it, so where
    they disagree Cboe is what this module returns. That date is recorded here
    rather than smoothed over, because it sits inside the sample the existing
    negative result was built on.

Usage:
    from predict.cboe import closes
    vix = closes("VIX")            # {datetime.date: float}
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import urllib.error
import urllib.request

BASE = "https://cdn-api.cboe.com/api/global/us_indices/daily_prices/"
TIMEOUT = 30.0

#: yfinance-style symbol -> the symbol Cboe publishes it under. The caret is the
#: only difference, and mapping it here means callers can keep using the names
#: they already have.
ALIASES = {
    "^VIX": "VIX", "^VIX1D": "VIX1D", "^VIX9D": "VIX9D", "^VIX6M": "VIX6M",
    "^VVIX": "VVIX", "^VIX3M": "VIX3M", "^OVX": "OVX", "^GVZ": "GVZ",
    "^VXN": "VXN", "^VXAPL": "VXAPL", "^VXAZN": "VXAZN", "^VXEEM": "VXEEM",
}

SERIES = tuple(sorted(set(ALIASES.values())))


class CboeError(RuntimeError):
    """The response was not the CSV it claimed to be."""


def normalize(symbol: str) -> str:
    """`^VIX` and `VIX` name the same series."""
    return ALIASES.get(symbol, symbol).lstrip("^").upper()


def _value_column(header: list[str]) -> int:
    """Which column holds the number, read from the header rather than assumed.

    Cboe does not publish one shape. Eight of the twelve series are
    `DATE,OPEN,HIGH,LOW,CLOSE`; VVIX, OVX and GVZ are `DATE,<SYMBOL>` with no
    OHLC at all. Assuming five columns rejects every row of those three, and the
    failure looks like "this index has no data" rather than "this file is shaped
    differently" — which is how the first version of this parser lost VVIX.
    """
    fields = [h.strip().upper() for h in header]
    if fields[:1] != ["DATE"]:
        raise CboeError(f"not a Cboe daily-price CSV; first field is {fields[:1]!r}")
    if "CLOSE" in fields:
        return fields.index("CLOSE")
    if len(fields) == 2:
        return 1
    raise CboeError(f"unrecognised header {fields!r}")


def parse_rows(text: str) -> dict[dt.date, float]:
    """Parse a Cboe daily-price payload into {date: close}.

    Pure, so the parsing rules can be tested without a network. Dates are
    MM/DD/YYYY. Rows that do not parse are skipped, but a payload with NO
    readable row raises: that is the HTML-app-shell case, and returning an empty
    dict for it would turn a broken source into a quiet zero.

    Later rows win, since the file is chronological and a repeat would be a
    correction rather than a conflict.
    """
    out: dict[dt.date, float] = {}
    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration:
        raise CboeError("empty response") from None
    col = _value_column(header)

    skipped = 0
    for row in reader:
        if len(row) <= col:
            skipped += 1
            continue
        try:
            month, day, year = row[0].strip().split("/")
            d = dt.date(int(year), int(month), int(day))
            value = float(row[col])
        except (ValueError, IndexError):
            skipped += 1
            continue
        if value <= 0:
            skipped += 1
            continue
        out[d] = value
    if not out:
        raise CboeError(f"no readable rows in {len(text)} bytes "
                        f"({skipped} skipped) — the source is not serving CSV")
    return out


_cache: dict[str, dict[dt.date, float]] = {}


def fetch(symbol: str, *, refresh: bool = False) -> dict[dt.date, float]:
    """Daily closes for one volatility index, cached for the life of the process.

    The cache is per-process and deliberate. A run loads several series and
    load() may ask for the same one repeatedly; refetching a megabyte each time
    is a slower way to get the same numbers. Nothing is written to disk, so a
    corrupt or partial download can never poison a later run.
    """
    sym = normalize(symbol)
    if not refresh and sym in _cache:
        return _cache[sym]
    url = f"{BASE}{sym}_History.csv"
    try:
        with urllib.request.urlopen(
                urllib.request.Request(url, headers={"accept": "text/csv"}),
                timeout=TIMEOUT) as r:
            text = r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        raise CboeError(f"{sym}: HTTP {e.code} from Cboe") from None
    except urllib.error.URLError as e:
        raise CboeError(f"{sym}: {e.reason}") from None
    data = parse_rows(text)
    _cache[sym] = data
    return data


def closes(symbol: str) -> dict[dt.date, float]:
    """Alias of fetch(), for callers that read better with it."""
    return fetch(symbol)


def first_day(symbol: str) -> dt.date | None:
    """The earliest date this series covers, or None if it cannot be reached."""
    try:
        data = fetch(symbol)
    except CboeError:
        return None
    return min(data) if data else None