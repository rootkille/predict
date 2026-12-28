"""Tests for predict.cboe — Cboe's published volatility indices.

Network-free by construction: every test drives parse_rows() with fixture text,
so the suite never depends on Cboe being up and never downloads a megabyte.

The test that earns its place is test_an_html_page_returned_with_200_raises.
Cboe's older data URLs answer 200 with a 343 KB application shell, so a fetch
that checks only the status code sees success. Whatever replaces a working
source has to fail loudly there, because an empty series read as "no data"
produces a confident wrong answer rather than an error.
"""
from __future__ import annotations

import ast
import datetime as dt
import pathlib

import pytest

from predict import cboe

ROOT = pathlib.Path(__file__).resolve().parents[1]

GOOD = (
    "DATE,OPEN,HIGH,LOW,CLOSE\n"
    "01/02/1990,17.240000,17.240000,17.240000,17.240000\n"
    "01/03/1990,18.100000,19.000000,17.000000,18.550000\n"
)


# ---------------------------------------------------------------- the parser

def test_it_reads_the_published_format():
    out = cboe.parse_rows(GOOD)
    assert out == {dt.date(1990, 1, 2): 17.24, dt.date(1990, 1, 3): 18.55}


def test_it_is_the_close_not_the_open():
    """Column order is DATE,OPEN,HIGH,LOW,CLOSE. Off by one and every vol figure
    in the repo becomes a different number that still looks like a vol figure."""
    out = cboe.parse_rows(GOOD)
    assert out[dt.date(1990, 1, 3)] == 18.55      # CLOSE
    assert out[dt.date(1990, 1, 3)] != 18.10      # OPEN


def test_an_html_page_returned_with_200_raises():
    """THE TRAP. Cboe's retired datahouse paths serve an app shell with status
    200. A parser that cannot tell this from CSV returns {} and the caller reads
    "no data" instead of "broken source"."""
    shell = ('<!DOCTYPE html><html lang="en"><head><meta charSet="utf-8"/>'
             '<script src="/_next/static/chunks/main.js"></script></head>'
             '<body><div id="__next">Loading...</div></body></html>')
    with pytest.raises(cboe.CboeError) as exc:
        cboe.parse_rows(shell)
    assert "not a Cboe daily-price CSV" in str(exc.value)


def test_an_empty_response_raises():
    with pytest.raises(cboe.CboeError):
        cboe.parse_rows("")


def test_a_header_alone_is_not_data():
    """A file with the right header and no rows is a failed download, not a
    series with a gap in it."""
    with pytest.raises(cboe.CboeError):
        cboe.parse_rows("DATE,OPEN,HIGH,LOW,CLOSE\n")


def test_one_bad_row_does_not_discard_the_series():
    rows = (GOOD + "not/a/date,1,2,3,4\n"
            + "02/05/1990,20,20,20,-5\n"          # non-positive close
            + "03/06/1990,20,20,20\n")            # too few fields
    out = cboe.parse_rows(rows)
    assert len(out) == 2                          # the two good ones survive
    assert dt.date(1990, 2, 5) not in out         # a negative close is not a vol
    assert dt.date(1990, 3, 6) not in out


def test_a_repeated_date_takes_the_later_row():
    """The file is chronological, so a repeat is a correction."""
    rows = GOOD + "01/03/1990,1,1,1,99.000000\n"
    assert cboe.parse_rows(rows)[dt.date(1990, 1, 3)] == 99.0


def test_it_reads_the_date_that_disagrees_with_yfinance():
    """2026-02-06 is recorded in the module docstring as 17.76 from Cboe against
    20.37 from yfinance. Pinned here so that switching sources back, or a
    silent change in what Cboe serves, is a test failure rather than a number
    that quietly moves in a backtest."""
    row = "DATE,OPEN,HIGH,LOW,CLOSE\n02/06/2026,17.500000,18.000000,17.400000,17.760000\n"
    assert cboe.parse_rows(row) == {dt.date(2026, 2, 6): 17.76}


def test_the_short_form_series_parse_too():
    """VVIX, OVX and GVZ publish DATE,<SYMBOL> with no OHLC. Assuming five
    columns rejects every row of all three, and the guard reports it as "no
    readable rows" — which reads like an index with no data rather than a file
    shaped differently. This is how the first version of the parser lost VVIX."""
    short = "DATE,VVIX\n03/06/2006,71.730000\n12/24/2026,79.120000\n"
    out = cboe.parse_rows(short)
    assert out == {dt.date(2006, 3, 6): 71.73, dt.date(2026, 12, 24): 79.12}


def test_the_column_is_chosen_from_the_header_not_the_count():
    """A CLOSE column that is not fifth still works, and a two-column file is
    not mistaken for a five-column one."""
    reordered = "DATE,CLOSE,OPEN\n01/02/1990,17.24,17.00\n"
    assert cboe.parse_rows(reordered) == {dt.date(1990, 1, 2): 17.24}
    # an extra trailing column is harmless: CLOSE is still found by name
    padded = "DATE,OPEN,HIGH,LOW,CLOSE,EXTRA\n01/02/1990,1,2,3,4,5\n"
    assert cboe.parse_rows(padded) == {dt.date(1990, 1, 2): 4.0}
    # a header with neither CLOSE nor two columns is not a price file
    with pytest.raises(cboe.CboeError):
        cboe.parse_rows("DATE,VALUE,THING\n01/02/1990,17.24,x\n")


# ---------------------------------------------------------------- the symbols

def test_a_caret_names_the_same_series():
    assert cboe.normalize("^VIX") == "VIX"
    assert cboe.normalize("^VIX1D") == "VIX1D"
    assert cboe.normalize("vix") == "VIX"


def test_the_alias_table_covers_every_series_it_claims():
    """ALIASES and SERIES must agree. A series listed but not aliased is one the
    caller cannot ask for by the name they already have."""
    assert set(cboe.SERIES) == {cboe.normalize(s) for s in cboe.ALIASES}
    for sym in cboe.SERIES:
        assert cboe.normalize(sym) == sym


def test_the_one_day_index_is_the_only_short_tenor():
    """VIX1D is the only series whose tenor matches a day trade, so it is the
    one whose start date caps the whole one-day investigation."""
    assert "VIX1D" in cboe.SERIES
    assert "VIX1W" not in cboe.SERIES


# ---------------------------------------------------------------- purity

def test_the_module_never_falls_back_to_yfinance():
    """The point of this module is that it is a DIFFERENT source. A fallback to
    yfinance would mean a run could silently mix the two across a sample, and
    the 2026-02-06 disagreement above is exactly what that would hide."""
    tree = ast.parse((ROOT / "src" / "predict" / "cboe.py").read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "yfinance" not in imported
    assert imported <= {"__future__", "csv", "datetime", "io", "urllib"}