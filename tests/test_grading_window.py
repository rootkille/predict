"""The grading window.

A prediction is only evidence if it gets graded. These tests are about the
window wide enough to find the tape the prediction was about — the app was
asking for one day of bars and grading against targets five days old, so every
late grade came back "unavailable" and was dropped for good.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from predict import scoring

ET = ZoneInfo("America/New_York")


def bars(start: str, days: int):
    """A minute frame covering `days` sessions from `start`, 09:30-16:00 ET."""
    idx = pd.date_range(start, periods=days, freq="D", tz=ET)
    frames = []
    for d in idx:
        day = pd.date_range(d.replace(hour=9, minute=30),
                            d.replace(hour=15, minute=59),
                            freq="min", tz=ET)
        frames.append(pd.DataFrame({"Close": [700.0 + i for i in range(len(day))]},
                                   index=day))
    return pd.concat(frames)


class FakeYFModule:
    """Stands in for the yfinance MODULE, not the Ticker: _daily_close does
    `import yfinance as yf` inside the function, so what lands in sys.modules
    has to answer .Ticker."""

    def __init__(self, closes_fn):
        # a callable, not the dict itself: the tests REBIND tape["daily"], and
        # a captured reference would keep pointing at the original empty one
        self._fn = closes_fn

    def Ticker(self, symbol):
        """A method, not a property: the call site is yf.Ticker(symbol)."""
        closes = self._fn()

        class _T:
            def history(self, period=None, interval=None):
                if not closes:
                    return pd.DataFrame({"Close": []},
                                        index=pd.DatetimeIndex([], tz=ET))
                idx = pd.to_datetime(list(closes)).tz_localize(ET)
                return pd.DataFrame({"Close": list(closes.values())}, index=idx)

        return _T()


@pytest.fixture
def tape(monkeypatch):
    from predict import quality
    state = {"bars": None, "daily": {}}
    monkeypatch.setattr(quality, "minute_bars",
                        lambda s, period="1d", use_cache=True: state["bars"])
    monkeypatch.setattr(quality, "bridged_price", lambda s, t: (None, None))
    import sys
    monkeypatch.setitem(sys.modules, "yfinance",
                        FakeYFModule(lambda: state["daily"]))
    return state


def test_a_target_older_than_one_day_is_still_graded(tape):
    """The regression. period='1d' reaches only the newest session, so a target
    from five days ago found nothing and the grade was lost permanently."""
    now = datetime(2026, 12, 28, 12, 0, tzinfo=ET)
    old = now - timedelta(days=5)
    target = old.replace(hour=16, minute=0, second=0, microsecond=0)
    # the newest session has bars, but not the session the target is about
    tape["bars"] = bars(now.strftime("%Y-%m-%d"), 1)
    assert scoring.actual_price_at("^XSP", target)[0] is None
    # widen the window and the same target resolves off the tape itself
    tape["bars"] = bars(old.strftime("%Y-%m-%d"), 6)
    price, how = scoring.actual_price_at("^XSP", target)
    assert price is not None
    assert how == "direct feed"


def test_a_day_target_outside_the_minute_window_falls_back_to_the_close(tape):
    """Minute granularity is capped at eight days. A day-horizon prediction
    asks about the session CLOSE, which the daily bars still hold."""
    now = datetime(2026, 12, 28, 12, 0, tzinfo=ET)
    target = (now - timedelta(days=20)).replace(hour=16, minute=0,
                                                second=0, microsecond=0)
    tape["bars"] = bars(now.strftime("%Y-%m-%d"), 1)
    tape["daily"] = {target.date().isoformat(): 737.84}
    price, how = scoring.actual_price_at("^XSP", target)
    assert price == 737.84
    assert how == "daily close"


def test_a_mid_session_target_is_not_answered_by_a_close(tape):
    """An 11:00 prediction is not asking what the market did at 16:00. Falling
    back to the daily close for it would grade the wrong question."""
    now = datetime(2026, 12, 28, 12, 0, tzinfo=ET)
    target = (now - timedelta(days=20)).replace(hour=11, minute=0,
                                                second=0, microsecond=0)
    tape["bars"] = bars(now.strftime("%Y-%m-%d"), 1)
    tape["daily"] = {target.date().isoformat(): 737.84}
    price, how = scoring.actual_price_at("^XSP", target)
    assert price is None


def test_the_close_of_a_session_with_no_bar_is_not_invented(tape):
    now = datetime(2026, 12, 28, 12, 0, tzinfo=ET)
    target = (now - timedelta(days=20)).replace(hour=16, minute=0,
                                                second=0, microsecond=0)
    tape["bars"] = bars(now.strftime("%Y-%m-%d"), 1)
    tape["daily"] = {}
    assert scoring.actual_price_at("^XSP", target)[0] is None


def test_the_newest_bar_is_still_refused_when_it_is_far_from_the_target(tape):
    """The old guard stays: an approximate grade against a DIFFERENT day's tape
    is worse than no grade."""
    now = datetime(2026, 12, 28, 12, 0, tzinfo=ET)
    target = (now - timedelta(days=3)).replace(hour=16, minute=0,
                                               second=0, microsecond=0)
    tape["bars"] = bars(now.strftime("%Y-%m-%d"), 1)
    tape["daily"] = {}
    price, how = scoring.actual_price_at("^XSP", target)
    assert price is None
    assert "rolled over" in how


def test_the_lookback_walks_back_until_it_covers_the_target():
    assert scoring._periods_covering(datetime(2026, 12, 23, 16, 0, tzinfo=ET)) \
        == ("1d", "3d", "5d", "7d")