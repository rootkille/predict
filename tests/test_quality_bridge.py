"""Feed-bridge tests.

Indices like ^XSP aren't streamed intraday by Yahoo: their 1-min feed is
sparse and freezes at the open (observed live: 4 bars stuck at 09:33 while SPY
streamed to 09:48). Without a bridge the session board grades realized slot
moves against frozen prices and the analysis predicts off a stale spot.

These pin the repair layer: the bridge-ratio preference (a real contemporaneous
common 1-min bar over the daily-close basis), effective_bars freshness
selection, the no-intraday gate, and that grading stays direction-correct.
"""
import pandas as pd
import pytest

from predict import quality

ET = "America/New_York"


@pytest.fixture(autouse=True)
def _clear_cache():
    quality._bars_cache.clear()
    yield
    quality._bars_cache.clear()


def _mb(prices, start="2026-12-24 09:30"):
    idx = pd.date_range(start, periods=len(prices), freq="1min", tz=ET)
    return pd.DataFrame({
        "Open": list(prices),
        "High": [p * 1.001 for p in prices],
        "Low": [p * 0.999 for p in prices],
        "Close": list(prices),
        "Volume": [1000.0] * len(prices),
    }, index=idx)


def _mock_minute(monkeypatch, by_symbol):
    def fake(sym, *a, **k):
        return by_symbol.get(sym, by_symbol.get(sym.upper() if isinstance(sym, str) else sym))
    monkeypatch.setattr(quality, "minute_bars", fake)


def _mock_daily(monkeypatch, closes_by_symbol):
    class _FakeTicker:
        def __init__(self, sym):
            self.sym = sym

        def history(self, period=None, interval=None):
            d = closes_by_symbol.get(self.sym, {})
            idx = pd.to_datetime(list(d.keys()))
            return pd.DataFrame({"Close": list(d.values())}, index=idx)

    monkeypatch.setattr(quality.yf, "Ticker", _FakeTicker)


# ---------------------------------------------------------------- daily basis

def test_daily_basis_uses_last_common_date(monkeypatch):
    _mock_daily(monkeypatch, {
        "^XSP": {"2026-12-23": 737.84, "2026-12-24": 740.0},
        "SPY": {"2026-12-23": 734.44, "2026-12-24": 738.0},
    })
    basis, note = quality._daily_basis("^XSP", "SPY")
    assert basis == pytest.approx(740.0 / 738.0, rel=1e-4)
    assert "2026-12-24" in note


def test_daily_basis_no_common_date_is_none(monkeypatch):
    _mock_daily(monkeypatch, {
        "^XSP": {"2026-12-24": 740.0},
        "SPY": {"2026-12-23": 734.44},
    })
    assert quality._daily_basis("^XSP", "SPY")[0] is None


# ---------------------------------------------------------------- bridge ratio

def test_realized_vol_uses_fresh_proxy_tape(monkeypatch):
    """RV for an index with no fresh intraday feed comes from the bridge
    proxy's tape (returns are scale-free), LABELLED with which tape; a stale
    tape is omitted rather than guessed."""
    import pandas as pd
    from datetime import datetime, timedelta
    from predict import quality
    now = datetime.now(quality.ET).replace(second=0, microsecond=0)
    idx = pd.date_range(now - timedelta(minutes=61), periods=62, freq="min",
                        tz=quality.ET)
    closes = [700.0 + (0.1 if i % 2 else 0.0) for i in range(62)]
    bars = pd.DataFrame({"Close": closes}, index=idx)
    monkeypatch.setattr(quality, "minute_bars",
                        lambda sym, period="1d", use_cache=True:
                        bars if sym == "SPY" else None)
    vol, via = quality.realized_vol_pct("^XSP")
    assert vol is not None and vol > 0 and via == "via SPY"
    old = bars.copy()
    old.index = old.index - timedelta(minutes=30)   # outside MAX_LAG_MIN
    monkeypatch.setattr(quality, "minute_bars",
                        lambda sym, period="1d", use_cache=True: old)
    assert quality.realized_vol_pct("^XSP") == (None, None)


def test_bridge_ratio_prefers_common_minute_bar(monkeypatch):
    # both feeds overlap -> the contemporaneous print wins over the daily basis
    _mock_minute(monkeypatch, {
        "^XSP": _mb([737.0, 738.0]),                 # 09:30, 09:31
        "SPY": _mb([734.0, 734.5]),
    })
    _mock_daily(monkeypatch, {                        # must NOT be consulted
        "^XSP": {"2026-12-24": 999.0}, "SPY": {"2026-12-24": 1.0},
    })
    ratio, note = quality._bridge_ratio("^XSP", "SPY")
    assert ratio == pytest.approx(738.0 / 734.5, rel=1e-4)   # last common 09:31
    assert "@" in note


def test_bridge_ratio_falls_back_to_daily_without_minute_bars(monkeypatch):
    _mock_minute(monkeypatch, {"^XSP": None, "SPY": _mb([734.0])})
    _mock_daily(monkeypatch, {
        "^XSP": {"2026-12-24": 740.0}, "SPY": {"2026-12-24": 738.0},
    })
    ratio, note = quality._bridge_ratio("^XSP", "SPY")
    assert ratio == pytest.approx(740.0 / 738.0, rel=1e-4)
    assert "daily basis" in note


# ---------------------------------------------------------------- bridged price

def test_bridged_price_repairs_a_symbol_with_no_intraday_feed(monkeypatch):
    # Dec 24 bars: without this the test failed whenever it ran in market hours
    monkeypatch.setattr(quality, "_in_session", lambda when: False)
    # THE index case: XSP has zero 1-min bars, SPY streams -> daily-basis bridge
    _mock_minute(monkeypatch, {"^XSP": None, "SPY": _mb([738.0, 738.5])})
    _mock_daily(monkeypatch, {
        "^XSP": {"2026-12-24": 740.4}, "SPY": {"2026-12-24": 738.5},
    })
    price, method = quality.bridged_price("^XSP")
    # ratio = 740.4/738.5; proxy latest close 738.5 -> price lands back on 740.4
    assert price == pytest.approx(740.4, rel=1e-3)
    assert "daily basis" in method


def test_bridged_price_without_bridge_configured_is_none():
    # a symbol absent from BRIDGE_MAP -> (None, None), and crucially no fetch
    price, method = quality.bridged_price("ZZZ_NOT_MAPPED")
    assert price is None and method is None


# ---------------------------------------------------------------- effective bars

def test_effective_bars_prefers_fresher_native(monkeypatch):
    native = _mb([740.0, 741.0], start="2026-12-24 09:40")   # 09:40, 09:41
    proxy = _mb([738.0, 738.5], start="2026-12-24 09:30")     # staler last bar
    _mock_minute(monkeypatch, {"^XSP": native, "SPY": proxy})
    bars, src = quality.effective_bars("^XSP")
    assert src == "native"
    assert float(bars.Close.iloc[-1]) == 741.0                # untouched


def test_effective_bars_bridges_when_native_is_stale(monkeypatch):
    native = _mb([738.0, 740.0], start="2026-12-24 09:32")            # frozen 09:33
    proxy = _mb([735.0, 736.0, 737.0, 738.0, 739.0],
                start="2026-12-24 09:30")                             # live to 09:34
    _mock_minute(monkeypatch, {"^XSP": native, "SPY": proxy})
    _mock_daily(monkeypatch, {
        "^XSP": {"2026-12-24": 740.0}, "SPY": {"2026-12-24": 738.0},
    })
    bars, src = quality.effective_bars("^XSP")
    assert src.startswith("bridged:SPY")
    # last common bar 09:33 -> ratio 740/738; proxy last close 739 rescaled
    expected = 739.0 * (740.0 / 738.0)
    assert float(bars.Close.iloc[-1]) == pytest.approx(expected, rel=1e-3)
    # direction preserved: the rescaled path still rises (grading is direction)
    assert bars.Close.iloc[-1] > bars.Close.iloc[0]


def test_effective_bars_none_when_no_feed_has_data(monkeypatch):
    _mock_minute(monkeypatch, {"^XSP": None, "SPY": None})
    bars, src = quality.effective_bars("^XSP")
    assert bars is None and src is None


# ---------------------------------------------------------------- gates

def test_check_feed_flags_no_intraday_and_names_the_bridge(monkeypatch):
    _mock_minute(monkeypatch, {"^XSP": None})
    q = quality.check_feed("^XSP")
    assert q["no_intraday"] is True
    assert q["bridge"] == "SPY"
    assert any("bridge" in w for w in q["warnings"])


def test_full_quality_report_bridges_on_no_intraday(monkeypatch):
    # Dec 24 bars: without this the test failed whenever it ran in market hours
    monkeypatch.setattr(quality, "_in_session", lambda when: False)
    _mock_minute(monkeypatch, {"^XSP": None, "SPY": _mb([738.0, 738.5])})
    _mock_daily(monkeypatch, {
        "^XSP": {"2026-12-24": 740.4}, "SPY": {"2026-12-24": 738.5},
    })
    q = quality.full_quality_report("^XSP")
    assert q["feed"]["no_intraday"] is True
    assert q.get("bridged_now_price") is not None       # the repair fired
    assert "SPY" in (q.get("bridge_method") or "")


# ---------------------------------------------------------------- board wiring

def test_levels_reports_bridged_source(monkeypatch):
    from predict import data, session
    monkeypatch.setattr(data, "fetch_quote",
                        lambda sym: {"previous_close": 731.0, "last_price": 740.0})
    bars = _mb([738.0, 739.0, 740.0], start="2026-12-24 09:30")
    monkeypatch.setattr(quality, "effective_bars",
                        lambda sym: (bars, "bridged:SPY (test basis)"))
    lv = session.levels("^XSP", today=pd.Timestamp("2026-12-24").date())
    assert lv["bars_source"] == "bridged:SPY (test basis)"
    assert lv["open"] == 738.0
    assert lv["last"] == 740.0


def test_slot_moves_grades_direction_from_the_freshest_path(monkeypatch):
    from predict import session
    from datetime import datetime
    from zoneinfo import ZoneInfo
    bars = _mb([738.0, 739.0, 740.0, 741.0], start="2026-12-24 09:30")
    monkeypatch.setattr(quality, "effective_bars", lambda sym: (bars, "bridged:SPY"))
    now = datetime(2026, 12, 24, 9, 45, tzinfo=ZoneInfo(ET))
    moves = session._slot_moves("^XSP", [{"start": "09:30", "end": "10:00"}], now)
    m = moves["09:30"]
    assert m["status"] == "live"                 # 10:00 slot still open at 09:45
    assert m["actual_dir"] == "up"               # graded off the live path
    assert m["actual_pts"] == pytest.approx(3.0)  # 741 last - 738 day open


def test_slot_moves_survives_a_gap_in_the_tape(monkeypatch):
    """An empty slot in the middle of the session must not end the grading.

    A feed outage or a half-day can leave one slot with no bars while later
    slots have them. `break` on the first empty slot dropped every slot after
    the gap, so the board quietly stopped grading mid-session and the score
    read as if the rest of the day had not happened."""
    from predict import session
    from datetime import datetime
    from zoneinfo import ZoneInfo
    # 09:30-09:32 and 09:36-09:38 have bars; the 09:34-09:36 slot is empty
    bars = _mb([738.0, 739.0, 740.0], start="2026-12-24 09:30")
    bars = pd.concat([bars, _mb([742.0, 743.0], start="2026-12-24 09:36")])
    monkeypatch.setattr(quality, "effective_bars", lambda sym: (bars, "test"))
    now = datetime(2026, 12, 24, 10, 0, tzinfo=ZoneInfo(ET))
    slots = [{"start": "09:30", "end": "09:34"},
             {"start": "09:34", "end": "09:36"},
             {"start": "09:36", "end": "09:40"}]
    moves = session._slot_moves("^XSP", slots, now)
    assert "09:30" in moves and moves["09:30"]["status"] == "done"
    assert "09:34" not in moves            # the gap: no bars, no grade
    assert "09:36" in moves                # ...and the slot AFTER it still grades
    assert moves["09:36"]["actual_dir"] == "up"


def test_slot_moves_stops_at_a_genuinely_future_slot(monkeypatch):
    from predict import session
    from datetime import datetime
    from zoneinfo import ZoneInfo
    bars = _mb([738.0, 739.0], start="2026-12-24 09:30")
    monkeypatch.setattr(quality, "effective_bars", lambda sym: (bars, "test"))
    now = datetime(2026, 12, 24, 9, 35, tzinfo=ZoneInfo(ET))
    moves = session._slot_moves("^XSP", [{"start": "10:00", "end": "10:30"}], now)
    assert moves == {}                     # nothing after the close of data


# ---------------------------------------------------------------- quote freshness
# fetch_quote reads fast_info.last_price, which freezes at the PRIOR close for
# symbols Yahoo doesn't stream intraday. The daily bar carries the fresher
# native print, so the quote feed is repaired from it when it's detected stale.

def _fake_quote_ticker(monkeypatch, data_mod, fi_vals, daily_closes):
    fi = type("FI", (), {})()
    for k, v in fi_vals.items():
        setattr(fi, k, v)

    class FakeTicker:
        def __init__(self, sym):
            self.sym = sym

        @property
        def fast_info(self):
            return fi

        def history(self, period=None, interval=None):
            if interval == "1d":
                idx = pd.to_datetime(list(daily_closes.keys()))
                return pd.DataFrame({"Close": list(daily_closes.values())}, index=idx)
            return pd.DataFrame()

    monkeypatch.setattr(data_mod.yf, "Ticker", FakeTicker)


def test_fetch_quote_repairs_frozen_index_quote(monkeypatch):
    from predict import data
    _fake_quote_ticker(monkeypatch, data, {
        "last_price": 737.84, "previous_close": 731.59, "open": 736.0,
        "day_high": None, "day_low": None, "year_high": None, "year_low": None,
        "market_state": "REGULAR", "currency": "USD",
    }, {"2026-12-23": 737.84, "2026-12-24": 740.40})
    q = data.fetch_quote("^XSP")
    assert q["last_price"] == 740.40          # repaired to the fresher daily close
    assert q.get("price_source") == "daily"


def test_fetch_quote_keeps_realtime_quote_for_liquid_stock(monkeypatch):
    from predict import data
    _fake_quote_ticker(monkeypatch, data, {
        "last_price": 738.59, "previous_close": 734.44, "open": 736.0,
        "day_high": 738.64, "day_low": 736.28, "year_high": None, "year_low": None,
        "market_state": "REGULAR", "currency": "USD",
    }, {"2026-12-23": 734.44, "2026-12-24": 738.55})
    q = data.fetch_quote("SPY")
    assert q["last_price"] == 738.59          # real-time quote is not a past close
    assert q.get("price_source") is None      # -> no repair, fast_info kept
