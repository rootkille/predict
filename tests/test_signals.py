"""Tests for the accuracy signal stack: seasonality drift, news velocity,
bias correction, and naive-skill benchmarking."""
from datetime import datetime, timedelta, timezone

import pytest

from predict import data, quality, scoring, signals


ET = signals.ET


# ---------------------------------------------------------------- seasonality

def test_expected_drift_sums_hourly_profile():
    # synthetic profile: +0.1%/hr for hours 9-15
    table = {h: 0.1 for h in range(9, 16)}
    now = datetime(2026, 12, 23, 12, 0, tzinfo=ET)      # Wed
    target = datetime(2026, 12, 23, 15, 0, tzinfo=ET)   # 3 hours ahead
    drift, note = signals.expected_drift("FAKE", now, target, table=table)
    # hours 12,13,14 => 3 * 0.1 = 0.3
    assert drift == pytest.approx(0.3)
    assert note


def test_expected_drift_capped():
    table = {h: 0.5 for h in range(9, 16)}
    now = datetime(2026, 12, 23, 9, 30, tzinfo=ET)
    target = datetime(2026, 12, 30, 16, 0, tzinfo=ET)  # a week
    drift, _ = signals.expected_drift("FAKE", now, target, table=table)
    assert drift == pytest.approx(signals.DRIFT_CAP_PCT)  # capped at 0.6


def test_expected_drift_skips_weekends():
    table = {h: 0.1 for h in range(9, 16)}
    fri = datetime(2026, 12, 25, 15, 0, tzinfo=ET)   # Friday 15:00
    mon = datetime(2026, 12, 28, 10, 0, tzinfo=ET)   # Monday 10:00
    drift, _ = signals.expected_drift("FAKE", fri, mon, table=table)
    # Fri 15:00-16:00 held in full => 0.1; Sat/Sun skipped; Mon 09:30-10:00
    # held => half the 09:00 bucket => 0.05. Total 0.15.
    assert drift == pytest.approx(0.15)


def test_expected_drift_charges_only_the_hours_held():
    """A horizon does not buy whole hourly buckets it only partly spans.

    10:20 -> 11:10 holds 40 min of the 10:00 hour and 10 min of the 11:00
    hour. Summing whole means over the hours the cursor walks past charges
    0.2 for 50 minutes of exposure."""
    table = {h: 0.3 for h in range(9, 16)}
    now = datetime(2026, 12, 23, 10, 20, tzinfo=ET)
    target = datetime(2026, 12, 23, 11, 10, tzinfo=ET)
    drift, _ = signals.expected_drift("FAKE", now, target, table=table)
    assert drift == pytest.approx(0.3 * (40 + 10) / 60.0)


def test_expected_drift_never_charges_the_full_opening_hour():
    """The session opens at 09:30, so the 09:00 profile bucket describes at
    most half an hour — a pre-market horizon must not buy all of it."""
    table = {h: 0.2 for h in range(9, 16)}
    now = datetime(2026, 12, 23, 8, 0, tzinfo=ET)     # pre-market
    target = datetime(2026, 12, 23, 10, 0, tzinfo=ET)
    drift, _ = signals.expected_drift("FAKE", now, target, table=table)
    # 08:00 and 09:00 hours: the 09 bucket is capped at 0.5 => 0.2*0.5 = 0.1
    assert drift == pytest.approx(0.1)


def test_expected_drift_zero_outside_session():
    table = {h: 0.1 for h in range(9, 16)}
    now = datetime(2026, 12, 23, 16, 30, tzinfo=ET)   # after the bell
    target = datetime(2026, 12, 23, 17, 0, tzinfo=ET)
    drift, _ = signals.expected_drift("FAKE", now, target, table=table)
    assert drift == pytest.approx(0.0)


def _stale_fresh():
    """(cash bars, futures bars) with the cash feed 3 minutes behind.

    The anchor measures the futures move between the last bar BOTH feeds share
    and the newest futures bar, so with the two feeds ending together the move
    is zero by construction and nothing is tested."""
    import pandas as pd
    et = "America/New_York"
    cash_idx = pd.date_range("2026-12-23 10:00", periods=4, freq="min", tz=et)
    fut_idx = pd.date_range("2026-12-23 10:00", periods=7, freq="min", tz=et)
    cash = pd.DataFrame({"Close": [742.0, 742.1, 742.2, 742.3]}, index=cash_idx)
    fut = pd.DataFrame({"Close": [6800.0, 6802.0, 6804.0, 6806.0,
                                  6808.0, 6810.0, 6812.0]}, index=fut_idx)
    return cash, fut


def test_futures_anchor_refuses_an_impossible_move(monkeypatch):
    """One bad futures bar must not re-price spot.

    The anchor corrects a stale cash print by a few basis points. Uncapped, a
    corrupt or badly timestamped futures bar moves spot by whatever it says,
    and sigma, the strike choice, the cost gate and the ticket's bid are all
    computed from that number."""
    import pandas as pd
    cash, fut = _stale_fresh()
    fut["Close"] = [6800.0, 6802.0, 6804.0, 6806.0,
                    6808.0, 6810.0, 7400.0]          # +8.7% in the last bar
    monkeypatch.setattr(quality, "minute_bars", lambda s: cash)
    monkeypatch.setattr(signals, "_bars", lambda s, **kw: fut)
    adj, note = signals.futures_adjusted_spot("^XSP", 742.3)
    assert adj == 742.3                       # spot untouched
    assert note and "cap" in note             # and it says why
    assert signals.FUTURES_ADJ_MAX_PCT == 1.0


def test_futures_anchor_still_adjusts_a_plausible_move(monkeypatch):
    import pandas as pd
    cash, fut = _stale_fresh()
    # the anchor measures from the last bar BOTH feeds share (10:03 = 6806),
    # not from the oldest futures bar: 6806 -> 6812 = +0.088%
    monkeypatch.setattr(quality, "minute_bars", lambda s: cash)
    monkeypatch.setattr(signals, "_bars", lambda s, **kw: fut)
    adj, note = signals.futures_adjusted_spot("^XSP", 742.3)
    assert adj > 742.3
    assert adj == pytest.approx(round(742.3 * 6812.0 / 6806.0, 2))
    assert note and "cap" not in note


def test_futures_anchor_is_a_noop_when_the_feeds_agree(monkeypatch):
    """Equal freshness means no move to correct — not a fabricated one."""
    import pandas as pd
    cash, fut = _stale_fresh()
    fut = fut.iloc[:len(cash)]
    monkeypatch.setattr(quality, "minute_bars", lambda s: cash)
    monkeypatch.setattr(signals, "_bars", lambda s, **kw: fut)
    adj, note = signals.futures_adjusted_spot("^XSP", 742.3)
    assert adj == 742.3
    assert note is None


def test_expected_drift_none_when_target_past():
    now = datetime(2026, 12, 23, 12, 0, tzinfo=ET)
    drift, _ = signals.expected_drift("FAKE", now, now - timedelta(hours=1), table={9: 0.1})
    assert drift is None


# ---------------------------------------------------------------- news velocity

def _item(minutes_ago):
    pub = (datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)).isoformat()
    return {"title": f"x{minutes_ago}", "source": "t", "published": pub}


def test_news_velocity_burst_detected():
    items = [_item(i) for i in range(8)]  # 8 headlines within last 60 min
    v = data.news_velocity(items)
    assert v["burst"] is True
    assert v["count_window"] == 8
    assert "BURST" in v["verdict"]


def test_news_velocity_quiet():
    items = [_item(120), _item(200), _item(400)]
    v = data.news_velocity(items)
    assert v["burst"] is False
    assert v["count_window"] == 0


def test_news_velocity_fresh_single():
    items = [_item(5), _item(300)]
    v = data.news_velocity(items)
    assert v["burst"] is False
    assert v["latest_age_min"] == pytest.approx(5, abs=1)
    assert "fresh" in v["verdict"]


def test_news_velocity_empty():
    v = data.news_velocity([])
    assert v["burst"] is False
    assert v["latest_age_min"] is None


# ---------------------------------------------------------------- bias correction

@pytest.fixture
def fake_scorecard(monkeypatch):
    def _set(entries):
        monkeypatch.setattr(scoring, "load_scorecard", lambda: entries)
    return _set


def test_bias_correction_needs_samples(fake_scorecard):
    fake_scorecard([{"symbol": "^XSP", "residual_pct": 0.1, "horizon_tmin": 200} for _ in range(4)])
    assert scoring.bias_correction("^XSP", 200) is None  # only 4 samples


def test_bias_correction_computes_mean(fake_scorecard):
    fake_scorecard([{"symbol": "^XSP", "residual_pct": r, "horizon_tmin": 200}
                    for r in (0.2, -0.1, 0.3, 0.0, 0.1) * 10])
    bias, n = scoring.bias_correction("^XSP", 200)
    assert n == 50
    assert bias == pytest.approx(0.1)  # mean of residuals


def test_bias_correction_buckets_by_horizon(fake_scorecard):
    fake_scorecard([{"symbol": "^XSP", "residual_pct": 0.5, "horizon_tmin": 20}]  # short bucket
                   + [{"symbol": "^XSP", "residual_pct": -0.3, "horizon_tmin": 1500} for _ in range(60)])
    # short bucket has 1 sample -> None; weekly bucket (<=1950 min) has 60 -> -0.3
    assert scoring.bias_correction("^XSP", 20) is None
    bias, n = scoring.bias_correction("^XSP", 1500)
    assert bias == pytest.approx(-0.3)
    assert n == 60


def test_bias_correction_symbol_isolated(fake_scorecard):
    fake_scorecard([{"symbol": "SPY", "residual_pct": 0.5, "horizon_tmin": 200} for _ in range(6)])
    assert scoring.bias_correction("^XSP", 200) is None


# ---------------------------------------------------------------- naive-skill benchmark

def test_skill_vs_naive_positive(fake_scorecard):
    # tool MAE 0.1% vs naive MAE 0.5% -> skill = 1 - 0.1/0.5 = 0.8
    entries = [{"symbol": "^XSP", "point_error_pct": 0.1, "naive_error_pct": -0.5,
                "horizon_tmin": 200, "brier": 0.1} for _ in range(4)]
    fake_scorecard(entries)
    stats = scoring.calibration_stats()
    assert stats["skill_vs_naive"] == pytest.approx(0.8)
    assert stats["naive_mae_pct"] == pytest.approx(0.5)


def test_skill_vs_naive_negative_warns(fake_scorecard):
    # tool MAE 0.6% vs naive 0.2% -> skill = -2.0, must warn
    entries = [{"symbol": "^XSP", "point_error_pct": 0.6, "naive_error_pct": 0.2,
                "horizon_tmin": 200} for _ in range(4)]
    fake_scorecard(entries)
    stats = scoring.calibration_stats()
    assert stats["skill_vs_naive"] < 0
    assert any("naive" in h for h in stats["correction_hints"])


# ---------------------------------------------------------------- futures anchor (pure logic)

def test_futures_adjusted_spot_no_mapping():
    # unmapped symbol -> price returned unchanged
    price, note = signals.futures_adjusted_spot("NVDA", 135.0)
    assert price == 135.0
    assert note is None


# ---------------------------------------------------------------- EWMA realized vol

def _synthetic_bars(day_steps):
    """5 session days x 390 one-min bars; each day alternates +-step (per-day
    vol == step). Returns a DataFrame shaped like yfinance history (ET tz)."""
    import pandas as pd
    idx = []
    for d in pd.bdate_range("2026-12-14", periods=5):
        idx += list(pd.date_range(d + pd.Timedelta(hours=9, minutes=30),
                                  periods=390, freq="1min"))
    idx = pd.DatetimeIndex(idx).tz_localize(ET)
    closes, px = [], 100.0
    for day, step in enumerate(day_steps):
        for i in range(390):
            if i:
                px *= 1 + step * (1 if i % 2 else -1)
            closes.append(px)
    return pd.DataFrame({"Close": closes}, index=idx)


def test_ewma_vol_decays_old_spikes(monkeypatch):
    # storm in the MIDDLE of the week: flat 5d std stays high, EWMA (calm
    # sessions most recent) must come down toward the calm regime
    storm, calm = 0.0015, 0.0002
    bars = _synthetic_bars([calm, storm, calm, calm, calm])
    monkeypatch.setattr(signals, "_bars", lambda sym, period="7d", interval="1m": bars)
    rv = signals.realized_vol_pct("FAKE")
    flat = bars.Close.pct_change().dropna().std() * 100 * (390 * 252) ** 0.5
    assert rv < flat * 0.92          # decayed toward the calm recent sessions
    assert rv > flat * 0.55          # but the spike is still partly felt


def test_ewma_vol_reacts_fast_to_fresh_spike(monkeypatch):
    # storm TODAY: EWMA must sit ABOVE the flat window (fresh vol dominates)
    storm, calm = 0.0015, 0.0002
    bars = _synthetic_bars([calm, calm, calm, calm, storm])
    monkeypatch.setattr(signals, "_bars", lambda sym, period="7d", interval="1m": bars)
    rv = signals.realized_vol_pct("FAKE")
    flat = bars.Close.pct_change().dropna().std() * 100 * (390 * 252) ** 0.5
    assert rv > flat * 1.05


def test_vol_blend_note_is_ewma(monkeypatch):
    from datetime import datetime, timedelta
    bars = _synthetic_bars([0.0002] * 5)
    monkeypatch.setattr(signals, "_bars", lambda sym, period="7d", interval="1m": bars)
    now = datetime.now(ET)
    hz = {"target_et": (now + timedelta(hours=1)).isoformat(),
          "trading_days_ahead": 1 / 390, "label": "test", "minutes_ahead": 60}
    feats = {"spot": 700.0, "vol_annual_pct": 12.0, "vol_source": "VIX1D"}
    notes = signals.enrich("FAKE", feats, hz)  # unmapped symbol -> no futures call
    assert "EWMA" in notes["vol_blend"]
    # bands rebuilt around the blended sigma: 85% strictly wider than 1sigma
    b = feats["bands"]
    w85 = (b["eighty_five"][1] - b["eighty_five"][0]) / 2
    w1 = (b["one_sigma"][1] - b["one_sigma"][0]) / 2
    assert w85 > w1


# ------------------------------------------------------- the bars fetch cache

def _fake_yf(monkeypatch, empty=False):
    """A yf stand-in that counts history() calls."""
    import pandas as pd

    class T:
        made = 0

        def __init__(self, symbol):
            pass

        def history(self, period=None, interval=None):
            T.made += 1
            T.last = (period, interval)
            if empty:
                return pd.DataFrame()
            idx = pd.date_range("2026-12-01", periods=5, freq="h",
                                tz="America/New_York")
            return pd.DataFrame({"Close": [1.0] * 5}, index=idx)

    monkeypatch.setattr(signals, "yf", type("Y", (), {"Ticker": T}))
    return T


def test_historical_bars_are_cached_and_the_price_frame_is_not(monkeypatch):
    """enrich() pulls a year of hourly bars and seven days of 1-min bars per
    analysis, and the board re-pulls the 7-day frame every couple of minutes.
    Neither is a price: five minutes off the newest bar is noise inside a
    yearly mean or a seven-day window.

    The 1-day frame is the futures anchor's whole input — it exists to correct
    a stale cash print by a few basis points, so caching it would make the
    correction as stale as the price it corrects. That one stays live."""
    from predict.cache import TTLCache
    monkeypatch.setattr(signals, "_bars_cache", TTLCache(signals._BARS_TTL_S))
    T = _fake_yf(monkeypatch)

    signals._bars("SPY", period="7d")
    signals._bars("SPY", period="7d")
    signals._bars("spy", period="7d")          # same key, different case
    assert T.made == 1

    signals._bars("SPY", period="1y", interval="1h")
    assert T.made == 2                          # a different key is a fetch
    signals._bars("SPY", period="1y", interval="1h")
    assert T.made == 2

    signals._bars("ES=F", period="1d")
    signals._bars("ES=F", period="1d")
    assert T.made == 4                          # never cached


def test_an_empty_feed_is_remembered_not_re_fetched_every_call(monkeypatch):
    """A year of hourly bars re-fetched on every board poll because Yahoo
    returned nothing once is the hammering the cache exists to stop."""
    from predict.cache import TTLCache
    monkeypatch.setattr(signals, "_bars_cache", TTLCache(signals._BARS_TTL_S))
    T = _fake_yf(monkeypatch, empty=True)

    assert signals._bars("SPY", period="7d") is None
    assert signals._bars("SPY", period="7d") is None
    assert T.made == 1
