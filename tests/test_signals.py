"""Tests for the accuracy signal stack: seasonality drift, news velocity,
bias correction, and naive-skill benchmarking."""
from datetime import datetime, timedelta, timezone

import pytest

from predict import data, scoring, signals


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
    # Fri hour 15 => 0.1; weekend skipped; Mon hours 9 => 0.1. Total 0.2
    assert drift == pytest.approx(0.2)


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
                    for r in (0.2, -0.1, 0.3, 0.0, 0.1)])
    bias, n = scoring.bias_correction("^XSP", 200)
    assert n == 5
    assert bias == pytest.approx(0.1)  # mean of residuals


def test_bias_correction_buckets_by_horizon(fake_scorecard):
    fake_scorecard([{"symbol": "^XSP", "residual_pct": 0.5, "horizon_tmin": 20}]  # short bucket
                   + [{"symbol": "^XSP", "residual_pct": -0.3, "horizon_tmin": 1500} for _ in range(6)])
    # short bucket has 1 sample -> None; weekly bucket (<=1950 min) has 6 -> -0.3
    assert scoring.bias_correction("^XSP", 20) is None
    bias, n = scoring.bias_correction("^XSP", 1500)
    assert bias == pytest.approx(-0.3)
    assert n == 6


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
