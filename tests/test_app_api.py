"""App API surface — the pieces the UI trusts blindly:

- /api/live must expose the BRIDGED price for symbols whose native feed
  Yahoo doesn't stream (the header used to show a 15-min-stale print as
  "the price" while the analysis anchored elsewhere, and even mislabeled
  the stale print "bridged est")
- /api/tracking must grade the record the hero shows — several records can
  share one target (a manual re-run of a clamped close), and matching on
  target alone displayed the wrong grade
- the market-state fallback must know the session calendar (half-days,
  holidays), not a fixed 9:30-16:00 rule
"""
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from predict import app as app_mod, config

ET = ZoneInfo("America/New_York")


# ---------------------------------------------------------- market state

def test_infer_market_state_knows_half_days_and_holidays():
    assert app_mod._infer_market_state(
        datetime(2026, 12, 24, 13, 5, tzinfo=ET)) == "CLOSED"   # half-day bell
    assert app_mod._infer_market_state(
        datetime(2026, 12, 25, 10, 0, tzinfo=ET)) == "CLOSED"   # Christmas
    assert app_mod._infer_market_state(
        datetime(2026, 12, 28, 10, 0, tzinfo=ET)) == "REGULAR"
    assert app_mod._infer_market_state(
        datetime(2026, 12, 28, 8, 0, tzinfo=ET)) == "PRE"


# ------------------------------------------------------------- /api/live

def test_api_live_exposes_bridged_price_for_stale_feeds(monkeypatch):
    from predict import data as data_mod, quality, session as session_mod
    monkeypatch.setattr(data_mod, "fetch_quote", lambda s: {
        "last_price": 743.01, "previous_close": 737.81, "day_high": 743.66,
        "day_low": 739.39, "market_state": None})
    monkeypatch.setattr(quality, "minute_bars", lambda s, period="1d": None)
    monkeypatch.setattr(
        quality, "bridged_price",
        lambda s, target=None: (742.48, "bridged via SPY (ratio 1.00431 @ 12:36)"))
    monkeypatch.setattr(session_mod, "market_status",
                        lambda now=None: {"state": "open", "label": "OPEN",
                                          "detail": ""})
    out = app_mod.api_live("^XSP")
    assert out["bridged_price"] == 742.48
    assert "SPY" in out["bridge_note"]
    assert out["price"] == 743.01  # native kept for honesty; the UI picks


def test_api_live_omits_bridge_when_symbol_has_none(monkeypatch):
    from predict import data as data_mod, quality
    monkeypatch.setattr(data_mod, "fetch_quote", lambda s: {
        "last_price": 100.0, "previous_close": 99.0, "market_state": "REGULAR"})
    monkeypatch.setattr(quality, "minute_bars", lambda s, period="1d": None)
    monkeypatch.setattr(quality, "bridged_price", lambda s, target=None: (None, None))
    out = app_mod.api_live("SPY")
    assert "bridged_price" not in out
    assert "bridge_note" not in out


# ---------------------------------------------------------- /api/tracking

REC = {
    "symbol": "^XSP",
    "created_at": "2026-12-24T12:48:29",
    "horizon": {"target_et": "2026-12-24T13:00:00-05:00",
                "label": "today's close (13:00 ET)"},
    "snapshot_at_analysis": {"spot": 742.16, "previous_close": 737.81,
                             "sigma_pct": 0.123},
    "prediction": {"point_prediction": 742.81, "direction": "up",
                   "prob_up": 0.402},
}


def _write_rec(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    (tmp_path / "^XSP_20261224_124829.json").write_text(json.dumps(REC))


def test_tracking_prefers_exact_record_match_over_shared_target(tmp_path, monkeypatch):
    from predict import analyze as analyze_mod
    _write_rec(tmp_path, monkeypatch)
    entries = [
        {"symbol": "^XSP", "target_et": REC["horizon"]["target_et"],
         "created_at": "2026-12-24T11:20:00", "marker": "stale 11:20 grade"},
        {"symbol": "^XSP", "target_et": REC["horizon"]["target_et"],
         "created_at": "2026-12-24T12:48:29", "marker": "hero grade"},
    ]
    monkeypatch.setattr(analyze_mod.scoring, "load_scorecard", lambda: entries)
    out = app_mod.api_tracking("^XSP")
    assert out["score"]["marker"] == "hero grade"


def test_tracking_falls_back_to_legacy_entry_without_created_at(tmp_path, monkeypatch):
    from predict import analyze as analyze_mod
    _write_rec(tmp_path, monkeypatch)
    entries = [{"symbol": "^XSP", "target_et": REC["horizon"]["target_et"],
                "marker": "legacy"}]
    monkeypatch.setattr(analyze_mod.scoring, "load_scorecard", lambda: entries)
    out = app_mod.api_tracking("^XSP")
    assert out["score"]["marker"] == "legacy"


def test_tracking_exposes_sigma_and_horizon_minutes(tmp_path, monkeypatch):
    from predict import analyze as analyze_mod
    _write_rec(tmp_path, monkeypatch)
    monkeypatch.setattr(analyze_mod.scoring, "load_scorecard", lambda: [])
    out = app_mod.api_tracking("^XSP")
    assert out["sigma_pct"] == 0.123
    # 12:48:29 -> 13:00:00 ET = 11.52 min
    assert out["horizon_minutes"] == pytest.approx(11.5, abs=0.1)
