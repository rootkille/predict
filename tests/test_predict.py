"""Unit tests for the deterministic layers — vol math, horizon parsing, validation.

These anchor the values we verified by hand on Dec 23: VIX1D 9.59 scaled to a
14-min horizon must give sigma ~0.1145%, and to ~225 min must give ~0.4589%.
"""
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from predict import features, quality, validate

ET = ZoneInfo("America/New_York")


# ---------------------------------------------------------------- horizon parsing

def test_horizon_clock_time():
    now = datetime(2026, 12, 23, 11, 51, tzinfo=ET)
    h = features.parse_horizon("12:30", now)
    assert "T12:30" in h["target_et"]
    # 11:51 -> 12:30 = 39 wall-clock minutes, all within session
    assert abs(h["trading_minutes_ahead"] - 39) < 0.5


def test_horizon_clock_time_past_rolls_to_next_day():
    now = datetime(2026, 12, 23, 16, 30, tzinfo=ET)
    h = features.parse_horizon("12:30", now)
    # Target must be in the future. Parse, don't compare strings: target_et
    # carries a UTC offset and now.isoformat() carries a different one, so a
    # lexicographic compare is right only while both offsets happen to match.
    from datetime import datetime as _dt
    assert _dt.fromisoformat(h["target_et"]) > now


def test_horizon_close():
    now = datetime(2026, 12, 23, 12, 14, tzinfo=ET)
    h = features.parse_horizon("close", now)
    assert "16:00" in h["target_et"]
    # 12:14 -> 16:00 = 226 trading minutes
    assert abs(h["trading_minutes_ahead"] - 226) < 1


def test_horizon_relative_clamps_to_close():
    # 15:33 + 30m would land at 16:03 (after the close) -> clamp to 16:00
    now = datetime(2026, 12, 23, 15, 33, tzinfo=ET)
    h = features.parse_horizon("30m", now)
    assert "T16:00" in h["target_et"]
    assert "clamped" in h["label"]
    # 15:00 + 30m = 15:30, inside the session -> untouched
    now2 = datetime(2026, 12, 23, 15, 0, tzinfo=ET)
    h2 = features.parse_horizon("30m", now2)
    assert "T15:30" in h2["target_et"] and "clamped" not in h2["label"]
    # After the close there is no tape left to measure against. The old
    # behaviour kept the wall-clock target (17:00, ZERO trading minutes ahead),
    # which made the horizon sigma round to nothing and the record come out
    # with no bands at all. It now rolls to the next opening bell.
    now3 = datetime(2026, 12, 23, 16, 30, tzinfo=ET)
    h3 = features.parse_horizon("30m", now3)
    assert "T10:00" in h3["target_et"]          # next session, 09:30 + 30m
    assert h3["trading_minutes_ahead"] == 30.0
    assert "next session" in h3["label"]


def test_horizon_on_a_holiday_is_not_degenerate():
    """2026-12-25 is a full closure. "30m" asked then used to land 30 minutes
    later on the holiday with 0 trading minutes ahead — a horizon with no
    length, so no bands."""
    hol = datetime(2026, 12, 25, 10, 0, tzinfo=ET)
    h = features.parse_horizon("30m", hol)
    assert h["trading_minutes_ahead"] == 30.0
    assert "2026-12-28" in h["target_et"]       # the next trading day


def test_horizon_before_the_open_counts_from_the_bell():
    now = datetime(2026, 12, 28, 7, 15, tzinfo=ET)
    h = features.parse_horizon("30m", now)
    assert "T10:00" in h["target_et"]           # 09:30 + 30m, not 07:45
    assert h["trading_minutes_ahead"] == 30.0


def test_unrecognized_horizon_raises_instead_of_defaulting():
    """'banana' used to fall through to "close in 1 d" — a confident
    prediction for a question nobody asked."""
    import pytest
    now = datetime(2026, 12, 28, 10, 0, tzinfo=ET)
    for bad in ("banana", "clos", "x1", "soon", "30"):
        with pytest.raises(ValueError):
            features.parse_horizon(bad, now)


def test_trading_minutes_skip_weekend():
    start = features._trading_minutes_between
    fri = datetime(2026, 12, 18, 15, 0, tzinfo=ET)  # Friday 15:00
    mon = datetime(2026, 12, 21, 10, 0, tzinfo=ET)  # Monday 10:00
    # Fri 15:00-16:00 = 60 min + Mon 9:30-10:00 = 30 min => 90
    assert abs(start(fri, mon) - 90) < 0.5


def test_trading_minutes_holiday_and_half_day():
    start = features._trading_minutes_between
    # Dec 24 2026 is a HALF day (13:00 close); Dec 25 is a full closure
    thu = datetime(2026, 12, 24, 12, 0, tzinfo=ET)
    mon = datetime(2026, 12, 28, 10, 0, tzinfo=ET)
    # Thu 12:00-13:00 = 60 min + Fri holiday (0) + weekend (0) + Mon 30 => 90
    assert abs(start(thu, mon) - 90) < 0.5


def test_tomorrow_close_is_half_day_aware():
    # from Wed Dec 23 evening, "tomorrow close" = Thu Dec 24 13:00 ET
    now = datetime(2026, 12, 23, 19, 0, tzinfo=ET)
    h = features.parse_horizon("tomorrow close", now)
    assert h["target_et"].startswith("2026-12-24T13:00")


def test_trading_day_targets_skip_christmas():
    # "2d" from Dec 23: Dec 24 (half day) then Dec 25 is a holiday -> Dec 28
    now = datetime(2026, 12, 23, 19, 0, tzinfo=ET)
    h = features.parse_horizon("2d", now)
    assert h["target_et"].startswith("2026-12-28T16:00")


def test_close_asked_minutes_before_the_bell_rolls_to_the_next_session():
    """"close" at 15:59 named a horizon one trading minute long: sigma rounds
    to nothing, the corridor is ±0.0 pts, and the model still writes a thesis
    for it. Anything shorter than the smallest move worth pricing has to roll
    to the next session's bell instead."""
    now = datetime(2026, 12, 23, 15, 59, tzinfo=ET)
    h = features.parse_horizon("close", now)
    assert h["trading_minutes_ahead"] >= features.MIN_TRADEABLE_MINUTES
    assert not h["target_et"].startswith("2026-12-23")
    assert "12-24" in h["label"]          # and it says so: Thu, half-day bell


def test_close_with_a_tradeable_stretch_left_is_left_alone():
    """The floor is a floor, not a rule that the day horizon is always a full
    session: 20 minutes out is a short but real forecast and must stay today."""
    now = datetime(2026, 12, 23, 15, 40, tzinfo=ET)
    h = features.parse_horizon("close", now)
    assert h["target_et"].startswith("2026-12-23T16:00")
    assert h["trading_minutes_ahead"] == 20.0
    assert h["label"].startswith("today's close")


def test_the_tradeable_floor_matches_the_option_cost_floor():
    """MIN_TRADEABLE_MINUTES is not an arbitrary number: it is where a ~12%
    annualized vol produces options.py's min_move_pct of 0.15%. If the two
    drift apart the horizon floor stops meaning "worth pricing"."""
    from predict import options
    vol = 12.0  # annualized %, the level XSP traded at through Dec 2026
    per_year = options.MINUTES_PER_SESSION * options.SESSIONS_PER_YEAR
    t = features.MIN_TRADEABLE_MINUTES
    sigma_pct = vol * ((t / per_year) ** 0.5)
    assert sigma_pct == pytest.approx(
        options.DEFAULT_CONFIG["min_move_pct"], abs=0.02)


def test_relative_clamp_uses_half_day_close():
    # on Dec 24 the 13:00 bell ends the session: a 12:45 "30m" clamps to 13:00
    now = datetime(2026, 12, 24, 12, 45, tzinfo=ET)
    h = features.parse_horizon("30m", now)
    assert h["target_et"].startswith("2026-12-24T13:00")
    assert "clamped" in h["label"]


def test_trading_minutes_one_week():
    now = datetime(2026, 12, 23, 12, 15, tzinfo=ET)
    h = features.parse_horizon("1w", now)
    # 5 trading days ahead, skipping the Dec 25 holiday and the Dec 24
    # half-day: today ~225 + 210 (half) + 4 full days = 1995 min = 5.115d
    assert 5.0 < h["trading_days_ahead"] < 5.3


# ------------------------------------------------- is this the DAY, or a slot?

def _hz(target, tmin, label="x"):
    return {"symbol": "^XSP", "created_at": "2026-12-23T11:00:00",
            "horizon": {"label": label, "target_et": target,
                        "trading_minutes_ahead": tmin}}


def test_a_full_session_close_is_a_day_call():
    """2026-12-23 is a full day; the bell is 16:00 and 300 minutes are ahead."""
    assert features.is_day_horizon(_hz("2026-12-23T16:00:00", 300)) is True
    # a naive target is read as ET, not rejected: the records on disk are naive
    assert features.is_day_horizon(_hz("2026-12-23T16:00:00-05:00", 300)) is True


def test_a_slot_is_not_a_day_call_even_aimed_at_the_bell():
    """A 30-minute slot fired at 15:33 is clamped to the same 16:00 bell, so the
    bell alone cannot be the test — the record has to SPAN the session."""
    assert features.is_day_horizon(
        _hz("2026-12-23T15:30:00", 30, "in 30 min")) is False
    assert features.is_day_horizon(
        _hz("2026-12-23T16:00:00", 27, "in 30 min (clamped to 16:00 close)")) \
        is False


def test_a_close_asked_with_minutes_left_is_not_a_day_call():
    """The case that reached the ledger. 2026-12-24 at 12:48 had 14 trading
    minutes to the 13:00 half-day bell, the label read "today's close", and that
    14-minute forecast became THE day thesis for the trade ticket."""
    assert features.is_day_horizon(
        _hz("2026-12-24T13:00:00-05:00", 14.1, "today's close (13:00 ET)")) \
        is False
    # exactly at the threshold is a day call; just under is not
    assert features.is_day_horizon(
        _hz("2026-12-24T13:00:00-05:00", 120.0)) is True
    assert features.is_day_horizon(
        _hz("2026-12-24T13:00:00-05:00", 119.9)) is False


def test_a_target_that_is_not_the_bell_is_not_a_day_call():
    """Not "close-ish", not "long". A 15:30 target two hours before the bell is
    a slot call however much session is behind it."""
    assert features.is_day_horizon(_hz("2026-12-23T15:30:00", 300)) is False
    assert features.is_day_horizon(_hz("2026-12-23T12:00:00", 300)) is False


def test_a_holiday_bell_is_not_a_day_call():
    """Dec 25 2026 is a market holiday. Nothing trades on it, so nothing aimed
    at its bell is a session the system will act on."""
    assert features.is_day_horizon(_hz("2026-12-25T16:00:00", 390)) is False


def test_a_missing_or_unreadable_horizon_is_never_a_day_call():
    """The predicate is the trading gate's only guard, so it must fail CLOSED:
    a record it cannot read is a record that does not trade."""
    for bad in ({}, {"horizon": {}}, {"horizon": {"target_et": None}},
                {"horizon": {"target_et": "not a date", "trading_minutes_ahead": 300}},
                _hz("2026-12-23T16:00:00", None),
                _hz("2026-12-23T16:00:00", "abc")):
        assert features.is_day_horizon(bad) is False, bad


def test_the_predicate_does_not_ask_when_the_record_was_created():
    """An evening run aiming at the next session's bell is a day call for THAT
    session — ticket.session_of resolves to it after the close. Telegram adds
    the created-date test on top for its own "today's ticket" purpose; putting it
    in here would make the trading gate reject the records it exists to trade."""
    rec = _hz("2026-12-28T16:00:00-05:00", 390)
    rec["created_at"] = "2026-12-24T17:30:00"       # the evening before
    assert features.is_day_horizon(rec) is True


# ---------------------------------------------------------------- vol math (hand-verified anchors)

def _mk_feats(vix1d=None, atm_iv=None, spot=733.0, prev=731.59, symbol=None):
    return {
        "symbol": symbol or ("^XSP" if vix1d else "NVDA"),
        "quote": {"last_price": spot, "previous_close": prev,
                  "day_high": spot + 2, "day_low": spot - 2,
                  "recent_closes_1mo": []},
        "vol_proxies": {"^VIX1D": vix1d, "^VIX": 16.4, "^VVIX": 85.0, "^TNX": 5.04},
        "atm_iv_pct": atm_iv,
    }


def test_sigma_vix1d_14min_matches_hand_calc():
    """Dec-23 verified: VIX1D 9.59, 14 trading min -> uniform sigma 0.1145%.
    The verdict layer now scales it by the intraday U-factor: 12:16-12:30 is
    midday drift, colder than uniform, so the honest sigma is LOWER."""
    now = datetime(2026, 12, 23, 12, 16, tzinfo=ET)
    h = features.parse_horizon("12:30", now)
    feats = features.compute_features(_mk_feats(vix1d=9.59), h)
    from predict import session
    f = session.intraday_factor(now, datetime(2026, 12, 23, 12, 30, tzinfo=ET))
    assert f < 1.0  # midday window: colder than the uniform assumption
    assert feats["horizon_sigma_pct"] == pytest.approx(0.1145 * f, abs=0.002)


def test_sigma_vix1d_close_matches_hand_calc():
    """Dec-23 verified: VIX1D 9.59, ~225 trading min -> sigma ~0.459%."""
    now = datetime(2026, 12, 23, 12, 15, tzinfo=ET)
    h = features.parse_horizon("close", now)
    feats = features.compute_features(_mk_feats(vix1d=9.59), h)
    assert feats["horizon_sigma_pct"] == pytest.approx(0.459, abs=0.01)


def test_stock_uses_atm_iv_not_vix1d():
    now = datetime(2026, 12, 23, 12, 0, tzinfo=ET)
    h = features.parse_horizon("close", now)
    feats = features.compute_features(
        _mk_feats(vix1d=9.59, atm_iv=45.0, spot=200.0, symbol="NVDA"), h)
    assert feats["vol_source"].startswith("ATM")
    # 45% annual over 240/390 of a day: 45 * sqrt((240/390)/252) ~ 2.22%
    assert feats["horizon_sigma_pct"] == pytest.approx(2.22, abs=0.15)


def test_bands_are_sigma_around_spot():
    now = datetime(2026, 12, 23, 12, 0, tzinfo=ET)
    h = features.parse_horizon("close", now)
    feats = features.compute_features(_mk_feats(vix1d=16.0, spot=700.0), h)
    sigma = feats["horizon_sigma_pct"] / 100
    lo1, hi1 = feats["bands"]["one_sigma"]
    assert lo1 == pytest.approx(700 * (1 - sigma), abs=0.05)
    assert hi1 == pytest.approx(700 * (1 + sigma), abs=0.05)


# ---------------------------------------------------------------- source reconciliation

def test_reconcile_prefers_fast_info_on_disagreement():
    """Dec-23 bug: missing Dec-22 daily bar made history[-2] two days stale
    (734.92 = Dec 21 close). fast_info (731.59) is the official prior close."""
    chosen, warnings = quality.reconcile_prev_close(
        "^XSP", 731.59, [730.13, 734.92, 733.55])
    assert chosen == 731.59
    assert any("disagreement" in w for w in warnings)


def test_reconcile_agreement_no_warning():
    chosen, warnings = quality.reconcile_prev_close("^XSP", 731.59, [731.59, 731.59])
    assert chosen == 731.59
    assert warnings == []


def test_reconcile_fast_info_only():
    chosen, warnings = quality.reconcile_prev_close("^XSP", 731.59, [])
    assert chosen == 731.59


# ---------------------------------------------------------------- validator

def _feats_for_validate(sigma=0.46, spot=733.0, tmin=226):
    return {"spot": spot, "horizon_sigma_pct": sigma,
            "horizon": {"trading_minutes_ahead": tmin}}


def test_validator_clamps_overconfident_prob_short_horizon():
    pred = {"point_prediction": 733.6, "direction": "up", "prob_up": 0.95,
            "range_85": [730.0, 735.9], "max_range": [726.5, 738.2]}
    out, flags = validate.validate(pred, _feats_for_validate(tmin=14))
    assert out["prob_up"] <= 0.85
    assert any("overconfidence" in f for f in flags)


def test_validator_allows_moderate_prob_long_horizon():
    pred = {"point_prediction": 736.0, "direction": "up", "prob_up": 0.62,
            "range_85": [724.0, 743.0], "max_range": [715.0, 750.0]}
    out, flags = validate.validate(pred, _feats_for_validate(tmin=2000))
    assert out["prob_up"] == 0.62  # untouched
    assert not any("prob_up" in f for f in flags)


def test_validator_widens_too_narrow_85_band():
    # band of +/-0.3 sigma is arithmetically impossible for 85%
    pred = {"point_prediction": 733.0, "direction": "up", "prob_up": 0.6,
            "range_85": [732.4, 733.6], "max_range": [730.0, 736.0]}
    out, flags = validate.validate(pred, _feats_for_validate(sigma=0.46, spot=733.0))
    lo, hi = out["range_85"]
    width_sigma = ((hi - lo) / 2) / 733.0 * 100 / 0.46
    assert width_sigma >= 1.2 - 1e-6
    assert any("widened" in f for f in flags)


def test_validator_keeps_sane_band():
    # half-width 5.0 pts on 733 with sigma 0.46% = 1.48σ — a proper 85% band
    pred = {"point_prediction": 733.6, "direction": "up", "prob_up": 0.62,
            "range_85": [728.0, 738.0], "max_range": [724.0, 742.0]}
    out, flags = validate.validate(pred, _feats_for_validate())
    assert out["range_85"] == [728.0, 738.0]  # untouched
    assert not any("widened" in f for f in flags)


def test_validator_clamps_point_outside_range():
    pred = {"point_prediction": 740.0, "direction": "up", "prob_up": 0.6,
            "range_85": [728.0, 738.0], "max_range": [724.0, 742.0]}
    out, flags = validate.validate(pred, _feats_for_validate())
    assert out["point_prediction"] <= 738.0
    assert any("outside its own range_85" in f for f in flags)


def test_validator_fixes_inverted_range():
    pred = {"point_prediction": 733.0, "direction": "up", "prob_up": 0.6,
            "range_85": [735.9, 730.0], "max_range": [726.5, 738.2]}
    out, flags = validate.validate(pred, _feats_for_validate())
    assert out["range_85"][0] < out["range_85"][1]


def test_validator_direction_consistency():
    pred = {"point_prediction": 731.0, "direction": "up", "prob_up": 0.6,
            "range_85": [729.0, 737.0], "max_range": [726.0, 740.0]}
    out, flags = validate.validate(pred, _feats_for_validate(spot=733.0))
    assert out["direction"] == "down"  # point below spot
    assert any("inconsistent" in f for f in flags)


def test_validator_handles_none():
    out, flags = validate.validate(None, _feats_for_validate())
    assert out is None
    assert flags


def test_validator_nan_sweep():
    pred = {"point_prediction": float("nan"), "direction": "up", "prob_up": 0.6,
            "range_85": [730.0, 735.9], "max_range": [726.5, 738.2]}
    out, flags = validate.validate(pred, _feats_for_validate())
    assert "point_prediction" not in out
    assert any("NaN" in f for f in flags)


def test_trend_windows_and_direction(monkeypatch):
    """Cumulative stats hide improvement; the trend compares the last 8
    graded vs the 8 before on Brier + direction."""
    from predict import scoring
    base = {"direction_hit": True, "in_85": True, "brier": 0.20,
            "point_error_pct": 0.3, "naive_error_pct": 0.4}
    good = dict(base, brier=0.10, direction_hit=True)
    monkeypatch.setattr(scoring, "load_scorecard",
                        lambda: [dict(base) for _ in range(8)] + [dict(good) for _ in range(8)])
    t = scoring.calibration_stats()["trend"]
    assert t["recent"]["brier"] == 0.10 and t["prior"]["brier"] == 0.20
    assert t["direction"] == "improving"

    # reversing the order flips the verdict
    monkeypatch.setattr(scoring, "load_scorecard",
                        lambda: [dict(good) for _ in range(8)] + [dict(base) for _ in range(8)])
    t2 = scoring.calibration_stats()["trend"]
    assert t2["direction"] == "degrading"

    # only one window filled: building, no verdict yet
    monkeypatch.setattr(scoring, "load_scorecard", lambda: [dict(base) for _ in range(5)])
    t3 = scoring.calibration_stats()["trend"]
    assert t3["recent"]["n"] == 5 and t3["prior"] is None and t3["direction"] is None
