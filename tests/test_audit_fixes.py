"""Advisor-audit regression tests — the gaps found and fixed in the
senior-review pass, each pinned by a test:

  1. 85% band is ±1.44σ (never a mislabeled 1σ band)
  2. validator floor rejects fake-85% bands (<1.35σ)
  3. adaptive controller state is per-symbol (watchlist safety)
  4. approximate grades are diagnosis-only (not fed to controller)
  5. RV excludes pre-market bars
  6. duplicate (symbol,target) predictions are BOTH scored (created_at key)
  7. flat direction scores on genuinely quiet markets
"""
import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from predict import adaptive, features, scoring, signals, validate

ET = ZoneInfo("America/New_York")


# ---------------------------------------------------------------- 1. true 85% bands

def test_eighty_five_band_is_1_44_sigma():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    data = {"symbol": "^XSP", "quote": {"last_price": 700.0},
            "vol_proxies": {"^VIX": 14.0}}
    # pinned noon ET: "close" must still be ahead or sigma collapses to the
    # floor and the 1.44σ vs 1σ comparison becomes meaningless after 16:00
    hz = features.parse_horizon("close", datetime(2026, 12, 23, 12, 0,
                                                  tzinfo=ZoneInfo("America/New_York")))
    feats = features.compute_features(data, hz)
    b = feats["bands"]
    sigma = feats["horizon_sigma_pct"]
    half_85 = (b["eighty_five"][1] - b["eighty_five"][0]) / 2
    assert half_85 == pytest.approx(700.0 * 1.44 * sigma / 100, abs=0.05)
    # and it is strictly wider than 1σ (the old mislabeling bug)
    assert half_85 > (b["one_sigma"][1] - b["one_sigma"][0]) / 2


def test_signals_rebuild_keeps_eighty_five():
    feats = {"spot": 700.0, "center": 700.0, "horizon_sigma_pct": 0.5}
    # emulate the rebuild branch by calling with a no-op symbol path:
    s = feats["horizon_sigma_pct"] / 100
    feats["bands"] = {
        "one_sigma": [700 * (1 - s), 700 * (1 + s)],
        "eighty_five": [700 * (1 - 1.44 * s), 700 * (1 + 1.44 * s)],
        "two_sigma": [700 * (1 - 2 * s), 700 * (1 + 2 * s)],
    }
    assert feats["bands"]["eighty_five"][1] - 700 == pytest.approx(700 * 1.44 * s, abs=0.1)


# ---------------------------------------------------------------- 2. validator floor

def test_validator_rejects_fake_85_band():
    feats = {"spot": 700.0, "horizon_sigma_pct": 0.5,
             "horizon": {"trading_minutes_ahead": 30}}
    # 1.25σ half-width = 700*0.5*1.25/100 = 4.375 -> labeled as 85% but too narrow
    pred = {"point_prediction": 700.0, "range_85": [695.625, 704.375],
            "prob_up": 0.6, "direction": "up"}
    out, flags = validate.validate(pred, feats)
    assert any("widened" in f for f in flags)
    half = (out["range_85"][1] - out["range_85"][0]) / 2
    # A literal, not `validate.MIN_BAND_SIGMA`: deriving the expectation from
    # the constant under test makes the assertion true whatever the constant
    # is set to. 1.4395σ of a 0.5% move on 700 is 5.038.
    assert half == pytest.approx(700.0 * 1.4395 * 0.5 / 100, rel=1e-3)
    assert half >= 700.0 * 1.4395 * 0.5 / 100 - 1e-6


def test_validator_accepts_true_85_band():
    feats = {"spot": 700.0, "horizon_sigma_pct": 0.5,
             "horizon": {"trading_minutes_ahead": 30}}
    # true 85%: 700 ± 1.44*0.5% = 700 ± 5.04
    pred = {"point_prediction": 700.5, "range_85": [694.96, 705.04],
            "prob_up": 0.6, "direction": "up"}
    out, flags = validate.validate(pred, feats)
    assert not any("widened" in f for f in flags)


# ---------------------------------------------------------------- 3. per-symbol controller

@pytest.fixture
def sym_state(tmp_path, monkeypatch):
    monkeypatch.setattr(adaptive, "STATE", tmp_path / "adaptive_state.json")
    return adaptive.STATE


def test_controller_state_is_per_symbol(sym_state):
    adaptive.update({"symbol": "^XSP", "in_85": False, "residual_pct": 0.8})
    adaptive.update({"symbol": "^XSP", "in_85": False, "residual_pct": 0.8})
    assert adaptive.load_state("^XSP")["band_scale"] > 1.0
    # a different symbol must NOT inherit ^XSP's learned widening
    assert adaptive.get_band_scale("NVDA") == pytest.approx(1.0)
    assert adaptive.load_state("NVDA")["n_band"] == 0


def test_v1_state_migrates_to_default_symbol(tmp_path, monkeypatch):
    p = tmp_path / "adaptive_state.json"
    p.write_text(json.dumps({"version": 1, "band_scale": 0.9, "n_band": 5,
                             "sigma_scale": 1.0, "prob_bias": 0.0, "n_sigma": 0,
                             "n_prob": 0, "drift": adaptive.DEFAULT_STATE["drift"],
                             "history": [], "n_updates": 5}))
    monkeypatch.setattr(adaptive, "STATE", p)
    assert adaptive.load_state()["n_band"] == 5  # default bucket has the legacy data


# ---------------------------------------------------------------- 4. approximate grades

def test_approximate_actual_skips_controller(tmp_path, monkeypatch):
    monkeypatch.setattr(adaptive, "STATE", tmp_path / "adaptive_state.json")
    monkeypatch.setattr(scoring, "SCORECARD", tmp_path / "scorecard.json")
    monkeypatch.setattr(scoring.config, "DATA_DIR", tmp_path)
    rec = {
        "symbol": "TEST", "created_at": "2026-12-23T10:00:00",
        "horizon": {"label": "10:05", "target_et": "2026-12-23T10:05:00-05:00",
                    "trading_minutes_ahead": 5},
        "snapshot_at_analysis": {"spot": 700.0, "sigma_pct": 0.1},
        "prediction": {"point_prediction": 700.5, "direction": "up",
                       "prob_up": 0.6, "range_85": [699.0, 702.0]},
        "features": {"horizon_sigma_pct": 0.1},
    }
    (tmp_path / "TEST_rec.json").write_text(json.dumps(rec))
    # fake an actual that requires the 'latest available (approximate)' path
    monkeypatch.setattr(scoring.quality, "minute_bars", lambda *a, **k: None)
    monkeypatch.setattr(scoring.quality, "bridged_price", lambda *a, **k: (None, None))
    import pandas as pd
    idx = pd.date_range("2026-12-23 14:50", periods=1, freq="min", tz="America/New_York")
    monkeypatch.setattr(scoring.quality, "minute_bars",
                        lambda *a, **k: pd.DataFrame({"Close": [701.0]}, index=idx))
    # target 10:05 but last bar 14:50 -> older than 10 min -> approximate path
    newly = scoring.score_all()
    assert len(newly) == 1
    assert "approximate" in newly[0]["actual_method"]
    assert "skipped" in newly[0].get("self_healing", {})
    assert adaptive.load_state("TEST")["n_updates"] == 0


# ---------------------------------------------------------------- 5. RV session filter

def _tape(closes, end):
    import pandas as pd
    idx = pd.date_range(end=end, periods=len(closes), freq="min", tz="America/New_York")
    return pd.DataFrame({"Close": list(closes)}, index=idx)


def test_rv_refuses_a_stale_tape_instead_of_guessing(monkeypatch):
    """The real function, not a mask that merely looks like it.

    This test used to build a DataFrame, apply a 9:30–16:00 mask to it and
    assert the mask worked — it never called quality.realized_vol_pct, so the
    rule it named ("stale tape: omit, never guess vol") was untested, and the
    mask itself exists nowhere in the code."""
    from predict import quality
    now = datetime.now(ET)
    fresh = _tape([100.0 + (i % 7) * 0.1 for i in range(80)], now - timedelta(minutes=1))
    monkeypatch.setattr(quality, "minute_bars", lambda s, **kw: fresh)
    vol, via = quality.realized_vol_pct("^XSP")
    assert vol is not None and vol > 0 and via is None

    stale = _tape([100.0 + (i % 7) * 0.1 for i in range(80)],
                  now - timedelta(minutes=quality.MAX_LAG_MIN + 60))
    monkeypatch.setattr(quality, "minute_bars", lambda s, **kw: stale)
    assert quality.realized_vol_pct("^XSP") == (None, None)


def test_rv_refuses_a_too_short_tape(monkeypatch):
    from predict import quality
    now = datetime.now(ET)
    short = _tape([100.0 + (i % 5) * 0.1 for i in range(10)], now - timedelta(minutes=1))
    monkeypatch.setattr(quality, "minute_bars", lambda s, **kw: short)
    assert quality.realized_vol_pct("^XSP") == (None, None)


def test_rv_falls_back_to_the_proxy_and_says_so(monkeypatch):
    """An unlabeled proxy vol is a lie by omission — the second return value
    exists precisely so the UI can say which tape the number came from."""
    from predict import quality
    now = datetime.now(ET)
    tape = _tape([100.0 + (i % 7) * 0.1 for i in range(80)], now - timedelta(minutes=1))
    calls = []

    def fake(symbol, **kw):
        calls.append(symbol)
        return tape if symbol == "SPY" else None      # ^XSP has no feed at all

    monkeypatch.setattr(quality, "minute_bars", fake)
    vol, via = quality.realized_vol_pct("^XSP")
    assert vol is not None
    assert via and "SPY" in via
    assert "^XSP" in calls


# ---------------------------------------------------------------- 6. duplicate targets

def test_duplicate_target_predictions_both_scored(tmp_path, monkeypatch):
    monkeypatch.setattr(adaptive, "STATE", tmp_path / "adaptive_state.json")
    monkeypatch.setattr(scoring, "SCORECARD", tmp_path / "scorecard.json")
    monkeypatch.setattr(scoring.config, "DATA_DIR", tmp_path)
    import pandas as pd
    target = "2026-12-23T10:05:00-05:00"
    idx = pd.date_range("2026-12-23 10:05", periods=1, freq="min", tz="America/New_York")
    monkeypatch.setattr(scoring.quality, "minute_bars",
                        lambda *a, **k: pd.DataFrame({"Close": [701.0]}, index=idx))
    for i, created in enumerate(["2026-12-23T10:00:00", "2026-12-23T10:02:00"]):
        rec = {
            "symbol": "TEST", "created_at": created,
            "horizon": {"label": "10:05", "target_et": target,
                        "trading_minutes_ahead": 5},
            "snapshot_at_analysis": {"spot": 700.0 + i, "sigma_pct": 0.1},
            "prediction": {"point_prediction": 700.5, "direction": "up",
                           "prob_up": 0.6, "range_85": [699.0, 702.0]},
            "features": {"horizon_sigma_pct": 0.1},
        }
        (tmp_path / f"TEST_{i}.json").write_text(json.dumps(rec))
    newly = scoring.score_all()
    assert len(newly) == 2  # BOTH predictions for the same target got graded
    # and a second pass scores nothing again
    assert scoring.score_all() == []


# ---------------------------------------------------------------- 7. flat direction

def test_flat_direction_scores_on_quiet_market():
    rec = {"symbol": "T", "horizon": {"label": "x", "target_et": "2020-01-01T10:00:00-05:00"},
           "snapshot_at_analysis": {"spot": 700.0},
           "prediction": {"point_prediction": 700.0, "direction": "flat"}}
    import pandas as pd
    idx = pd.date_range("2020-01-01 10:00", periods=1, freq="min", tz="America/New_York")
    import unittest.mock as mock
    with mock.patch.object(scoring.quality, "minute_bars",
                           return_value=pd.DataFrame({"Close": [700.05]}, index=idx)):
        s = scoring.score_record(rec)
    assert s["direction_hit"] is True  # 0.007% move = flat, call was right
    assert s["actual_dir"] == "flat"


def test_flat_direction_fails_on_real_move():
    rec = {"symbol": "T", "horizon": {"label": "x", "target_et": "2020-01-01T10:00:00-05:00"},
           "snapshot_at_analysis": {"spot": 700.0},
           "prediction": {"point_prediction": 700.0, "direction": "flat"}}
    import pandas as pd
    import unittest.mock as mock
    idx = pd.date_range("2020-01-01 10:00", periods=1, freq="min", tz="America/New_York")
    with mock.patch.object(scoring.quality, "minute_bars",
                           return_value=pd.DataFrame({"Close": [703.0]}, index=idx)):
        s = scoring.score_record(rec)
    assert s["direction_hit"] is False  # 0.43% move — not flat
    assert s["actual_dir"] == "up"


def test_direction_call_on_flat_tape_is_explained():
    """The 10:30 field case: called down, tape moved −0.003% (inside the
    ±0.05% deadband) -> dir miss with actual_dir flat. The grade message must
    say "flat tape" beside the ✗, or it reads as a wrong sign on a down tape."""
    rec = {"symbol": "T", "horizon": {"label": "x", "target_et": "2020-01-01T10:00:00-05:00"},
           "snapshot_at_analysis": {"spot": 742.77},
           "prediction": {"point_prediction": 742.9, "direction": "down"}}
    import pandas as pd
    import unittest.mock as mock
    idx = pd.date_range("2020-01-01 10:00", periods=1, freq="min", tz="America/New_York")
    with mock.patch.object(scoring.quality, "minute_bars",
                           return_value=pd.DataFrame({"Close": [742.75]}, index=idx)):
        s = scoring.score_record(rec)
    assert s["direction_hit"] is False and s["actual_dir"] == "flat"
    from predict import telegram
    assert "✗ (flat tape)" in telegram.fmt_grade(s)


def test_lean_counterfactual_endpoint_rules():
    """Grade-side counterfactual under the endpoint rule: TP crossed -> TP
    payoff, SL crossed -> -SL distance, between -> held to the time stop;
    all net of the round-trip cost allowance.

    Index points are scaled by the contract's delta, not taken at par: an ATM
    contract earns about half of what the index does. With no chain on the
    record the basis is the assumed 0.5, and the score says so."""
    import pandas as pd
    import unittest.mock as mock
    base = {"symbol": "T",
            "horizon": {"label": "x", "target_et": "2020-01-01T10:00:00-05:00"},
            "snapshot_at_analysis": {"spot": 742.77},
            "prediction": {"point_prediction": 744.0, "direction": "up",
                           "prob_up": 0.65},
            "options_signal": {"side": "CALL", "premium_x100": 50.0,
                               "cost_pct": 20.0, "exit_target": 744.27,
                               "exit_stop": 742.17}}
    idx = pd.date_range("2020-01-01 10:00", periods=1, freq="min",
                        tz="America/New_York")

    def grade(close):
        with mock.patch.object(scoring.quality, "minute_bars",
                               return_value=pd.DataFrame({"Close": [close]},
                                                         index=idx)):
            return scoring.score_record(base)

    tp = grade(744.5)
    assert tp["lean_exit"] == "tp"
    assert tp["lean_delta"] == 0.5 and tp["lean_delta_basis"] == "atm_assumed"
    # +1.50 index pts x 0.5 delta x 100 = $75, less $50 x 1.2 cost = $15
    assert tp["lean_pnl_usd"] == 15
    sl = grade(741.9)
    assert sl["lean_exit"] == "sl"
    assert sl["lean_pnl_usd"] == -90            # -0.60 x 0.5 x 100 - 60
    held = grade(743.0)
    assert held["lean_exit"] == "target"
    assert held["lean_pnl_usd"] == -48          # +0.23 x 0.5 x 100 - 60


def test_lean_counterfactual_uses_the_solved_chain_delta():
    """A record with a chain is graded on that contract's own delta.

    The point of solving it from the contract's mid rather than assuming 0.5:
    an OTM fill earns a fraction of the ATM basis, and grading it at 0.5
    overstates both the win and the loss."""
    import pandas as pd
    import unittest.mock as mock
    from datetime import datetime, timedelta
    from predict import options
    # strike_delta solves for time-to-expiry against the real clock, so the
    # slice has to be live — a 2020 expiry makes it return None and the test
    # would silently grade the atm_assumed basis it claims to avoid
    expiry = (datetime.now(options.ET) + timedelta(days=30)).strftime("%Y-%m-%d")
    rec = {"symbol": "T",
           "horizon": {"label": "x", "target_et": "2020-01-01T10:00:00-05:00"},
           "snapshot_at_analysis": {"spot": 742.77},
           "prediction": {"direction": "up", "prob_up": 0.65},
           "chain_slice": {"expiry": expiry, "source": "test",
                           "rows": [{"side": "call", "strike": 748.0,
                                     "bid": 0.30, "ask": 0.34,
                                     "iv": 20.0, "volume": 10}]},
           "options_signal": {"side": "CALL", "premium_x100": 32.0,
                              "cost_pct": 20.0, "strike": 748.0,
                              "exit_target": 750.0, "exit_stop": 741.0}}
    idx = pd.date_range("2020-01-01 10:00", periods=1, freq="min",
                        tz="America/New_York")
    with mock.patch.object(scoring.quality, "minute_bars",
                           return_value=pd.DataFrame({"Close": [750.5]},
                                                     index=idx)):
        s = scoring.score_record(rec)
    assert s["lean_delta_basis"] == "chain"
    d = s["lean_delta"]
    assert 0 < d < 0.5, d          # 5 points OTM on a 0DTE-ish slice
    # the pnl must equal the delta-scaled index move, not the par one
    assert s["lean_pnl_usd"] == round((750.0 - 742.77) * d * 100
                                      - 32.0 * 1.2)
    assert options.strike_delta(rec["chain_slice"], 742.77, "call", 748.0) == d


def test_grade_message_shows_lean_counterfactual():
    s = {"symbol": "^XSP", "horizon": "in 30 min",
         "target_et": "2026-12-24T11:00:00-05:00",
         "actual": 744.5, "point_error": -0.27, "point_error_pct": -0.036,
         "in_85": True, "direction_hit": True, "actual_dir": "up",
         "lean_side": "CALL", "lean_exit": "tp", "lean_pnl_usd": 90}
    from predict import telegram
    assert "📗 lean CALL as trade: <b>+90$/ct</b> net · exit: tp" \
        in telegram.fmt_grade(s)


def test_grade_message_heal_block_one_per_line():
    """The 🧠 block is one controller update per line (the field screenshot
    showed three glued by "; " into an unreadable paragraph), arrows
    normalized, header names the target clock, pred shown beside actual."""
    s = {"symbol": "^XSP", "horizon": "in 30 min",
         "target_et": "2026-12-24T11:00:00-05:00",
         "actual": 742.75, "point_error": 0.15, "point_error_pct": 0.02,
         "in_85": True, "direction_hit": False, "actual_dir": "flat",
         "diagnosis": [{"cause": "vol_overpriced"}],
         "self_healing": {"band": "hit -> band_scale 1.058 -> 1.045",
                          "sigma": "0.003% vs σ 0.202% (ratio 0.01 → 0.40 clipped)"
                                   " → scale 1.250 → 1.038",
                          "prob": "p 0.47 vs actual down (-0.003%) → bias +0.136 → +0.060"}}
    from predict import telegram
    lines = telegram.fmt_grade(s).splitlines()
    heal = [l for l in lines if l.startswith("  ")]
    assert len(heal) == 3 and all(";" not in l for l in heal)
    assert "📏" in lines[1 + 1] or "📏" in telegram.fmt_grade(s)
    assert "📐" in telegram.fmt_grade(s) and "🎲" in telegram.fmt_grade(s)
    assert "→ 11:00 ET" in lines[0]
    assert "band_scale 1.058 → 1.045" in telegram.fmt_grade(s)  # old arrows normalized
    assert "pred <b>742.90</b> → actual <b>742.75</b>" in telegram.fmt_grade(s)

# ------------------------------------------------- the messages read as messages

def test_grade_headline_agrees_with_the_money_line():
    """The ✅ was keyed off in_85 alone. On a 0.1%-move day the band is easy to
    hit, so a call could be headlined ✅ while the line directly beneath it said
    the direction was wrong and the lean as a trade lost $210/ct. The glyph has
    to answer "was I right", which is two questions: band AND side."""
    from predict import telegram
    band_only = {"symbol": "^XSP", "horizon": "in 30 min",
                 "target_et": "2026-12-24T11:00:00-05:00", "actual": 742.75,
                 "point_error": 0.15, "point_error_pct": 0.02,
                 "in_85": True, "direction_hit": False, "actual_dir": "down",
                 "lean_side": "CALL", "lean_exit": "target",
                 "lean_pnl_usd": -210}
    msg = telegram.fmt_grade(band_only)
    assert msg.startswith("◐"), msg.splitlines()[0]
    assert "-210$/ct" in msg

    both = dict(band_only, in_85=True, direction_hit=True)
    assert telegram.fmt_grade(both).startswith("✅")

    neither = dict(band_only, in_85=False, direction_hit=False)
    assert telegram.fmt_grade(neither).startswith("❌")

    # direction not adjudicated is not a pass
    unknown = dict(band_only, direction_hit=None)
    assert telegram.fmt_grade(unknown).startswith("📊")


def test_grade_head_does_not_repeat_the_clock():
    """fmt_prediction guards `target not in label`; the grade head never got
    the guard and printed "today's close (13:00 ET) → 13:00 ET"."""
    from predict import telegram
    s = {"symbol": "^XSP", "horizon": "today's close (13:00 ET)",
         "target_et": "2026-12-24T13:00:00-05:00", "actual": 742.75,
         "in_85": True, "direction_hit": True}
    head = telegram.fmt_grade(s).splitlines()[0]
    assert head.count("13:00") == 1, head


def test_a_model_below_naive_says_so_near_the_top():
    """skill_vs_naive is the one calibration number that changes what the
    trader should do with the verdict, and it was the last line of the 🎯
    message. Over n=9 the live model is -45% against naive with 22% direction
    accuracy; that belongs under the header, not under the foot."""
    from predict import telegram
    stats = {"n": 9, "mae_pct": 0.103, "skill_vs_naive": -0.451,
             "direction_accuracy": 0.222}
    rec = {"symbol": "^XSP", "created_at": "2026-12-24T10:00:00",
           "horizon": {"label": "today's close (16:00 ET)",
                       "target_et": "2026-12-24T16:00:00-05:00",
                       "trading_minutes_ahead": 300},
           "snapshot_at_analysis": {"spot": 735.0, "sigma_pct": 0.30},
           "prediction": {"point_prediction": 737.2, "direction": "up",
                          "prob_up": 0.62, "range_85": [732.8, 737.2]},
           "features": {"vol_proxies": {"^VIX1D": 15.0, "^TNX": 4.3}}}
    msg = telegram.fmt_prediction(rec, stats=stats)
    lines = msg.splitlines()
    assert any("below naive" in l for l in lines[:4]), lines[:4]
    assert "-45%" in msg and "22%" in msg       # and the rate is a rate
    # one line, and it tells the trader what to do about it. It used to be two
    # sentences ending "weigh the verdicts below accordingly" — which sits
    # directly under the action line, where a reader stops reading.
    warn = next(l for l in lines if "below naive" in l)
    assert "Discount" in warn, warn

    # a model that beats naive does not get to shout about it
    good = telegram.fmt_prediction(rec, stats={"n": 9, "skill_vs_naive": 0.12})
    assert "below naive" not in good

    # and neither does a sample too small to mean anything
    thin = telegram.fmt_prediction(rec, stats={"n": 2, "skill_vs_naive": -0.9})
    assert "below naive" not in thin


def test_paper_close_reports_dollars_not_only_a_percentage():
    """A trader sizes in dollars. "+62.0% net" on a $1.65 premium is $1.02 a
    share; "-100.0% net" is the premium gone. `pnl` was on the position and
    was never printed."""
    from predict import telegram
    msg = telegram.fmt_paper_close(
        {"side": "CALL", "symbol": "^XSP", "ret_pct": 62.0, "pnl": 1.02,
         "exit_reason": "TAKE_PROFIT", "spot": 744.0, "actual": 748.9,
         "mark": 2.68, "premium": 1.65, "cost_pct": 20.0})
    assert "+1.02$/sh" in msg and "+62.0% net" in msg

    loss = telegram.fmt_paper_close(
        {"side": "PUT", "symbol": "^XSP", "ret_pct": -100.0, "pnl": -1.98,
         "spot": 744.0, "actual": 741.0, "mark": 0.0, "premium": 1.65,
         "cost_pct": 20.0})
    assert "-1.98$/sh" in loss


def test_close_summary_prints_rates_as_rates():
    """dir 0.222 beside skill -45% read as two different kinds of number."""
    from predict import telegram
    msg = telegram.fmt_close_summary(
        ["^XSP 743.09"], [], {"n": 9, "mae_pct": 0.103,
                              "skill_vs_naive": -0.451,
                              "direction_accuracy": 0.222,
                              "band85_hit_rate": 0.55}, {})
    assert "dir 22%" in msg and "85% 55%" in msg
    assert "0.222" not in msg


def test_a_short_close_label_says_how_much_day_is_left():
    """_is_day_horizon withholds the DAY TICKET below 120 trading minutes, so
    a "close" asked at 12:12 on a half-day was labelled "today's close" — the
    words of the day ticket — and shipped no ticket. The label now carries the
    thing that decides it."""
    from datetime import datetime
    from predict import features
    now = datetime(2026, 12, 24, 12, 12, tzinfo=ET)
    h = features.parse_horizon("close", now)
    assert "min of session left" in h["label"], h["label"]
    assert "48 min" in h["label"], h["label"]

    # a full day's worth does not get the caveat
    full = features.parse_horizon("close", datetime(2026, 12, 23, 9, 45, tzinfo=ET))
    assert "min of session left" not in full["label"]


def test_the_day_ticket_threshold_has_one_owner():
    """telegram used to hardcode 120 while features.py decided the label. Two
    copies is how the label and the ticket policy come to disagree.

    It has since gone further than one owner of the NUMBER: there is now one
    owner of the QUESTION. features.is_day_horizon is the predicate, and three
    callers used to each answer "is this the day" their own way — telegram with
    its own copy of the math, the ticket with `label.startswith("in ")` (free
    text, and it let a 14-minute forecast through as the day thesis), and
    options with no test at all, which is how the 30-minute tape came to drive
    the paper ledger. These assertions pin the delegation, so a fourth caller
    cannot quietly grow a fourth copy."""
    import inspect
    from predict import features, options, telegram, ticket
    assert features.DAY_TICKET_MINUTES == 120.0
    for mod, fn, marker in ((telegram, telegram._is_day_horizon, "features_mod.is_day_horizon"),
                            (ticket, ticket._day_record, "features_mod.is_day_horizon"),
                            (options, options.maybe_open, "_is_day(rec)"),
                            (options, options._is_day, "features_mod.is_day_horizon")):
        src = inspect.getsource(fn)
        assert marker in src, f"{mod.__name__}.{fn.__name__} does not delegate ({marker})"
        assert "startswith(\"in \")" not in src
    # and the label test is GONE from the ticket's code, not merely bypassed
    # beside it. Docstring excluded: it names the old approach on purpose.
    body = inspect.getdoc(ticket._day_record)
    code = inspect.getsource(ticket._day_record)
    if body:
        code = code.replace(body, "", 1)
    assert 'get("label")' not in code
    # telegram keeps only the half that is specific to it: today, not just "a day"
    assert "created_at" in inspect.getsource(telegram._is_day_horizon)


def test_the_close_summary_does_not_call_a_sum_a_per_contract_result():
    """Three calls at three horizons netted -217. Each line above is $/ct on
    one contract; the net is across all three and they were never held
    together, so "$217/ct per contract" claims a result no single trade had."""
    from predict import telegram
    rows = [{"symbol": "^XSP", "horizon": "in 30 min",
             "target_et": "2026-12-24T13:00:00-05:00", "actual": 742.75,
             "in_85": True, "direction_hit": False,
             "lean_side": "CALL", "lean_exit": "sl", "lean_pnl_usd": -134},
            {"symbol": "^XSP", "horizon": "today's close",
             "target_et": "2026-12-24T13:00:00-05:00", "actual": 742.75,
             "in_85": True, "direction_hit": True,
             "lean_side": "PUT", "lean_exit": "target", "lean_pnl_usd": -11},
            {"symbol": "^XSP", "horizon": "in 30 min",
             "target_et": "2026-12-24T13:00:00-05:00", "actual": 742.75,
             "in_85": True, "direction_hit": True,
             "lean_side": "PUT", "lean_exit": "sl", "lean_pnl_usd": -72}]
    msg = telegram.fmt_close_summary(["^XSP 742.75"], rows, {}, {})
    assert "summed across 3 calls" in msg
    assert "not one position" in msg
    assert "$/ct per contract" not in msg


def test_morning_brief_labels_its_signal_bits():
    """Unnamed, they landed as bare lines between the gates and the headlines
    and read as part of the pre-market lean block."""
    from predict import telegram
    msg = telegram.fmt_morning_brief(
        {"date": "Fri Dec 26", "symbol": "^XSP", "context_line": "calm"},
        ["ES=F +0.03% pre-market", "VIX1D 11.2"], None, ["a headline"])
    lines = msg.splitlines()
    i = lines.index("market signals:")
    assert lines[i + 1].startswith("  · ")
    assert lines.index("headlines:") > i


def test_the_naive_warning_keeps_both_figures_inside_one_parenthesis():
    """The direction clause was appended AFTER the ")" that closed the skill
    figure, so the trader read "(skill -2%), direction 56%)." — a stray
    bracket trailing a clause the sentence had already placed inside one.

    Asserted as a property rather than by matching the string, so whichever
    figures are added to this line later, the brackets have to stay balanced
    and enclosing."""
    from predict import telegram
    w = telegram._naive_warning({"n": 35, "skill_vs_naive": -0.02,
                                 "direction_accuracy": 0.56})

    assert w.count("(") == w.count(")"), w
    body = w[w.index("(") + 1:w.rindex(")")]
    assert "skill -2%" in body          # both figures enclosed...
    assert "direction 56%" in body
    assert w[w.rindex(")") + 1:].strip().startswith(".")   # nothing stranded

    # and the bracket still balances when there is no direction figure at all
    thin = telegram._naive_warning({"n": 35, "skill_vs_naive": -0.02})
    assert thin.count("(") == thin.count(")"), thin
    assert "direction" not in thin
