"""The prompt is told how THIN the track record is, not just how good it looks.

calibration_stats() is injected into the LLM prompt. On 2026-12-28 it reported
direction accuracy 0.61 over 29 scored predictions — and 16 of those grades had
targets on ONE trending day (2026-12-23, +0.83%) where every call said up and
was right. The line the model read was "direction accuracy: 0.61", with nothing
to say the sample was three days wide.

A rate measured over two trending days cannot separate skill from a day that
happened to trend, and no number of intraday calls changes that. The spread
therefore travels beside the rate, and a short spread raises a hint that
qualifies every other hint rather than competing with them.
"""
from __future__ import annotations

import pytest

from predict import analyze as analyze_mod
from predict import scoring

# real sessions only: a weekend target is not graded
SESSIONS = ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04",
            "2026-12-07", "2026-12-08"]
FIXED_FEATS = {"spot": 740.0, "sigma_pct": 0.5, "atr_pct": 0.4}


def entry(day, *, dirn="up", hit=True, method="direct feed"):
    return {"symbol": "^XSP", "target_et": f"{day}T12:00:00-05:00",
            "actual_method": method, "direction_hit": hit,
            "actual_dir": dirn, "point_error_pct": 0.2,
            "naive_error_pct": 0.2, "brier": 0.1, "in_85": True,
            "in_max": True, "point_hit": True}


def stats_for(days, monkeypatch, per_day=3, **kw):
    """A scorecard spanning `days` distinct market days, `per_day` grades each.

    The default of three exists because calibration_stats returns a bare
    {n, note} below min_samples, and a one-day sample would otherwise never
    reach the hints these tests are about.
    """
    entries = [entry(d, **kw) for d in days for _ in range(per_day)]
    monkeypatch.setattr(scoring, "load_scorecard", lambda: entries)
    return scoring.calibration_stats()


# ------------------------------------------------------ the spread is computed


def test_the_day_spread_counts_distinct_market_days(monkeypatch):
    # 16 intraday calls across 3 days: n is 16 but the sample is 3 days wide,
    # which is the whole point — the rate is not 16 independent observations
    days = ["2026-12-23"] * 14 + ["2026-12-24", "2026-12-28"]
    s = stats_for(days, monkeypatch, per_day=1)
    assert s["n"] == 16
    assert s["days"] == 3


def test_the_same_day_repeated_once_is_one_day_not_many(monkeypatch):
    s = stats_for(["2026-12-23"] * 6, monkeypatch, per_day=1)
    assert s["n"] == 6
    assert s["days"] == 1


def test_an_entry_with_no_target_day_is_counted_but_not_spread(monkeypatch):
    entries = [entry("2026-12-23")] * 3
    entries.append({"symbol": "^XSP", "actual_method": "direct feed",
                    "direction_hit": True, "point_error_pct": 0.2,
                    "naive_error_pct": 0.2, "brier": 0.1})
    monkeypatch.setattr(scoring, "load_scorecard", lambda: entries)
    s = scoring.calibration_stats()
    assert s["n"] == 4          # the untimed entry is still a grade
    assert s["days"] == 1       # but contributes no day


# --------------------------------------------------- a thin spread says so


def test_a_short_spread_raises_a_hint_that_names_the_days(monkeypatch):
    s = stats_for(["2026-12-23", "2026-12-24"], monkeypatch)
    thin = [h for h in s["correction_hints"] if "market day" in h]
    assert len(thin) == 1
    assert "2" in thin[0]
    assert "2026-12-23" in thin[0] and "2026-12-24" in thin[0]


def test_the_thin_hint_comes_before_the_ones_it_qualifies(monkeypatch):
    """Order matters: a hint that says "the sample is thin" is useless listed
    after "your signal is real, keep current methodology". Every other hint
    assumes the rate is established."""
    s = stats_for(["2026-12-23"], monkeypatch, hit=False)
    hints = s["correction_hints"]
    assert hints, "expected at least the thin-sample hint"
    assert "market day" in hints[0]


def test_a_wide_spread_raises_no_thin_hint(monkeypatch):
    days = SESSIONS[:scoring.THIN_SAMPLE_DAYS]
    s = stats_for(days, monkeypatch)
    assert s["days"] == scoring.THIN_SAMPLE_DAYS
    assert not [h for h in s["correction_hints"] if "market day" in h]


def test_a_good_rate_on_a_thin_sample_is_still_flagged(monkeypatch):
    """The regression this whole change exists for. 0.61 direction accuracy on
    three days is not "signal is real" — and the coin-flip hint does not fire
    on it, so without the spread nothing would have said so."""
    s = stats_for(["2026-12-23", "2026-12-24", "2026-12-28"], monkeypatch)
    assert s["direction_accuracy"] == 1.0
    assert [h for h in s["correction_hints"] if "market day" in h]


# ------------------------------------------------------- and it reaches the model


def brief(calib):
    return analyze_mod.build_briefing("^XSP", {"news": []}, FIXED_FEATS,
                                      calib=calib)


def test_the_prompt_shows_the_day_spread_beside_the_rates(monkeypatch):
    s = stats_for(["2026-12-23", "2026-12-24", "2026-12-28"], monkeypatch)
    p = brief(s)
    assert "over 3 market day(s)" in p
    # beside BOTH the count and the rate it qualifies, not only once
    assert p.count("over 3 market day(s)") == 2


def test_the_prompt_carries_the_thin_hint(monkeypatch):
    s = stats_for(["2026-12-23"], monkeypatch)
    p = brief(s)
    assert "CORRECTION REQUIRED" in p
    assert "market day" in p


def test_the_prompt_names_no_spread_when_there_is_none(monkeypatch):
    """An entry with no target day yields days=0 — the prompt must not print
    "over 0 market day(s)" as though the sample were empty."""
    monkeypatch.setattr(scoring, "load_scorecard", lambda: [
        {"symbol": "^XSP", "actual_method": "direct feed",
         "direction_hit": True, "point_error_pct": 0.2,
         "naive_error_pct": 0.2, "brier": 0.1} for _ in range(3)])
    p = brief(scoring.calibration_stats())
    assert "market day" not in p
    assert "scored predictions: 3 |" in p


def test_a_wide_spread_still_reports_the_numbers(monkeypatch):
    days = SESSIONS[:6]
    s = stats_for(days, monkeypatch)
    p = brief(s)
    assert "over 6 market day(s)" in p
    assert "direction accuracy: 1.0" in p