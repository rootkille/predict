"""A calibration reset clears the controller, not the evidence.

Two different things were being conflated in one `continue`: "the user pressed
reset, so forget the parameters it had learned" and "so delete every record of
what actually happened". The second is not a reset, it is amnesia, and it left
the scorecard holding nothing but coin-flip-band calls while the fourteen
predictions that crossed a verdict threshold were discarded unread.

These tests pin the separation: a pre-reset prediction is graded, diagnosed
and kept, and is not handed to the controller.
"""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from predict import scoring

ET = ZoneInfo("America/New_York")
RESET_AT = "2026-12-23T19:49:38-05:00"


OFF = "-05:00"   # score_record compares target_et against a tz-aware now;
                 # a naive target raises and the record is dropped as an error


def rec(created: str, prob_up=0.85, target="2026-12-23T16:00:00",
        spot=735.0, actual_method="direct feed"):
    return {
        "symbol": "^XSP",
        "created_at": created,
        "horizon": {"label": "today's close (16:00 ET)",
                    "target_et": target + OFF,
                    "trading_minutes_ahead": 150.0},
        "snapshot_at_analysis": {"spot": spot, "sigma_pct": 0.7},
        "prediction": {"prob_up": prob_up, "point_prediction": spot + 2.0,
                       "range_85": [spot - 5, spot + 5],
                       "range_max": [spot - 9, spot + 9], "direction": "up"},
    }


@pytest.fixture
def pass_run(monkeypatch, tmp_path):
    """score_all against a writable data dir, a fixed reset epoch, and a
    controller that records every call instead of answering it."""
    from predict import adaptive, config, diagnose, tuning

    data = tmp_path
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(scoring, "SCORECARD", data / "scorecard.json")

    fed = []
    monkeypatch.setattr(adaptive, "reset_epoch", lambda sym: RESET_AT)
    monkeypatch.setattr(adaptive, "update",
                        lambda s: fed.append(s) or {"learned": True})
    monkeypatch.setattr(tuning, "update_from_score", lambda s: None)
    monkeypatch.setattr(diagnose, "diagnose", lambda s, r: ["stub"])
    # the actual price is knowable for any target
    monkeypatch.setattr(scoring, "actual_price_at",
                        lambda sym, t: (737.84, "direct feed"))

    def run(*records):
        import json
        for i, r in enumerate(records):
            (data / f"^XSP_2026122{i}_t{i}.json").write_text(json.dumps(r))
        return scoring.score_all()

    run.fed = fed
    return run


def test_a_pre_reset_prediction_is_still_graded(pass_run):
    """The regression. This record used to be skipped whole, so its outcome was
    never recorded at all."""
    out = pass_run(rec("2026-12-23T12:14:36"))
    assert len(out) == 1
    assert out[0]["actual"] == 737.84
    assert out[0]["pre_reset"] is True


def test_a_pre_reset_prediction_is_not_fed_to_the_controller(pass_run):
    """Grading it is evidence; teaching the controller from it is not. The
    reset exists precisely so the controller starts clean."""
    out = pass_run(rec("2026-12-23T12:14:36"))
    assert pass_run.fed == []
    assert "reset" in out[0]["self_healing"]["skipped"]


def test_a_post_reset_prediction_is_fed_to_the_controller(pass_run):
    out = pass_run(rec("2026-12-24T12:14:36",
                       target="2026-12-24T13:00:00"))
    assert out[0].get("pre_reset") is not True
    assert len(pass_run.fed) == 1
    assert out[0]["self_healing"] == {"learned": True}


def test_an_approximate_grade_is_still_skipped_for_its_own_reason(pass_run,
                                                                  monkeypatch):
    """Precedence: the approximate rule is about the price being untrustworthy,
    which is a worse problem than the record predating a reset."""
    from predict import scoring as sc
    monkeypatch.setattr(sc, "actual_price_at",
                        lambda sym, t: (737.84, "latest available (approximate)"))
    out = pass_run(rec("2026-12-24T12:14:36", target="2026-12-24T13:00:00"))
    assert "approximate" in out[0]["self_healing"]["skipped"]
    assert pass_run.fed == []


def test_a_grades_diagnosis_is_kept_even_when_the_reset_skips_learning(pass_run):
    """The audit trail is the point of keeping a pre-reset grade."""
    out = pass_run(rec("2026-12-23T12:14:36"))
    assert out[0]["diagnosis"] == ["stub"]


def test_the_reset_still_stops_relearning_after_a_reset(pass_run):
    """The separation must not undo the original fix. Records AFTER the epoch
    are fed; the epoch itself is still honoured for everything before it."""
    a = pass_run(rec("2026-12-23T12:14:36"),
                 rec("2026-12-24T09:00:00", target="2026-12-24T13:00:00"))
    graded = {r["created_at"] for r in a}
    assert "2026-12-23T12:14:36" in graded      # kept
    assert "2026-12-24T09:00:00" in graded      # kept and learned from
    assert len(pass_run.fed) == 1               # but only one taught it


def test_with_no_reset_epoch_everything_is_fed(pass_run, monkeypatch):
    from predict import adaptive
    monkeypatch.setattr(adaptive, "reset_epoch", lambda sym: None)
    out = pass_run(rec("2026-12-21T12:14:36", target="2026-12-21T16:00:00"))
    assert out[0].get("pre_reset") is not True
    assert len(pass_run.fed) == 1


def test_the_backfill_of_an_old_grade_respects_the_reset(pass_run):
    """A separate path feeds ALREADY-graded entries to the controller when they
    were scored before self-healing existed. It has to honour the epoch too, or
    a reset is undone by the backfill running once more."""
    import json
    from predict import config

    r = rec("2026-12-23T12:14:36")
    key_entry = {"symbol": "^XSP", "target_et": r["horizon"]["target_et"],
                 "created_at": r["created_at"], "actual": 737.84,
                 "actual_method": "direct feed", "direction_hit": True}
    # no "self_healing" key -> the backfill branch
    (config.DATA_DIR / "scorecard.json").write_text(json.dumps([key_entry]))
    (config.DATA_DIR / "^XSP_20261223_b0.json").write_text(json.dumps(r))

    out = scoring.score_all()
    stored = json.loads((config.DATA_DIR / "scorecard.json").read_text())
    assert "reset" in stored[0]["self_healing"]["skipped"]
    assert pass_run.fed == []
    # and it is not reported as a NEW grade — it was already graded
    assert out == []


def test_the_backfill_still_feeds_a_post_reset_entry(pass_run):
    import json
    from predict import config

    r = rec("2026-12-24T09:00:00", target="2026-12-24T13:00:00")
    key_entry = {"symbol": "^XSP", "target_et": r["horizon"]["target_et"],
                 "created_at": r["created_at"], "actual": 737.84,
                 "actual_method": "direct feed", "direction_hit": True}
    (config.DATA_DIR / "scorecard.json").write_text(json.dumps([key_entry]))
    (config.DATA_DIR / "^XSP_20261225_b0.json").write_text(json.dumps(r))

    scoring.score_all()
    stored = json.loads((config.DATA_DIR / "scorecard.json").read_text())
    assert stored[0]["self_healing"] == {"learned": True}
    assert len(pass_run.fed) == 1