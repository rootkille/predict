"""Grading the verdict, not just the point forecast's sign.

call_min_prob / put_max_prob govern a CALL-or-PUT decision. Nothing recorded
what that decision was: score_record graded prediction["direction"], the point
forecast's sign, and never read prob_up. So the scorecard could not answer the
only question the thresholds are fitted against.

That turned out to matter. Sweeping the two thresholds across 27 graded
records on 2026-12-28, 1400 of 2116 pairs tied at a perfect score — every
record above P(up) 0.62 went up, every record below 0.55 went down or flat.
Perfect separation over two trending days leaves the likelihood with no
interior maximum: there was nothing to fit, and no way to have known that
from the scorecard alone.

These tests pin the measurement that makes a later fit possible, and the two
ways pooling could quietly lie about it.
"""
from __future__ import annotations

import json
import unittest.mock as mock

import pandas as pd
import pytest

from predict import options, scoring


def json_load(p):
    return json.loads(p.read_text())


def rec(*, prob_up, spot=700.0, target="2020-01-01T10:00:00-05:00",
        direction="up"):
    return {
        "symbol": "T",
        "horizon": {"label": "x", "target_et": target},
        "snapshot_at_analysis": {"spot": spot},
        "prediction": {"point_prediction": spot, "direction": direction,
                       "prob_up": prob_up},
    }


def graded(prob_up, close, cfg=None, **kw):
    """score_record against a stubbed single minute bar at `close`."""
    idx = pd.date_range(kw.pop("target", "2020-01-01 10:00"), periods=1,
                        freq="min", tz="America/New_York")
    base = {"call_min_prob": 0.60, "put_max_prob": 0.40, "cost_pct": 20.0}
    base.update(cfg or {})
    with mock.patch.object(options, "_cfg", lambda: base), \
            mock.patch.object(scoring.quality, "minute_bars",
                              return_value=pd.DataFrame({"Close": [close]},
                                                        index=idx)):
        return scoring.score_record(rec(prob_up=prob_up, **kw))


# ------------------------------------------------------- the verdict is recorded


def test_a_confident_up_call_is_graded_as_a_verdict_and_a_hit():
    s = graded(0.85, close=703.0)
    assert s["verdict"] == "CALL"
    assert s["verdict_hit"] is True
    assert s["verdict_move_pct"] == pytest.approx(0.4286, abs=1e-3)


def test_a_confident_up_call_that_bought_a_falling_market_is_a_miss():
    # direction_hit below is not enough: this record's point forecast also says
    # "up", so the OLD score and the NEW one agree here — what is new is that
    # the miss is attributable to the prob gate rather than to the sign
    s = graded(0.85, close=697.0)
    assert s["verdict"] == "CALL"
    assert s["verdict_hit"] is False


def test_a_confident_down_call_is_graded_on_the_opposite_sign():
    s = graded(0.20, close=697.0)
    assert s["verdict"] == "PUT"
    assert s["verdict_hit"] is True


def test_a_lean_inside_the_band_is_a_skip_and_carries_no_hit():
    s = graded(0.50, close=703.0)
    assert s["verdict"] == "SKIP"
    assert "verdict_hit" not in s


def test_the_threshold_pair_used_is_stored_beside_the_verdict():
    # the record itself stores no verdict, so the pair CANNOT be recovered
    # later — an entry graded under 0.60/0.40 must say so
    s = graded(0.85, close=703.0, cfg={"call_min_prob": 0.55})
    assert s["verdict_thresholds"] == [0.55, 0.40]


def test_a_flat_tape_is_not_a_win_for_a_call():
    # the deadband rule suits direction_hit; a CALL bought into a flat tape
    # still loses its premium, so the raw sign is the target here
    s = graded(0.85, close=700.02)  # +0.003%, well inside ±0.05%
    assert s["actual_dir"] == "flat"
    assert s["verdict"] == "CALL"
    assert s["verdict_hit"] is True  # raw sign: it did go up, barely
    s2 = graded(0.85, close=699.98)  # -0.003%: deadband-flat, raw sign down
    assert s2["actual_dir"] == "flat"
    assert s2["verdict_hit"] is False


def test_no_probability_means_no_verdict():
    r = rec(prob_up=0.85)
    del r["prediction"]["prob_up"]
    idx = pd.date_range("2020-01-01 10:00", periods=1, freq="min",
                        tz="America/New_York")
    with mock.patch.object(scoring.quality, "minute_bars",
                           return_value=pd.DataFrame({"Close": [703.0]},
                                                     index=idx)):
        s = scoring.score_record(r)
    assert "verdict" not in s


def test_an_unreadable_config_leaves_the_entry_without_a_verdict():
    idx = pd.date_range("2020-01-01 10:00", periods=1, freq="min",
                        tz="America/New_York")
    with mock.patch.object(options, "_cfg", side_effect=KeyError("call_min_prob")), \
            mock.patch.object(scoring.quality, "minute_bars",
                              return_value=pd.DataFrame({"Close": [703.0]},
                                                        index=idx)):
        s = scoring.score_record(rec(prob_up=0.85))
    assert "verdict" not in s  # degraded, not fatal: the grade still lands


# -------------------------------------------- the stats only pool one threshold


def stats_with(entries, monkeypatch, cfg=None):
    base = {"call_min_prob": 0.60, "put_max_prob": 0.40}
    base.update(cfg or {})
    monkeypatch.setattr(options, "_cfg", lambda: base)
    monkeypatch.setattr(scoring, "load_scorecard", lambda: entries)
    return scoring.calibration_stats()


def entry(side, hit, thresholds=(0.60, 0.40), day="2020-01-01", move=0.4):
    return {"symbol": "T", "verdict": side, "verdict_hit": hit,
            "verdict_thresholds": list(thresholds),
            "verdict_move_pct": move, "target_et": f"{day}T16:00:00-05:00",
            "actual_method": "direct feed", "point_error_pct": 0.1,
            "naive_error_pct": 0.2}


def test_the_verdict_stats_split_by_side_and_count_the_days(monkeypatch):
    e = [entry("CALL", True, day="2020-01-01"),
         entry("CALL", True, day="2020-01-01"),
         entry("CALL", False, day="2020-01-02"),
         entry("PUT", True, day="2020-01-03")]
    v = stats_with(e, monkeypatch)["verdict"]
    assert v["CALL"] == {"n": 3, "hit": 2, "accuracy": 0.667, "days": 2}
    assert v["PUT"] == {"n": 1, "hit": 1, "accuracy": 1.0, "days": 1}
    assert v["_thresholds"] == [0.60, 0.40]
    assert v["_stale"] == 0


def test_a_grade_under_a_since_changed_threshold_is_counted_not_pooled(monkeypatch):
    # pooling would report 0.60's record against 0.55's threshold, which is
    # worse than omitting it — so it is set aside and counted. Three current
    # entries so the min_samples guard does not swallow the block being tested.
    e = [entry("CALL", True, thresholds=(0.60, 0.40)),
         entry("CALL", True, thresholds=(0.60, 0.40)),
         entry("CALL", True, thresholds=(0.60, 0.40)),
         entry("CALL", False, thresholds=(0.55, 0.40))]
    v = stats_with(e, monkeypatch)["verdict"]
    assert v["CALL"]["n"] == 3
    assert v["CALL"]["accuracy"] == 1.0  # the 0.55 miss did NOT dilute it
    assert v["_stale"] == 1


# fifteen real sessions; the old list included weekends, which are not graded
WEEKDAYS = [f"2020-02-{d:02d}" for d in
            (3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 18, 19, 20, 21, 24)]


def test_the_day_count_is_reported_beside_n_so_one_trending_day_is_visible(monkeypatch):
    # 15 verdicts on one day is not a sample of 15; the 2026-12-28 sweep was
    # fooled by exactly that, so the number that matters travels with n
    e = [entry("CALL", True, day=d) for d in WEEKDAYS]
    v = stats_with(e, monkeypatch)["verdict"]
    assert v["CALL"]["n"] == 15
    assert v["CALL"]["days"] == 15
    one = [entry("CALL", True) for _ in range(15)]
    v2 = stats_with(one, monkeypatch)["verdict"]
    assert v2["CALL"]["n"] == 15 and v2["CALL"]["days"] == 1


def test_no_verdicts_means_no_block_rather_than_an_empty_one(monkeypatch):
    e = [{"symbol": "T", "actual_method": "direct feed",
          "point_error_pct": 0.1, "naive_error_pct": 0.2,
          "target_et": "2020-01-01T16:00:00-05:00"} for _ in range(4)]
    assert stats_with(e, monkeypatch)["verdict"] is None


def test_approximate_grades_still_cannot_reach_the_verdict_stats(monkeypatch):
    # approximate grades are dropped before any block is computed, so a verdict
    # resting on a bridged price never enters the number the thresholds are
    # fitted against. Three real entries keep the min_samples guard open.
    e = [entry("CALL", True) for _ in range(3)]
    approx = [entry("CALL", False) for _ in range(4)]
    for x in approx:
        x["actual_method"] = "latest available (approximate, 900 min from target)"
    v = stats_with(e + approx, monkeypatch)["verdict"]
    assert v["CALL"] == {"n": 3, "hit": 3, "accuracy": 1.0, "days": 1}

# ------------------------------------------- the backfill reaches old entries


@pytest.fixture
def pass_run(monkeypatch, tmp_path):
    """score_all over a pre-existing scorecard entry, with prices stubbed."""
    import json as _json
    from predict import adaptive, config, diagnose, tuning

    data = tmp_path
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(scoring, "SCORECARD", data / "scorecard.json")
    monkeypatch.setattr(adaptive, "reset_epoch", lambda sym: None)
    monkeypatch.setattr(adaptive, "update", lambda s: {"learned": True})
    monkeypatch.setattr(tuning, "update_from_score", lambda s: None)
    monkeypatch.setattr(diagnose, "diagnose", lambda s, r: [])
    monkeypatch.setattr(scoring, "actual_price_at",
                        lambda sym, t: (737.84, "direct feed"))

    def run(record, entry):
        """One (record, entry) pair, or a list of them — calibration_stats
        needs at least min_samples entries, so some tests supply several."""
        pairs = record if isinstance(record, list) else [(record, entry)]
        for i, (rec_, ent_) in enumerate(pairs):
            (data / f"^XSP_b{i}.json").write_text(_json.dumps(rec_))
        (data / "scorecard.json").write_text(
            _json.dumps([e for _, e in pairs]))
        return scoring.score_all()

    run.path = data
    return run


def pred_rec(prob_up, spot=735.0, created="2026-12-23T12:14:36",
             target="2026-12-23T16:00:00-05:00"):
    return {"symbol": "^XSP", "created_at": created,
            "horizon": {"label": "close", "target_et": target,
                        "trading_minutes_ahead": 150.0},
            "snapshot_at_analysis": {"spot": spot, "sigma_pct": 0.7},
            "prediction": {"prob_up": prob_up, "point_prediction": spot + 2.0,
                           "direction": "up"}}


def old_entry(created="2026-12-23T12:14:36",
              target="2026-12-23T16:00:00-05:00", **over):
    """A graded entry from before verdict_fields existed: has actual and spot,
    no verdict. prob_up is NOT on it — only the record has it."""
    e = {"symbol": "^XSP", "target_et": target,
         "created_at": created, "actual": 737.84,
         "spot_at_analysis": 735.0, "actual_method": "direct feed",
         "direction_hit": True, "point_error_pct": 0.27,
         "naive_error_pct": 0.27, "self_healing": {"learned": True}}
    e.update(over)
    return e


def test_an_already_graded_entry_gets_its_verdict_backfilled(pass_run):
    """The regression. Entries in scored_keys are never re-scored, so without a
    backfill the measurement would apply only to future grades and the records
    already on disk would stay unfittable forever."""
    pass_run(pred_rec(0.85), old_entry())
    stored = json_load(pass_run.path / "scorecard.json")
    assert stored[0]["verdict"] == "CALL"
    assert stored[0]["verdict_hit"] is True
    # 737.84 vs 735.00 = +0.386%
    assert stored[0]["verdict_move_pct"] == pytest.approx(0.386, abs=1e-3)
    assert stored[0]["verdict_thresholds"] == [0.60, 0.40]


def test_the_backfill_does_not_report_the_entry_as_a_new_grade(pass_run):
    out = pass_run(pred_rec(0.85), old_entry())
    assert out == []  # it was already graded; only fields were added


def test_an_existing_grade_is_never_rewritten_by_the_backfill(pass_run):
    """The race fix has to survive this: a verdict the entry already carries is
    left alone even though the record would compute a different one."""
    e = old_entry(verdict="PUT", verdict_hit=False,
                  verdict_thresholds=[0.60, 0.40], verdict_move_pct=-1.234)
    pass_run(pred_rec(0.85), e)   # the record says CALL, the entry says PUT
    stored = json_load(pass_run.path / "scorecard.json")
    assert stored[0]["verdict"] == "PUT"
    assert stored[0]["verdict_move_pct"] == -1.234


def test_the_backfill_leaves_an_entry_with_no_probability_alone(pass_run):
    r = pred_rec(0.85)
    del r["prediction"]["prob_up"]
    pass_run(r, old_entry())
    stored = json_load(pass_run.path / "scorecard.json")
    assert "verdict" not in stored[0]
    assert stored[0]["direction_hit"] is True  # the grade itself is untouched


def test_a_backfilled_verdict_reaches_the_stats(pass_run, monkeypatch):
    """End to end: backfilled fields must be readable by the block that the
    thresholds are fitted against, or the backfill achieved nothing. Three
    entries so the min_samples guard does not swallow the block."""
    from predict import options
    monkeypatch.setattr(options, "_cfg",
                        lambda: {"call_min_prob": 0.60, "put_max_prob": 0.40})
    pairs = [(pred_rec(0.85, created=f"2026-12-2{1+i}T12:00:00",
                       target=f"2026-12-2{1+i}T16:00:00-05:00"),
              old_entry(created=f"2026-12-2{1+i}T12:00:00",
                        target=f"2026-12-2{1+i}T16:00:00-05:00"))
             for i in range(3)]
    pass_run(pairs, None)
    v = scoring.calibration_stats()["verdict"]
    assert v["CALL"] == {"n": 3, "hit": 3, "accuracy": 1.0, "days": 3}
    assert v["_stale"] == 0


# ------------------------- the two "never overwrite" guards, pinned separately


def test_score_all_never_corrupts_its_own_in_memory_view(pass_run, monkeypatch):
    """The backfill's `"verdict" not in entry` guard is the first of two
    layers. Mutation-testing it alone could not fail: the merge's per-field
    guard silently protects the same value, so a single-point mutation is
    masked. This observes the in-memory entry directly, which only the first
    layer can affect."""
    captured = {}
    real = scoring._persist_scorecard

    def spy(mine):
        captured["mine"] = mine
        return real(mine)

    monkeypatch.setattr(scoring, "_persist_scorecard", spy)
    e = old_entry(verdict="PUT", verdict_hit=False,
                  verdict_thresholds=[0.60, 0.40], verdict_move_pct=-1.234)
    # missing self_healing so the pass has a reason to persist at all: with
    # both fields already present nothing is written and the spy never fires
    e.pop("self_healing")
    pass_run(pred_rec(0.85), e)   # the record would compute CALL
    assert captured["mine"][0]["verdict"] == "PUT"
    assert captured["mine"][0]["verdict_move_pct"] == -1.234
    assert captured["mine"][0]["self_healing"] == {"learned": True}


def test_the_merge_fills_missing_fields_but_never_rewrites_present_ones(tmp_path,
                                                                       monkeypatch):
    """The second layer, tested on its own: _persist_scorecard is handed an
    entry that already carries a verdict DIFFERENT from what is on disk. The
    disk must win — a grade another pass landed is never rewritten."""
    import json as _json
    from predict import atomicio

    card = tmp_path / "scorecard.json"
    on_disk = {"symbol": "^XSP", "target_et": "2026-12-23T16:00:00-05:00",
               "created_at": "2026-12-23T12:14:36", "actual": 737.84,
               "verdict": "PUT", "verdict_hit": False,
               "verdict_thresholds": [0.60, 0.40], "verdict_move_pct": -1.234}
    card.write_text(_json.dumps([on_disk]))
    monkeypatch.setattr(atomicio, "SCORECARD", card, raising=False)
    monkeypatch.setattr(scoring, "SCORECARD", card)

    incoming = dict(on_disk, verdict="CALL", verdict_hit=True,
                    verdict_move_pct=0.386)
    # plus a field the disk is missing, which SHOULD be filled in
    incoming["pre_reset"] = True
    scoring._persist_scorecard([incoming])

    stored = json_load(card)[0]
    assert stored["verdict"] == "PUT"          # not rewritten
    assert stored["verdict_move_pct"] == -1.234
    assert stored["pre_reset"] is True          # the missing field WAS filled


# ------------------- the move is stored for skips too, or the fit is circular


def test_a_skipped_record_still_carries_the_move():
    """The move does not depend on the thresholds, so a SKIP records it. Storing
    it only for non-SKIP makes a threshold sweep circular: it could re-grade
    only the records that already got a verdict, never the counterfactual."""
    s = graded(0.50, close=703.0)
    assert s["verdict"] == "SKIP"
    assert "verdict_hit" not in s          # no verdict, so no hit
    assert s["verdict_move_pct"] == pytest.approx(0.4286, abs=1e-3)


def test_a_put_records_its_move_on_the_same_scale():
    s = graded(0.20, close=697.0)
    assert s["verdict"] == "PUT"
    assert s["verdict_move_pct"] == pytest.approx(-0.4286, abs=1e-3)
    assert s["verdict_hit"] is True


def test_the_backfill_fills_a_missing_move_without_touching_the_verdict(pass_run):
    """An entry written before the move was stored for skips has a verdict but
    no move. The backfill fills the move and leaves the verdict alone — it was
    graded under a pair that is part of the record."""
    e = old_entry(verdict="SKIP", verdict_thresholds=[0.60, 0.40])
    e.pop("self_healing")
    pass_run(pred_rec(0.50), e)   # P(up) 0.50 is a SKIP under 0.60/0.40
    stored = json_load(pass_run.path / "scorecard.json")[0]
    assert stored["verdict"] == "SKIP"
    assert stored["verdict_move_pct"] == pytest.approx(0.386, abs=1e-3)
    assert "verdict_hit" not in stored


def test_the_backfill_still_does_not_rewrite_a_verdict_it_disagrees_with(pass_run):
    e = old_entry(verdict="PUT", verdict_hit=False,
                  verdict_thresholds=[0.60, 0.40], verdict_move_pct=-1.234)
    e.pop("self_healing")
    pass_run(pred_rec(0.85), e)   # the record would compute CALL at +0.386%
    stored = json_load(pass_run.path / "scorecard.json")[0]
    assert stored["verdict"] == "PUT"
    assert stored["verdict_move_pct"] == -1.234   # not overwritten either
