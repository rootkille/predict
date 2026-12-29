"""Tests for the self-healing controller: ACI band updates, sigma EMA,
prob calibration, drift detection, and — critically — the guardrails
(caps + shrinkage) that stop it from healing itself into noise."""
import json

import pytest

from predict import adaptive


@pytest.fixture
def state_file(tmp_path, monkeypatch):
    p = tmp_path / "adaptive_state.json"
    monkeypatch.setattr(adaptive, "STATE", p)
    return p


def _score(in_85=True, actual=734.0, spot=733.0, resid=0.1,
           prob_up=None, pred_sigma=None):
    s = {"in_85": in_85, "actual": actual, "spot_at_analysis": spot,
         "residual_pct": resid}
    if prob_up is not None:
        s["_prob_up"] = prob_up
    if pred_sigma is not None:
        s["_pred_sigma_pct"] = pred_sigma
    return s


# ---------------------------------------------------------------- band scale (ACI)

def test_miss_widens_band(state_file):
    before = adaptive.load_state()["band_scale"]
    adaptive.update(_score(in_85=False, resid=0.5))
    after = adaptive.load_state()["band_scale"]
    assert after > before


def test_hit_tightens_band_slightly(state_file):
    adaptive.update(_score(in_85=True, resid=0.02))
    after = adaptive.load_state()["band_scale"]
    # hit -> small tightening (asymmetric ACI), but capped movement
    assert after < 1.0
    assert after > adaptive.BAND_MIN


def test_band_scale_hard_capped(state_file):
    for _ in range(60):
        adaptive.update(_score(in_85=False, resid=1.0))
    st = adaptive.load_state()
    assert st["band_scale"] <= adaptive.BAND_MAX + 1e-9


def test_shrinkage_protects_early_samples(state_file):
    # a wildly wrong raw value with zero samples must NOT be applied
    st = adaptive.load_state()
    st["band_scale"] = 99.0
    st["n_band"] = 0
    adaptive.save_state(st)
    assert adaptive.get_band_scale() == pytest.approx(1.0, abs=0.02)


def test_state_persists_and_survives_reload(state_file):
    adaptive.update(_score(in_85=False, resid=0.4))
    st1 = adaptive.load_state()
    adaptive.update(_score(in_85=True, resid=0.0))
    st2 = adaptive.load_state()
    assert st2["n_band"] == st1["n_band"] + 1
    assert st2["n_updates"] >= 2


# ---------------------------------------------------------------- sigma scale (EMA)

def test_sigma_widens_when_market_moves_more(state_file):
    # predicted sigma 0.3%, actual moved 1.2% -> ratio 4x (clipped to 2.5)
    adaptive.update(_score(in_85=False, actual=742.0, spot=733.0,
                           resid=1.2, pred_sigma=0.3))
    assert adaptive.load_state()["sigma_scale"] > 1.0


def test_sigma_tightens_when_market_quiet(state_file):
    for _ in range(6):
        adaptive.update(_score(in_85=True, actual=733.05, spot=733.0,
                               resid=0.007, pred_sigma=0.5))
    assert adaptive.load_state()["sigma_scale"] < 1.0


def test_sigma_note_discloses_ratio_clip(state_file):
    # realized 0.003% vs predicted 0.5% -> raw ratio 0.01, clipped to 0.40:
    # the note must show the raw ratio AND the clip, or the printed pair
    # (0.003% vs 0.5% "ratio 0.40") reads as arithmetic that doesn't add up
    ch = adaptive.update(_score(in_85=True, actual=733.02, spot=733.0,
                                resid=0.003, pred_sigma=0.5))
    note = ch["sigma"]
    assert "ratio 0.01" in note and "0.40 clipped" in note
    # ratio inside the clip band: no clip noise
    ch2 = adaptive.update(_score(in_85=True, actual=734.5, spot=733.0,
                                 resid=0.2, pred_sigma=0.5))
    assert "clipped" not in ch2["sigma"]


def test_sigma_scale_hard_capped(state_file):
    for _ in range(60):
        adaptive.update(_score(in_85=False, actual=800.0, spot=733.0,
                               resid=9.0, pred_sigma=0.3))
    assert adaptive.load_state()["sigma_scale"] <= adaptive.SIGMA_MAX + 1e-9


# ---------------------------------------------------------------- prob calibration

def test_prob_bias_not_applied_below_min_n(state_file):
    adaptive.update(_score(in_85=False, actual=730.0, spot=733.0,
                           resid=-0.4, prob_up=0.95))
    assert adaptive.get_prob_bias() == 0.0  # n_prob=1 < PROB_MIN_N


def test_prob_bias_goes_negative_on_repeated_overconfidence(state_file):
    for _ in range(12):
        # predict 0.95 up, market goes down every time
        adaptive.update(_score(in_85=True, actual=731.0, spot=733.0,
                               resid=0.3, prob_up=0.95))
    bias = adaptive.load_state()["prob_bias"]
    assert bias < 0
    assert adaptive.get_prob_bias() == 0.0      # learned, not applied: n < 50
    assert abs(bias) <= adaptive.PROB_BIAS_CLIP


def test_apply_to_prediction_uses_bias(state_file):
    for _ in range(12):
        adaptive.update(_score(in_85=True, actual=731.0, spot=733.0,
                               resid=0.3, prob_up=0.95))
    st = adaptive.load_state()
    st["n_prob"], st["applied"]["prob"] = adaptive.MIN_APPLY_N, -0.2
    adaptive.save_state(st)
    pred = {"prob_up": 0.95, "point_prediction": 733.0}
    adaptive.apply_to_prediction(pred)
    assert pred["prob_up"] < 0.95
    assert "_prob_note" in pred


# ---------------------------------------------------------------- drift (CUSUM)

def test_drift_triggers_on_sustained_shift(state_file):
    # 10 consecutive large positive residuals (we keep under-predicting)
    for i in range(10):
        adaptive.update(_score(in_85=(i % 3 == 0), actual=733.0 + 0.4 * (i + 1),
                               spot=733.0, resid=0.35 + 0.02 * i))
    st = adaptive.load_state()
    assert st["drift"]["triggers"] >= 1


def test_drift_widening_expires(state_file):
    st = adaptive.load_state()
    st["drift"]["active"] = True
    st["drift"]["updates_left"] = 1
    st["n_band"] = adaptive.MIN_APPLY_N
    adaptive.save_state(st)
    # wide scale while active
    assert adaptive.get_band_scale() > 1.0
    adaptive.update(_score(in_85=True, resid=0.0))  # burns the last update
    st2 = adaptive.load_state()
    assert st2["drift"]["active"] is False


def test_no_drift_on_random_residuals(state_file):
    # alternating tiny residuals: no regime shift
    for i in range(12):
        adaptive.update(_score(in_85=True, resid=0.03 if i % 2 else -0.03))
    st = adaptive.load_state()
    assert st["drift"]["triggers"] == 0


# ---------------------------------------------------------------- apply to features

def test_apply_to_feats_scales_sigma_and_bands(state_file):
    st = adaptive.load_state()
    st["applied"]["sigma"] = 1.4
    st["n_sigma"] = 100
    adaptive.save_state(st)
    feats = {"spot": 700.0, "horizon_sigma_pct": 0.4}
    notes = adaptive.apply_to_feats(feats)
    scale = 1.4
    assert feats["horizon_sigma_pct"] == pytest.approx(0.4 * scale, abs=0.005)
    s = feats["horizon_sigma_pct"] / 100
    lo, hi = feats["bands"]["one_sigma"]
    assert lo == pytest.approx(700 * (1 - s), abs=0.1)
    assert hi == pytest.approx(700 * (1 + s), abs=0.1)
    assert "sigma" in notes


def test_apply_to_feats_noop_when_untouched(state_file):
    feats = {"spot": 700.0, "horizon_sigma_pct": 0.4}
    before = json.dumps(feats["bands"] if "bands" in feats else None)
    adaptive.apply_to_feats(feats)
    assert feats["horizon_sigma_pct"] == 0.4  # scales are 1.0 with no history


# ---------------------------------------------------------------- audit log

def test_every_change_is_logged(state_file):
    adaptive.update(_score(in_85=False, actual=742.0, spot=733.0,
                           resid=1.2, prob_up=0.9, pred_sigma=0.3))
    st = adaptive.load_state()
    params_logged = {h["param"] for h in st["history"]}
    assert "band_scale" in params_logged
    assert "sigma_scale" in params_logged
    for h in st["history"]:
        assert h["reason"]  # every entry explains itself


# ---------------------------------------------------------------- reset integrity
# A reset must mean a clean evidence base: predictions created before it may
# never flow back in via re-scoring (2026-12-23 17:47: the 17:22 reset was
# silently undone when the next pass re-graded the archived records and the
# controller re-learned the discarded parameters from the same evidence).

def test_reset_stamps_epoch(state_file):
    adaptive.reset("^XSP")
    ep = adaptive.reset_epoch("^XSP")
    assert ep and "T" in ep


def test_reset_epoch_none_before_reset(state_file):
    assert adaptive.reset_epoch("^XSP") is None


def test_score_all_grades_pre_reset_records_but_the_controller_does_not(state_file,
                                                                        tmp_path,
                                                                        monkeypatch):
    """A calibration reset discards the controller's LEARNED PARAMETERS. It does
    not discard evidence.

    This test used to assert the opposite — that a pre-reset prediction never
    re-enters the scorecard at all. That read the reset as a right to delete
    grades, and the cost showed up on 2026-12-28: the scorecard was left holding
    eleven coin-flip-band calls and none of the fourteen predictions that ever
    crossed a verdict threshold, which is exactly the sample a refit needs. The
    reset now separates "worth recording" from "worth learning from", the same
    shape the approximate-grade rule already used.
    """
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo
    from predict import config, diagnose, scoring, tuning
    ET = ZoneInfo("America/New_York")
    data = tmp_path / "preds"
    data.mkdir()
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(adaptive, "STATE", data / "adaptive_state.json")
    monkeypatch.setattr(scoring, "SCORECARD", data / "scorecard.json")
    now = datetime.now(ET)
    # epoch 30 min ago: anything older belongs to the discarded base
    st = json.loads(json.dumps(adaptive.DEFAULT_STATE))
    st["reset_epoch"] = (now - timedelta(minutes=30)).isoformat(timespec="seconds")
    (data / "adaptive_state.json").write_text(json.dumps(
        {"version": 2, "symbols": {"^XSP": st}}))

    def _rec(created, target):
        return {"symbol": "^XSP", "created_at": created,
                "horizon": {"target_et": target},
                "prediction": {"prob_up": 0.6},
                "snapshot_at_analysis": {"sigma_pct": 0.3}}

    old_c = (now - timedelta(hours=2)).replace(tzinfo=None).strftime("%Y-%m-%dT%H:%M:%S")
    new_c = (now - timedelta(minutes=10)).replace(tzinfo=None).strftime("%Y-%m-%dT%H:%M:%S")
    (data / "^XSP_old.json").write_text(json.dumps(
        _rec(old_c, "2026-12-23T16:00:00-05:00")))
    (data / "^XSP_new.json").write_text(json.dumps(
        _rec(new_c, "2026-12-24T13:00:00-05:00")))

    monkeypatch.setattr(scoring, "score_record", lambda rec: {
        "symbol": rec["symbol"], "target_et": rec["horizon"]["target_et"],
        "actual": 734.0, "spot_at_analysis": 733.0,
        "actual_method": "direct feed", "residual_pct": 0.1, "in_85": True})
    monkeypatch.setattr(diagnose, "diagnose", lambda s, r: [])
    # a distinctive return, so "was this fed?" is visible in self_healing
    monkeypatch.setattr(adaptive, "update", lambda s: {"learned": True})
    fed = []
    monkeypatch.setattr(tuning, "update_from_score", lambda s: fed.append(s) or None)

    results = scoring.score_all()
    by_created = {r.get("created_at"): r for r in results}

    # BOTH are graded: a prediction whose outcome is knowable is evidence about
    # calibration no matter when the reset button was pressed
    assert sorted(by_created) == sorted([old_c, new_c])

    old, new = by_created[old_c], by_created[new_c]

    # the pre-reset one is marked, and marked as NOT fed
    assert old.get("pre_reset") is True
    assert "reset" in old["self_healing"]["skipped"]

    # the post-reset one is unmarked and was fed
    assert not new.get("pre_reset")
    assert new["self_healing"] == {"learned": True}

    # neither the controller nor the α tuner saw the pre-reset record
    assert len(fed) == 1 and fed[0].get("created_at") == new_c

    # and the grades are on disk, not just in the return value
    stored = json.loads((data / "scorecard.json").read_text())
    stored_created = sorted(e.get("created_at") for e in stored)
    assert stored_created == sorted([old_c, new_c])
