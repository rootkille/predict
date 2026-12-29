"""Auto-tuner tests: the paired-Brier objective, the controller guardrails
(min-n gate, deadband, cooldown, clamps), settle detection, and the
end-to-end contract — a stabilized prediction grades into a paired Brier
that moves α in the right direction."""
import json

import pytest

from predict import scoring, stability, tuning


@pytest.fixture(autouse=True)
def _controller_maths(monkeypatch):
    """These tests are about the controller's maths, so the 50-sample minimum,
    the smaller step and the one-move-a-day cap are lifted here. The caps have
    their own tests in test_fix_spec.py."""
    monkeypatch.setattr(tuning, "MIN_N", 8)
    monkeypatch.setattr(tuning, "STEP", 0.08)
    monkeypatch.setattr(tuning, "ONE_MOVE_A_DAY", False)


@pytest.fixture
def tuning_file(tmp_path, monkeypatch):
    p = tmp_path / "tuning_state.json"
    monkeypatch.setattr(tuning, "STATE", p)
    return p


def _feed(n, delta):
    """Feed n paired samples with a constant Brier delta (raw − stab)."""
    for _ in range(n):
        tuning.update_from_score({"brier_raw": round(0.20 + delta, 4),
                                  "brier": 0.20})


# ---------------------------------------------------------------- contract

def test_unpaired_sample_is_noop(tuning_file):
    assert tuning.update_from_score({"brier": 0.2}) == {}
    assert tuning.update_from_score({}) == {}
    assert tuning.summary()["n"] == 0


def test_current_alpha_falls_back(tuning_file):
    assert tuning.current_alpha() == pytest.approx(0.35)
    tuning_file.write_text("{corrupt")
    assert tuning.current_alpha() == pytest.approx(0.35)


# ---------------------------------------------------------------- controller

def test_min_n_gate_holds_the_line(tuning_file):
    _feed(7, delta=0.05)          # overwhelming evidence, too few samples
    assert tuning.current_alpha() == pytest.approx(0.35)


def test_stab_winning_lowers_alpha(tuning_file):
    _feed(15, delta=0.03)         # stabilized consistently beats raw
    a = tuning.current_alpha()
    assert 0.25 < a < 0.30        # stepped down from 0.35, cooldown-limited


def test_raw_winning_raises_alpha(tuning_file):
    _feed(15, delta=-0.03)        # the fresh read consistently beats the prior
    a = tuning.current_alpha()
    assert 0.40 < a < 0.46        # stepped up from 0.35


def test_alpha_is_clamped(tuning_file):
    _feed(200, delta=0.05)
    assert tuning.current_alpha() == pytest.approx(tuning.ALPHA_MIN)
    _feed(400, delta=-0.05)
    assert tuning.current_alpha() == pytest.approx(tuning.ALPHA_MAX)


def test_deadband_and_settle(tuning_file):
    _feed(30, delta=0.001)        # noise-level differences: no reason to move
    assert tuning.current_alpha() == pytest.approx(0.35)
    s = tuning.summary()
    assert s["settled"] is True   # 12+ consecutive quiet updates => settled
    # a decisive sample un-settles and moves it
    tuning.update_from_score({"brier_raw": 0.30, "brier": 0.10})
    ch = tuning.update_from_score({"brier_raw": 0.30, "brier": 0.10})
    assert tuning.current_alpha() < 0.35
    assert tuning.summary()["settled"] is False


def test_reset_restores_prior(tuning_file):
    _feed(15, delta=0.03)
    assert tuning.current_alpha() < 0.35
    tuning.reset()
    assert tuning.current_alpha() == pytest.approx(0.35)
    assert "reset" in json.dumps(tuning.summary()["recent"])


# ---------------------------------------------------------------- convergence

def test_tracks_regime_shift_and_stays_bounded(tuning_file):
    """Two-phase world. Phase 1: the prior is accurate and the fresh read is
    noisy -> stabilization wins, α must fall. Phase 2: a regime shift makes
    the prior stale while the raw read tracks the truth -> raw wins, α must
    recover. The tuner must follow both, and never run away to a clamp."""
    import random
    random.seed(11)

    def feed(raw_noise, prior_err):
        a = tuning.current_alpha()
        raw = min(max(0.6 + random.gauss(0, raw_noise), 0.01), 0.99)
        prior = min(max(0.6 + prior_err + random.gauss(0, 0.02), 0.01), 0.99)
        stab = a * raw + (1 - a) * prior
        y = 1.0 if random.random() < 0.6 else 0.0
        tuning.update_from_score({"brier_raw": (raw - y) ** 2,
                                  "brier": (stab - y) ** 2})

    for _ in range(30):
        feed(raw_noise=0.25, prior_err=0.0)      # prior golden, raw noisy
    a1 = tuning.current_alpha()
    assert a1 < 0.35                             # smoothed more, as it should

    for _ in range(30):
        feed(raw_noise=0.05, prior_err=0.35)     # prior stale, raw sharp
    a2 = tuning.current_alpha()
    assert a2 > a1                               # trust in the fresh read came back
    assert tuning.ALPHA_MIN < a2 <= tuning.ALPHA_MAX  # recovered, no clamp run-away


# ---------------------------------------------------------------- integration

def test_score_record_produces_the_paired_briers(monkeypatch):
    monkeypatch.setattr(scoring, "actual_price_at",
                        lambda sym, target: (737.0, "direct feed"))
    rec = {
        "symbol": "^XSP",
        "created_at": "2026-12-22T10:00:00",   # past: must be due for grading
        "horizon": {"target_et": "2026-12-22T16:00:00-05:00", "label": "close"},
        "snapshot_at_analysis": {"spot": 735.0},
        "prediction": {"point_prediction": 736.0, "direction": "up",
                       "prob_up": 0.55, "prob_up_raw": 0.40},
        "prob_stabilization": {"alpha": 0.31},
    }
    s = scoring.score_record(rec)
    assert s is not None and "error" not in s
    assert s["brier"] == pytest.approx((0.55 - 1.0) ** 2, abs=1e-3)
    assert s["brier_raw"] == pytest.approx((0.40 - 1.0) ** 2, abs=1e-3)
    assert s["alpha_used"] == 0.31


def test_stability_uses_the_learned_alpha(monkeypatch):
    monkeypatch.setattr(stability, "_alpha_base", lambda: 0.60)
    prev = {"symbol": "^XSP", "created_at": "2026-12-24T10:00:00",
            "snapshot_at_analysis": {"spot": 735.0, "sigma_pct": 0.4},
            "prediction": {"prob_up": 0.62},
            "features": {"vol_proxies": {"^VIX1D": 10}},
            "news_velocity": {"burst": False}}
    cur = {"symbol": "^XSP", "created_at": "2026-12-24T10:30:00",
           "snapshot_at_analysis": {"spot": 735.1, "sigma_pct": 0.4},
           "prediction": {"prob_up": 0.40, "confidence": "medium"},
           "features": {"vol_proxies": {"^VIX1D": 10}},
           "news_velocity": {"burst": False}}
    block = stability.stabilize_prob(cur, prev=prev)
    assert block["alpha_base"] == pytest.approx(0.60)
    # higher learned trust => stab sits closer to the raw 0.40 than with 0.35
    monkeypatch.setattr(stability, "_alpha_base", lambda: 0.35)
    cur2 = json.loads(json.dumps(cur))
    block2 = stability.stabilize_prob(cur2, prev=prev)
    assert cur["prediction"]["prob_up"] < cur2["prediction"]["prob_up"]