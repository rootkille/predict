"""Probability stabilization tests: noise shrinkage on unchanged inputs,
full trust on regime moves, session-gap resets, and the in-place mutation
contract (prob_up <- stabilized, prob_up_raw <- sampled)."""
import json

import pytest

from predict import config, stability


@pytest.fixture(autouse=True)
def _neutral_alpha(monkeypatch):
    """Pin the auto-tuned α-base: these tests verify the BLEND math, and the
    live tuner state (once it exists on disk) must not leak into them."""
    monkeypatch.setattr(stability, "_alpha_base", lambda: 0.35)


def _rec(prob=0.62, created="2026-12-23T12:14:36", spot=732.91,
         conf="medium", burst=False, vix=9.84, sigma=0.448):
    return {
        "symbol": "^XSP",
        "created_at": created,
        "snapshot_at_analysis": {"spot": spot, "sigma_pct": sigma},
        "features": {"vol_proxies": {"^VIX1D": vix}},
        "news_velocity": {"burst": burst},
        "prediction": {"prob_up": prob, "confidence": conf,
                       "direction": "up", "point_prediction": spot * 1.001},
    }


# ---------------------------------------------------------------- basics

def test_no_previous_leaves_prob_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)  # empty: no predecessor
    rec = _rec(prob=0.40)
    assert stability.stabilize_prob(rec, prev=None) is None
    assert rec["prediction"]["prob_up"] == 0.40
    assert "prob_up_raw" not in rec["prediction"]


def test_missing_prob_is_noop():
    rec = _rec()
    del rec["prediction"]["prob_up"]
    assert stability.stabilize_prob(rec, prev=_rec()) is None


def test_inputs_unchanged_shrinks_noise(settings=None):
    # THE Dec-23 12:36 case: raw 0.40 (confidence low) on a tape that only
    # moved +0.08% since 12:14 — must land back in the coin-flip zone,
    # nowhere near a PUT verdict
    prev = _rec(prob=0.62, created="2026-12-23T12:14:36", spot=732.91)
    cur = _rec(prob=0.40, created="2026-12-23T12:36:52", spot=733.47,
               conf="low")
    block = stability.stabilize_prob(cur, prev=prev)
    assert block is not None
    stab = cur["prediction"]["prob_up"]
    assert 0.50 < stab < 0.60          # coin-flip zone -> SKIP, not PUT
    assert cur["prediction"]["prob_up_raw"] == 0.40
    assert block["prev_effective"] == 0.62
    assert block["alpha"] < 0.35       # low confidence shrinks further
    assert "unchanged" in block["reason"]


def test_medium_confidence_lesser_shrink():
    prev = _rec(prob=0.62, spot=732.91)
    a = _rec(prob=0.40, created="2026-12-23T12:36:52", spot=733.47,
             conf="low")
    b = _rec(prob=0.40, created="2026-12-23T12:36:52", spot=733.47,
             conf="medium")
    stability.stabilize_prob(a, prev=prev)
    stability.stabilize_prob(b, prev=prev)
    # raw (0.40) is BELOW the prior (0.62): shrinking harder toward the
    # prior pulls the low-confidence read UP, not down
    assert a["prediction"]["prob_up"] > b["prediction"]["prob_up"]


def test_regime_move_is_fully_trusted():
    # burst onset = genuine new information: the fresh read passes through
    prev = _rec(prob=0.62, burst=False)
    cur = _rec(prob=0.30, created="2026-12-23T13:00:00", burst=True,
               conf="medium")
    block = stability.stabilize_prob(cur, prev=prev)
    assert cur["prediction"]["prob_up"] == 0.30
    assert block["alpha"] == pytest.approx(1.0)
    assert "regime" in block["reason"]


def test_big_spot_move_alone_is_enough():
    # >= 1 horizon-sigma spot jump with no burst also means "new information"
    prev = _rec(prob=0.62, spot=732.91)
    cur = _rec(prob=0.45, created="2026-12-23T13:00:00", spot=736.50)
    block = stability.stabilize_prob(cur, prev=prev)
    assert block["alpha"] > 0.9


def test_session_gap_resets_chain():
    prev = _rec(prob=0.62, created="2026-12-22T16:00:00")  # ~20h earlier
    cur = _rec(prob=0.40, created="2026-12-23T12:36:52")
    assert stability.stabilize_prob(cur, prev=prev) is None
    assert cur["prediction"]["prob_up"] == 0.40
    assert "prob_up_raw" not in cur["prediction"]


def test_chain_uses_previous_effective_prob():
    # the predecessor's stored prob_up IS its stabilized value — the EWMA
    # must chain on that, not on any raw
    prev = _rec(prob=0.55, spot=732.91)   # already-stabilized prior
    cur = _rec(prob=0.70, created="2026-12-23T12:37:46", spot=733.95)
    block = stability.stabilize_prob(cur, prev=prev)
    stab = cur["prediction"]["prob_up"]
    assert 0.55 < stab < 0.70
    assert block["prev_effective"] == 0.55


def test_different_target_does_not_chain():
    # P(up by 12:20) and P(up at close) are different questions — a
    # short-horizon 0.95 must not leak into the close-target chain
    prev = _rec(prob=0.95, spot=733.25)
    prev["horizon"] = {"target_et": "2026-12-23T12:20:00-05:00"}
    cur = _rec(prob=0.40, created="2026-12-23T12:36:52", spot=733.47)
    cur["horizon"] = {"target_et": "2026-12-23T16:00:00-05:00"}
    assert stability.stabilize_prob(cur, prev=prev) is None
    assert cur["prediction"]["prob_up"] == 0.40


def test_same_target_chains():
    prev = _rec(prob=0.62, spot=732.91)
    prev["horizon"] = {"target_et": "2026-12-23T16:00:00-05:00"}
    cur = _rec(prob=0.40, created="2026-12-23T12:36:52", spot=733.47,
               conf="low")
    cur["horizon"] = {"target_et": "2026-12-23T16:00:00-05:00"}
    assert stability.stabilize_prob(cur, prev=prev) is not None


def test_future_predecessor_rejected(tmp_path, monkeypatch):
    # a "previous" record newer than the current one is not a predecessor
    # (this happened in replay: disk lookup found the day's LAST record)
    prev = _rec(prob=0.62, created="2026-12-23T15:33:00")
    cur = _rec(prob=0.40, created="2026-12-23T12:14:00")
    assert stability.stabilize_prob(cur, prev=prev) is None
    assert cur["prediction"]["prob_up"] == 0.40


def test_other_symbol_does_not_chain():
    prev = _rec(prob=0.99, spot=730.0)
    prev["symbol"] = "SPY"
    cur = _rec(prob=0.40, created="2026-12-23T12:36:52", spot=733.47)
    assert stability.stabilize_prob(cur, prev=prev) is None


# ---------------------------------------------------------------- disk lookup

def test_previous_record_lookup(tmp_path, monkeypatch):
    from datetime import datetime
    today = f"{datetime.now():%Y%m%d}"
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    (tmp_path / "scorecard.json").write_text(json.dumps({"symbol": "^XSP"}))
    (tmp_path / f"SPY_{today}_110000.json").write_text(json.dumps(
        _rec(prob=0.99, created="2026-12-23T11:00:00", spot=700)))
    (tmp_path / f"^XSP_{today}_121436.json").write_text(json.dumps(
        _rec(prob=0.62, created="2026-12-23T12:14:36")))
    (tmp_path / f"^XSP_{today}_124402.json").write_text(json.dumps(
        _rec(prob=0.58, created="2026-12-23T12:44:02")))
    prev = stability._previous_record("^XSP")
    assert prev is not None
    assert prev["created_at"] == "2026-12-23T12:44:02"  # latest, not scorecard


def test_previous_record_ignores_ancient_files(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    old = _rec(prob=0.62, created="2026-01-05T12:00:00")
    (tmp_path / "^XSP_20260105_120000.json").write_text(json.dumps(old))
    assert stability._previous_record("^XSP") is None  # stale by filename date


def test_previous_record_target_filter(tmp_path, monkeypatch):
    from datetime import datetime
    today = f"{datetime.now():%Y%m%d}"
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    close = _rec(prob=0.62, created="2026-12-23T12:14:36")
    close["horizon"] = {"target_et": "2026-12-23T16:00:00-05:00"}
    short = _rec(prob=0.95, created="2026-12-23T12:44:02")
    short["horizon"] = {"target_et": "2026-12-23T13:15:00-05:00"}
    (tmp_path / f"^XSP_{today}_121436.json").write_text(json.dumps(close))
    (tmp_path / f"^XSP_{today}_124402.json").write_text(json.dumps(short))
    prev = stability._previous_record("^XSP", "2026-12-23T16:00:00-05:00")
    assert prev is not None
    assert prev["created_at"] == "2026-12-23T12:14:36"  # close-target, not 13:15


def test_stabilized_record_replay_uses_raw(tmp_path, monkeypatch):
    # a stored record that was already stabilized upstream carries prob_up_raw;
    # replaying it must blend from the RAW sample, never double-smooth
    prev = _rec(prob=0.62, spot=732.91)
    cur = _rec(prob=0.48, created="2026-12-23T12:36:52", spot=733.47,
               conf="low")
    cur["prediction"]["prob_up_raw"] = 0.40  # production stabilized 0.40 -> 0.48
    block = stability.stabilize_prob(cur, prev=prev)
    assert block is not None
    assert block["raw"] == 0.40             # input is the sampled prob
    assert cur["prediction"]["prob_up_raw"] == 0.40

# ------------------------------------------------- measured sample spread (multi-sample)
# When a borderline read is re-sampled, the spread of the draws is a MEASURED
# confidence signal: the more the model disagrees with itself, the harder the
# read shrinks toward the prior — continuously, through the same alpha the
# auto-tuner learns, not a new gate.

def test_sample_spread_shrinks_harder_toward_prior():
    prev = _rec(prob=0.62, spot=732.91)
    lo = _rec(prob=0.40, created="2026-12-23T12:36:52", spot=733.47, conf="medium")
    hi = _rec(prob=0.40, created="2026-12-23T12:36:52", spot=733.47, conf="medium")
    lo["sampling"] = {"prob_spread": 0.02}   # samples agree
    hi["sampling"] = {"prob_spread": 0.30}   # samples disagree
    stability.stabilize_prob(lo, prev=prev)
    stability.stabilize_prob(hi, prev=prev)
    # raw 0.40 sits BELOW the 0.62 prior: harder shrinkage pulls the read UP
    # toward the prior, so the high-spread read lands higher
    assert hi["prediction"]["prob_up"] > lo["prediction"]["prob_up"]
    assert hi["prob_stabilization"]["spread_factor"] < \
           lo["prob_stabilization"]["spread_factor"]


def test_spread_factor_is_floored():
    prev = _rec(prob=0.62, spot=732.91)
    cur = _rec(prob=0.40, created="2026-12-23T12:36:52", spot=733.47, conf="medium")
    cur["sampling"] = {"prob_spread": 0.90}   # extreme disagreement
    block = stability.stabilize_prob(cur, prev=prev)
    assert block["spread_factor"] == pytest.approx(stability.SPREAD_FLOOR)
    assert block["alpha"] > 0                 # a read is never fully discarded


def test_no_spread_leaves_factor_neutral():
    prev = _rec(prob=0.62, spot=732.91)
    cur = _rec(prob=0.40, created="2026-12-23T12:36:52", spot=733.47, conf="medium")
    block = stability.stabilize_prob(cur, prev=prev)   # single-sample read
    assert block["prob_spread"] is None
    assert block["spread_factor"] == pytest.approx(1.0)
