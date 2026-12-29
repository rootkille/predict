"""End-to-end wiring of the determinism layer through analyze():
  * audit mode  -> greedy decoding (temperature 0) + fixed seed, no re-sampling
  * live mode   -> temperature sampling; conditional re-reads fire ONLY on a
                   borderline read; a decisive read pays one sample
  * every record carries a snapshot fingerprint + sampling provenance

The whole external I/O surface is stubbed so these assert the WIRING, not the
market data."""
import json

import pytest

from predict import (adaptive, analyze as analyze_mod, config, data as data_mod,
                     features as feat_mod, llm, options, quality, scoring,
                     session, signals, telegram, validate)
from predict import stability  # noqa: F401  (imported so its module state is real)

FIXED_FEATS = {
    "spot": 735.0, "previous_close": 731.0, "horizon_sigma_pct": 0.30,
    "vol_proxies": {"^VIX1D": 15.0, "^TNX": 4.3}, "vol_source": "VIX1D",
    "vol_annual_pct": 15.0, "intraday_factor": 1.0,
}
FIXED_HZ = {"label": "in 30 min", "target_et": "2026-12-24T10:30:00-05:00",
            "minutes_ahead": 30, "trading_minutes_ahead": 30,
            "trading_days_ahead": 0.077, "intraday_factor": 1.0}


def _reply(prob):
    obj = {"point_prediction": 736.0,
           "direction": "up" if prob >= 0.5 else "down",
           "prob_up": prob, "confidence": "medium",
           "range_85": [730.0, 742.0]}
    return "```json\n" + json.dumps(obj) + "\n```"


@pytest.fixture
def stub(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)   # empty -> no predecessor
    monkeypatch.setattr(data_mod, "collect_all", lambda sym: {
        "quote": {"last_price": 735.0, "previous_close": 731.0, "open": 733.0,
                  "day_high": 736.0, "day_low": 732.0, "recent_closes_1mo": []},
        "news_velocity": {"burst": False, "verdict": "calm"}})
    monkeypatch.setattr(quality, "full_quality_report", lambda sym: None)
    monkeypatch.setattr(quality, "reconcile_prev_close", lambda s, pc, h: (None, []))
    monkeypatch.setattr(feat_mod, "parse_horizon", lambda h, now=None: dict(FIXED_HZ))
    monkeypatch.setattr(feat_mod, "compute_features", lambda data, hz: dict(FIXED_FEATS))
    monkeypatch.setattr(signals, "enrich", lambda s, f, h: {})
    monkeypatch.setattr(adaptive, "apply_to_feats", lambda f, s: {})
    monkeypatch.setattr(adaptive, "apply_to_prediction", lambda p, s, t=None: p)
    monkeypatch.setattr(adaptive, "summary", lambda s=None, t=None: {})
    monkeypatch.setattr(scoring, "score_all", lambda: None)
    monkeypatch.setattr(scoring, "calibration_stats", lambda **k: {})
    monkeypatch.setattr(scoring, "bias_correction", lambda s, t: None)
    monkeypatch.setattr(validate, "validate", lambda parsed, feats: (parsed, []))
    monkeypatch.setattr(telegram, "notify_prediction", lambda rec, fname: None)
    monkeypatch.setattr(options, "maybe_open", lambda rec, fname=None: None)
    monkeypatch.setattr(options, "_open_position", lambda sym, now=None: None)
    monkeypatch.setattr(options, "enabled", lambda: True)
    monkeypatch.setattr(options, "_cfg", lambda: {
        "enabled": True, "call_min_prob": 0.60, "put_max_prob": 0.40,
        "flip_margin": 0.10, "min_move_pct": 0.15, "max_vix1d": 30.0,
        "cost_pct": 20.0})
    monkeypatch.setattr(llm, "detect_model", lambda: "test-model")
    monkeypatch.setattr(analyze_mod, "build_briefing", lambda *a, **k: "briefing")
    monkeypatch.setattr(analyze_mod, "_store", lambda rec: tmp_path / "rec.json")
    # the session-plan scenario read is orthogonal to this suite (which pins
    # the PRIMARY chain's determinism): disable it so llm.chat call counts
    # stay clock-independent. It gets its own wiring tests in
    # test_session_plan.py.
    monkeypatch.setattr(session, "session_slots", lambda now=None: [])
    # keep the stability chain real but inert: empty DATA_DIR -> no predecessor
    return None


def _chat(monkeypatch, probs):
    calls = []

    def fake_chat(system, user, temperature=0.3, max_tokens=8192, seed=None):
        calls.append({"temperature": temperature, "seed": seed})
        prob = probs[len(calls) - 1] if len(calls) <= len(probs) else probs[-1]
        return _reply(prob)

    monkeypatch.setattr(llm, "chat", fake_chat)
    return calls


def test_audit_mode_is_greedy_and_seeded(stub, monkeypatch):
    calls = _chat(monkeypatch, [0.62])
    monkeypatch.setattr(config, "AUDIT_SEED", 12345)
    rec = analyze_mod.analyze("^XSP", "30m", mode="audit")
    assert len(calls) == 1                      # no re-sampling in audit mode
    assert calls[0]["temperature"] == 0.0       # greedy
    assert calls[0]["seed"] == 12345            # reproducible
    assert rec["llm_temperature"] == 0.0
    assert rec["llm_seed"] == 12345


def test_live_borderline_read_triggers_resampling(stub, monkeypatch):
    # 0.62 sits within 0.05 of the 0.60 CALL boundary -> noise could flip it
    calls = _chat(monkeypatch, [0.62, 0.58, 0.61])
    rec = analyze_mod.analyze("^XSP", "30m", mode="live")
    assert len(calls) == 3                      # 1 initial + 2 re-reads
    assert calls[0]["temperature"] == pytest.approx(0.3)
    assert rec["sampling"]["resampled"] is True
    assert rec["sampling"]["n_samples"] == 3
    assert rec["sampling"]["prob_spread"] == pytest.approx(0.04)  # 0.62 - 0.58


def test_live_decisive_read_pays_one_sample(stub, monkeypatch):
    calls = _chat(monkeypatch, [0.75])          # clear CALL, far from boundary
    rec = analyze_mod.analyze("^XSP", "30m", mode="live")
    assert len(calls) == 1
    assert rec["sampling"]["resampled"] is False
    assert rec["sampling"]["n_samples"] == 1


def test_record_carries_fingerprint_and_provenance(stub, monkeypatch):
    _chat(monkeypatch, [0.75])
    rec = analyze_mod.analyze("^XSP", "30m", mode="live")
    assert rec.get("snapshot_hash")
    assert len(rec["snapshot_hash"]) == 16
    assert "sampling" in rec
    assert rec["llm_temperature"] == pytest.approx(0.3)
    assert rec["llm_seed"] is None              # live mode is unseeded


def test_stored_verdict_replays_clean(stub, monkeypatch):
    """A freshly produced record must replay to the SAME verdict — the
    determinism contract holds end to end."""
    from predict import replay
    _chat(monkeypatch, [0.75])
    rec = analyze_mod.analyze("^XSP", "30m", mode="live")
    assert rec.get("options_signal")            # verdict was produced
    result = replay.replay_verdict(rec)
    assert result["match"] is True


# ------------------------------------------------- the burst composition ask

def test_burst_briefing_demands_a_composition_read():
    """The options gate releases an IV-crush block only on a `low_information`
    classification, and reads nothing else. Across the 21 stored analyses that
    reported a burst the model emitted news_burst_class on ZERO of them, so the
    gate blocked 21 times out of 21 on "composition unverified" and the release
    could never fire. The ask has to be on the page at the point the cluster is
    counted, not only in the schema a hundred lines up."""
    burst = analyze_mod.build_briefing(
        "^XSP", {"news_velocity": {"burst": True, "verdict": "BURST: 21 in 60"},
                 "news": []}, FIXED_FEATS)
    assert "REQUIRED in the JSON below" in burst
    assert "news_burst_class" in burst
    assert "low_information" in burst

    calm = analyze_mod.build_briefing(
        "^XSP", {"news_velocity": {"burst": False, "verdict": "quiet tape"},
                 "news": []}, FIXED_FEATS)
    assert "REQUIRED in the JSON below" not in calm


def test_prompt_schema_marks_the_class_mandatory():
    """And the schema itself no longer calls it conditional — "ONLY when ...
    Otherwise not_bursting" is what the model read as permission to drop it."""
    src = analyze_mod.SYSTEM_PROMPT if hasattr(analyze_mod, "SYSTEM_PROMPT") else ""
    assert "ALWAYS emit this key" in src
