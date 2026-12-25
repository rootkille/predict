"""Deterministic replay & audit: snapshot fingerprints and verdict
re-derivation. The fingerprint must be a property of the TAPE (not when the
analysis ran), and replay must flag pipeline drift instead of hiding it."""
import pytest

from predict import options, replay


@pytest.fixture
def default_cfg(monkeypatch):
    """Pin the verdict thresholds so replay is deterministic regardless of
    whatever settings.json happens to be on disk."""
    monkeypatch.setattr(options, "_cfg", lambda: {
        "enabled": True, "call_min_prob": 0.60, "put_max_prob": 0.40,
        "flip_margin": 0.10, "min_move_pct": 0.15, "max_vix1d": 30.0,
        "cost_pct": 20.0})


def _rec(prob=0.62, spot=735.0, sigma=0.30, vix1d=15.0, burst=False,
         created="2026-12-24T10:00:00", target="2026-12-24T10:30:00-05:00"):
    return {
        "symbol": "^XSP",
        "created_at": created,
        "horizon": {"target_et": target, "trading_minutes_ahead": 30},
        "snapshot_at_analysis": {"spot": spot, "sigma_pct": sigma,
                                 "previous_close": 731.0},
        "prediction": {"prob_up": prob, "direction": "up",
                       "point_prediction": round(spot * 1.001, 2),
                       "range_85": [round(spot * 0.997, 2), round(spot * 1.003, 2)]},
        "features": {"vol_proxies": {"^VIX1D": vix1d, "^TNX": 4.3}},
        "news_velocity": {"burst": burst},
    }


# ---------------------------------------------------------------- fingerprint

def test_fingerprint_is_deterministic():
    rec = _rec()
    assert replay.snapshot_fingerprint(rec) == replay.snapshot_fingerprint(rec)


def test_fingerprint_ignores_when_it_ran():
    """Same tape, different clock -> same fingerprint. The hash describes the
    MARKET STATE, not the analysis timestamp."""
    a = _rec(created="2026-12-24T10:00:00")
    b = _rec(created="2026-12-24T14:37:00")
    assert replay.snapshot_fingerprint(a) == replay.snapshot_fingerprint(b)


def test_fingerprint_changes_with_the_tape():
    assert replay.snapshot_fingerprint(_rec(spot=735.0)) != \
           replay.snapshot_fingerprint(_rec(spot=736.0))


def test_fingerprint_ignores_subpip_jitter():
    """Feed jitter below 4 decimals must not fork the fingerprint of one tape."""
    assert replay.snapshot_fingerprint(_rec(spot=735.0)) == \
           replay.snapshot_fingerprint(_rec(spot=735.00002))


def test_fingerprint_width():
    assert len(replay.snapshot_fingerprint(_rec())) == 16


# ---------------------------------------------------------------- verdict replay

def test_replay_matches_a_fresh_verdict(default_cfg):
    rec = _rec(prob=0.62)                       # CALL territory
    sig = options.evaluate(rec)
    rec["options_signal"] = sig
    result = replay.replay_verdict(rec)
    assert result["match"] is True
    assert result["recomputed"] == sig["action"]
    assert result["fingerprint"] == replay.snapshot_fingerprint(rec)


def test_replay_detects_drift_stale_verdict(default_cfg):
    """A record stored as CALL but whose prob is now a coin flip: the current
    gates would SKIP it. Replay must surface the mismatch, not rubber-stamp."""
    rec = _rec(prob=0.50)
    rec["options_signal"] = {"action": "CALL", "side": "CALL", "reasons": []}
    result = replay.replay_verdict(rec)
    assert result["match"] is False
    assert result["stored"] == "CALL"
    assert result["recomputed"] == "SKIP"


def test_replay_detects_event_gate_drift(default_cfg):
    """An old CALL aimed at a CPI morning would be blocked by the event gate
    that did not exist when the record was made — drift made visible."""
    rec = _rec(prob=0.70, created="2027-01-13T08:00:00",
               target="2027-01-13T08:30:00-05:00")
    rec["options_signal"] = {"action": "CALL", "side": "CALL", "reasons": []}
    result = replay.replay_verdict(rec)
    assert result["match"] is False
    assert result["recomputed"] == "SKIP"
    assert any("scheduled" in r for r in (result["recomputed_reasons"] or []))


def test_replay_exposes_its_inputs(default_cfg):
    rec = _rec(prob=0.62, spot=735.0)
    rec["options_signal"] = options.evaluate(rec)
    result = replay.replay_verdict(rec)
    assert result["inputs"]["prob_up"] == 0.62
    assert result["inputs"]["spot"] == 735.0
