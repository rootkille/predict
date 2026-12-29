"""Session-plan layer tests.

Future slots get a CONDITIONAL plan — structural lean + trigger + drift
scenario + the latest LLM scenario section — never a verdict. These pin:
  * the lean/trigger derivation from live levels (and its fallbacks)
  * the scenario math (sign-correct, conditional, degrades to None)
  * the board merge (plan rows only where no verdict exists)
  * the LLM scenario read: parse sanitization, briefing content, and the
    analyze() wiring contract — a separate call that never touches the
    primary verdict, and degrades silently when it fails.
"""
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from predict import (adaptive, analyze as analyze_mod, config, data as data_mod,
                     features as feat_mod, llm, options, quality, scoring,
                     session, signals, telegram, validate)
from predict.session import ET

SLOT_1030 = {"start": "10:30", "end": "11:00",
             "end_et": "2026-12-24T11:00:00-05:00", "sigma_pct": 0.178}
NOW_1005 = datetime(2026, 12, 24, 10, 5, tzinfo=ET)


# ---------------------------------------------------------------- plan_row

def test_plan_row_lean_and_trigger_from_vwap():
    pi = {"drift_pts": None, "as_of": None, "llm_plan": {}}
    up = session.plan_row(SLOT_1030, {"last": 741.5, "vwap": 740.2}, pi,
                          NOW_1005, None)
    assert up["lean"] == "up" and "above VWAP 740.2" in up["trigger"]
    dn = session.plan_row(SLOT_1030, {"last": 739.0, "vwap": 740.2}, pi,
                          NOW_1005, None)
    assert dn["lean"] == "down" and "below VWAP 740.2" in dn["trigger"]


def test_plan_row_falls_back_to_prev_close_then_gives_up():
    pi = {"drift_pts": None, "as_of": None, "llm_plan": {}}
    row = session.plan_row(SLOT_1030, {"last": 741.5, "prev_close": 737.8},
                           pi, NOW_1005, None)
    assert row["lean"] == "up" and "prev close 737.8" in row["trigger"]
    empty = session.plan_row(SLOT_1030, {}, pi, NOW_1005, None)
    assert empty["lean"] is None and empty["trigger"] is None


def test_plan_row_scenario_probability_is_sign_correct_and_conditional():
    pi_up = {"drift_pts": 1.5, "as_of": "10:01", "llm_plan": {}}
    row = session.plan_row(SLOT_1030, {"last": 741.5}, pi_up, NOW_1005, 15.0)
    assert row["p_up_if_persists"] > 0.5          # up-drift -> leans up
    assert row["drift_sigma"] == pytest.approx(1.5 / (741.5 * 0.00178), abs=0.01)
    pi_dn = {"drift_pts": -1.5, "as_of": "10:01", "llm_plan": {}}
    row = session.plan_row(SLOT_1030, {"last": 741.5}, pi_dn, NOW_1005, 15.0)
    assert row["p_up_if_persists"] < 0.5
    none = session.plan_row(SLOT_1030, {"last": 741.5},
                            {"drift_pts": None, "llm_plan": {}}, NOW_1005, 15.0)
    assert none["p_up_if_persists"] is None and none["drift_sigma"] is None


def test_plan_row_never_carries_a_verdict_and_passes_llm_scenario():
    llm_entry = {"slot": "10:30", "lean": "up", "condition": "holds VWAP",
                 "p_up": 0.56, "confidence": "medium"}
    pi = {"drift_pts": None, "as_of": "10:01", "llm_plan": {"10:30": llm_entry}}
    row = session.plan_row(SLOT_1030, {"last": 741.5}, pi, NOW_1005, None)
    assert row["llm"] == llm_entry
    assert "action" not in row and "side" not in row   # no verdict, ever
    other = session.plan_row({"start": "11:00", "end": "11:30",
                              "end_et": "2026-12-24T11:30:00-05:00"},
                             {"last": 741.5}, pi, NOW_1005, None)
    assert other["llm"] is None                        # slot-specific


# ---------------------------------------------------------------- board merge

REC_0930 = {
    "created_at": "2026-12-24T09:31:00",
    "horizon": {"target_et": "2026-12-24T10:01:00"},
    "prediction": {"direction": "up", "prob_up": 0.63,
                   "point_prediction": 739.5, "confidence": "medium"},
    "snapshot_at_analysis": {"spot": 737.84},
    "options_signal": {"action": "SKIP"},
}
REC_1000 = {
    "created_at": "2026-12-24T10:01:00",
    "horizon": {"target_et": "2026-12-24T10:31:00"},
    "prediction": {"direction": "down", "prob_up": 0.45,
                   "point_prediction": 741.0, "confidence": "low"},
    "snapshot_at_analysis": {"spot": 741.2},
    "options_signal": {"action": "SKIP", "premium_x100": 45.0},
    "session_plan": {"slots": [{"slot": "10:30", "lean": "up",
                                "condition": "holds above VWAP 740.2",
                                "p_up": 0.56, "confidence": "medium"}],
                     "created_at": "2026-12-24T10:01:00"},
}


@pytest.fixture
def board_stub(monkeypatch):
    monkeypatch.setattr(session, "annual_sigma_pct", lambda sym: (15.0, "test"))
    monkeypatch.setattr(session, "levels", lambda sym, today=None: {
        "prev_close": 737.8, "last": 741.5, "vwap": 740.2, "open": 739.5})
    monkeypatch.setattr(session, "_today_records", lambda sym: [REC_0930, REC_1000])
    monkeypatch.setattr(quality, "minute_bars", lambda sym, period="1d": None)
    monkeypatch.setattr(adaptive, "summary", lambda sym=None, t=None: {})


def test_board_fills_future_slots_with_plans_not_verdicts(board_stub):
    b = session.board("^XSP", NOW_1005)
    by_start = {s["start"]: s for s in b["slots"]}
    # slots whose cron already fired keep their verdict and get NO plan
    assert by_start["09:30"].get("prediction") and "plan" not in by_start["09:30"]
    assert by_start["10:00"].get("prediction") and "plan" not in by_start["10:00"]
    # future slots: plan, no verdict
    later = by_start["10:30"]
    assert later.get("plan") and not later.get("prediction")
    pl = later["plan"]
    # price is above VWAP but the drift points down: the arrow is withheld
    assert pl["lean"] is None and pl["structure"] == "up"
    assert "VWAP 740.2" in pl["trigger"]
    assert pl["drift_pts"] == -0.2            # latest run: 741.0 - 741.2
    assert pl["as_of"] == "10:01"
    assert pl["p_up_if_persists"] < 0.5       # negative drift scenario
    assert pl["llm"]["p_up"] == 0.56          # LLM scenario rides along
    assert "action" not in pl                 # still no verdict in a plan
    # every unopened slot is filled
    assert all(by_start[t].get("plan") for t in ("10:30", "11:00", "11:30",
                                                 "12:00", "12:30"))


def test_board_plan_degrades_with_no_records(board_stub, monkeypatch):
    monkeypatch.setattr(session, "_today_records", lambda sym: [])
    b = session.board("^XSP", NOW_1005)
    pl = next(s for s in b["slots"] if s["start"] == "10:30")["plan"]
    assert pl["lean"] == "up"                 # levels still give the lean
    assert pl["drift_pts"] is None and pl["llm"] is None
    assert pl["p_up_if_persists"] is None


# ---------------------------------------------------------------- row numbers
#
# Every row carries its own numbers: verdict rows the price target + $/ct
# sizing; plan rows the scenario level + drift $/ct; every slot the concrete
# 1σ band + priced $/ct. The repeated session-level trigger lives in the
# legend, not on every row.

def test_plan_row_target_and_usd_are_slot_specific():
    pi = {"drift_pts": 1.5, "as_of": "10:01", "llm_plan": {}}
    late = {"start": "11:30", "end": "12:00",
            "end_et": "2026-12-24T12:00:00-05:00", "sigma_pct": 0.15}
    early = session.plan_row(SLOT_1030, {"last": 741.5}, pi, NOW_1005, 15.0)
    late_row = session.plan_row(late, {"last": 741.5}, pi, NOW_1005, 15.0)
    # scenario level: anchor + drift × (minutes-to-end / 30) — grows per slot
    assert early["target"] == pytest.approx(741.5 + 1.5 * 55 / 30, abs=0.01)
    assert late_row["target"] == pytest.approx(741.5 + 1.5 * 115 / 30, abs=0.01)
    assert late_row["target"] > early["target"]        # unique, not repeated
    # gross $/contract of one slot's drift (signed)
    assert early["usd_drift"] == 150
    neg = session.plan_row(SLOT_1030, {"last": 741.5},
                           {"drift_pts": -0.4, "llm_plan": {}}, NOW_1005, 15.0)
    assert neg["usd_drift"] == -40
    none = session.plan_row(SLOT_1030, {"last": 741.5},
                            {"drift_pts": None, "llm_plan": {}}, NOW_1005, 15.0)
    assert none["target"] is None and none["usd_drift"] is None


def test_board_slots_carry_band_and_usd(board_stub):
    b = session.board("^XSP", NOW_1005)
    bands = set()
    for s in b["slots"]:
        if s["status"] == "done" or s["band_source"] == "issued":
            continue                                # frozen: see test_fix_spec
        lo, hi = s["band"]
        assert lo < 741.5 < hi                      # anchored on last
        assert s["usd_band"] == round(s["sigma_pts"] * 100)
        bands.add(tuple(s["band"]))
    assert len(bands) >= 3                          # U-weighted: not one number for all


def test_verdict_rows_carry_target_and_sizing(board_stub):
    b = session.board("^XSP", NOW_1005)
    by_start = {s["start"]: s for s in b["slots"]}
    pr = by_start["10:00"]["prediction"]
    assert pr["point"] == 741.0                     # the price-target number
    assert pr["move_usd"] == -20                    # (741.0 − 741.2) × 100
    assert pr["premium_x100"] == 45.0               # $/contract cost basis


# ---------------------------------------------------------------- scenario parse

def test_parse_scenarios_sanitizes():
    valid = ["10:30", "11:00"]
    good = {"slots": [
        {"slot": "10:30", "lean": "up", "condition": "holds VWAP",
         "p_up": 0.56, "confidence": "medium"},
        {"slot": "99:99", "lean": "up", "condition": "x", "p_up": 0.9},  # unknown
        {"slot": "11:00", "lean": "sideways", "condition": "x", "p_up": 0.5},  # bad lean
        {"slot": "11:00", "lean": "down", "condition": "x", "p_up": 1.7},  # clamp
        {"slot": "11:00", "lean": "neutral", "condition": "x", "p_up": "abc"},  # default
    ]}
    out = analyze_mod.parse_scenarios("```json\n" + json.dumps(good) + "\n```", valid)
    slots = [o["slot"] for o in out]
    assert "99:99" not in slots and slots.count("11:00") == 2
    assert out[0]["p_up"] == 0.56
    assert any(o["p_up"] == 1.0 for o in out)          # clamped
    assert any(o["p_up"] == 0.5 for o in out)          # defaulted
    assert all(o["lean"] in ("up", "down", "neutral") for o in out)


def test_parse_scenarios_returns_none_on_garbage():
    assert analyze_mod.parse_scenarios("no json here", ["10:30"]) is None
    assert analyze_mod.parse_scenarios("```json\n{broken\n```", ["10:30"]) is None
    assert analyze_mod.parse_scenarios('```json\n{"slots": []}\n```', ["10:30"]) is None


def test_scenario_briefing_carries_levels_slots_and_guardrail():
    lv = {"last": 741.5, "vwap": 740.2, "opening_range": [739.3, 742.1],
          "bars_source": "bridged:SPY"}
    collected = {"quote": {"last_price": 741.5, "market_state": "REGULAR"}}
    sb = analyze_mod.build_scenario_briefing(
        "^XSP", collected, lv, [{"start": "10:30", "end": "11:00"}],
        {"direction": "up", "prob_up": 0.63, "point_prediction": 742.0})
    assert "10:30–11:00" in sb
    assert "vwap: 740.2" in sb and "bridged:SPY" in sb
    assert "do NOT repeat it" in sb          # the guardrail is in the prompt
    assert "Never output CALL/PUT/SKIP" in analyze_mod.SCENARIO_SYSTEM_PROMPT


# ---------------------------------------------------------------- analyze wiring

FIXED_FEATS = {
    "spot": 735.0, "previous_close": 731.0, "horizon_sigma_pct": 0.30,
    "vol_proxies": {"^VIX1D": 15.0, "^TNX": 4.3}, "vol_source": "VIX1D",
    "vol_annual_pct": 15.0, "intraday_factor": 1.0,
}
FIXED_HZ = {"label": "in 30 min", "target_et": "2026-12-24T10:30:00-05:00",
            "minutes_ahead": 30, "trading_minutes_ahead": 30,
            "trading_days_ahead": 0.077, "intraday_factor": 1.0}
SCEN_SLOTS = [{"start": "10:00", "end": "10:30"},
              {"start": "10:30", "end": "11:00"},
              {"start": "11:00", "end": "11:30"}]
SCEN_REPLY = "```json\n" + json.dumps({"slots": [
    {"slot": "10:00", "lean": "up", "condition": "holds above VWAP 740.2",
     "p_up": 0.56, "confidence": "medium"},
    {"slot": "10:30", "lean": "neutral", "condition": "no clear structure",
     "p_up": 0.5, "confidence": "low"},
]}) + "\n```"


class _FakeDT(datetime):
    """Pins the pipeline clock to 10:05 ET so wiring tests are time-independent."""
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 12, 24, 10, 5, tzinfo=tz) if tz \
            else datetime(2026, 12, 24, 10, 5)


def _primary_reply(prob):
    obj = {"point_prediction": 736.0,
           "direction": "up" if prob >= 0.5 else "down",
           "prob_up": prob, "confidence": "medium",
           "range_85": [730.0, 742.0]}
    return "```json\n" + json.dumps(obj) + "\n```"


@pytest.fixture
def plan_stub(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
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
    monkeypatch.setattr(options, "enabled", lambda: False)
    monkeypatch.setattr(llm, "detect_model", lambda: "test-model")
    monkeypatch.setattr(analyze_mod, "build_briefing", lambda *a, **k: "briefing")
    monkeypatch.setattr(analyze_mod, "_store", lambda rec: tmp_path / "rec.json")
    # session-plan surface: fixed clock, fixed remaining slots, fixed levels
    monkeypatch.setattr(analyze_mod, "datetime", _FakeDT)
    monkeypatch.setattr(session, "session_slots", lambda now=None: list(SCEN_SLOTS))
    monkeypatch.setattr(session, "levels", lambda sym, today=None: {
        "last": 735.0, "vwap": 734.0})


def _chat(monkeypatch, scen_reply=SCEN_REPLY):
    calls = []

    def fake_chat(system, user, temperature=0.3, max_tokens=8192, seed=None):
        kind = "scenario" if "session planner" in system else "primary"
        calls.append({"kind": kind, "temperature": temperature, "seed": seed})
        return scen_reply if kind == "scenario" else _primary_reply(0.75)

    monkeypatch.setattr(llm, "chat", fake_chat)
    return calls


def test_analyze_attaches_session_plan_without_touching_the_verdict(plan_stub, monkeypatch):
    calls = _chat(monkeypatch)
    rec = analyze_mod.analyze("^XSP", "30m", mode="live")
    kinds = [c["kind"] for c in calls]
    assert kinds[0] == "primary" and kinds[-1] == "scenario"
    assert kinds.count("scenario") == 1              # single sample, no re-reads
    assert rec["prediction"]["prob_up"] == 0.75      # primary untouched
    sp = rec["session_plan"]
    assert len(sp["slots"]) == 2                     # the 11:00 entry was dropped
    assert sp["slots"][0] == {"slot": "10:00", "lean": "up",
                              "condition": "holds above VWAP 740.2",
                              "p_up": 0.56, "confidence": "medium"}
    assert "ungraded" in sp["provenance"]


def test_scenario_call_follows_audit_contract(plan_stub, monkeypatch):
    calls = _chat(monkeypatch)
    monkeypatch.setattr(config, "AUDIT_SEED", 777)
    analyze_mod.analyze("^XSP", "30m", mode="audit")
    scen = [c for c in calls if c["kind"] == "scenario"][0]
    assert scen["temperature"] == 0.0 and scen["seed"] == 777


def test_scenario_failure_degrades_silently(plan_stub, monkeypatch):
    calls = _chat(monkeypatch, scen_reply="the model said something else entirely")
    rec = analyze_mod.analyze("^XSP", "30m", mode="live")
    assert "session_plan" not in rec                 # no plan …
    assert rec["prediction"]["prob_up"] == 0.75      # … and no taint on the verdict
