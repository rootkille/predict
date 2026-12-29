"""Auto-tuner for the prob-stabilizer's trust parameter α.

The stabilizer blends the fresh LLM read with the accumulated prior:
    stab = α·raw + (1−α)·prior
α is the one knob that decides how much noise the system absorbs vs how
fast it trusts genuinely new information. Hand-picking it is guessing;
the graded record stream measures it instead.

OBJECTIVE — every prediction that was stabilized carries BOTH probs
(raw in prob_up_raw, stabilized in prob_up) and grades against the same
outcome, so each pass yields a paired comparison:

    delta = Brier(raw) − Brier(stabilized)
    delta > 0  -> the prior carries information the fresh sample dilutes
                  -> smooth MORE (α down)
    delta < 0  -> the fresh read has signal the smoothing destroys
                  -> trust it MORE (α up)

CONTROLLER — same guardrails as the adaptive band/σ controller:
  * EWMA of delta (rate 0.15) so one lucky/unlucky sample can't move α
  * move only when |EWMA| exceeds a deadband AND n >= MIN_N
  * multiplicative steps, cooldown between moves (overshoot damper)
  * hard clamps [ALPHA_MIN, ALPHA_MAX]
  * settle detection: QUIET_SETTLE consecutive quiet updates => "settled"
  * every move written to an auditable history with its reason

Global, not per-symbol: sampler noise is a property of the model, and
per-symbol buckets would overfit on 30-min samples. The verdict-layer
thresholds are a different timescale — those are validated by the paper
loop (n>=30), not by this tuner.
"""
from __future__ import annotations

import json
from datetime import datetime

from zoneinfo import ZoneInfo

from . import atomicio, config

ET = ZoneInfo("America/New_York")
STATE = config.DATA_DIR / "tuning_state.json"

# ---- controller tunables (deliberately conservative) ----
ALPHA_DEFAULT = 0.35        # neutral prior — mirrors stability.ALPHA_BASE
ALPHA_MIN, ALPHA_MAX = 0.15, 0.90
EWMA_RATE = 0.15            # delta smoothing
DEADBAND = 0.005            # |EWMA delta| below this = smoothing is fine
STEP = 0.05                 # multiplicative move when outside deadband
MIN_N = 50                  # paired samples before the first move
ONE_MOVE_A_DAY = True
COOLDOWN = 2                # samples skipped after a move (damper)
QUIET_SETTLE = 12           # consecutive quiet updates => settled
HISTORY_LEN = 30

DEFAULT_STATE = {
    "alpha_base": ALPHA_DEFAULT,
    "n": 0,
    "ewma_delta": 0.0,
    "since_move": 0,        # samples since the last α move
    "quiet": 0,             # consecutive quiet updates
    "settled": False,
    "sum_raw": 0.0,         # running Brier sums for the display
    "sum_stab": 0.0,
    "history": [],          # newest last: {ts, from, to, reason}
}


def _fresh() -> dict:
    return json.loads(json.dumps(DEFAULT_STATE))


def _empty() -> dict:
    return _fresh()


def _complete(st: dict) -> dict:
    for k, v in DEFAULT_STATE.items():
        st.setdefault(k, json.loads(json.dumps(v)))
    return st


def _load() -> dict:
    """A torn tuner file is quarantined, not reset: the learned α history is
    evidence, and silently starting over hides that it was lost."""
    st = atomicio.read_json_or_default(STATE, _empty())
    if not isinstance(st, dict):
        atomicio.quarantine(STATE, "expected a JSON object")
        return _empty()
    return _complete(st)


def _save(st: dict) -> None:
    st["history"] = st.get("history", [])[-HISTORY_LEN:]
    atomicio.write_json(STATE, st)


def update(fn) -> dict:
    """Locked read-modify-write of the tuner state.

    The old load-then-save let two writers (the app thread and a script) each
    persist a stale copy of the other's history."""

    def _apply(st: dict) -> dict:
        return _complete(fn(_complete(st)))

    return atomicio.update_json(STATE, _apply, _empty())


def current_alpha() -> float:
    """The learned α-base the stabilizer should use right now."""
    try:
        a = float(_load().get("alpha_base", ALPHA_DEFAULT))
        return min(max(a, ALPHA_MIN), ALPHA_MAX)
    except Exception:
        return ALPHA_DEFAULT


def update_from_score(score: dict) -> dict:
    """ONE tuning step from a freshly scored record. Needs the paired
    Briers (brier_raw vs brier) that scoring.score_record attaches when
    the prediction was stabilized. No-op (and no state write) when the
    pair is missing. Never raises."""
    try:
        b_raw, b_stab = score.get("brier_raw"), score.get("brier")
        if b_raw is None or b_stab is None:
            return {}
        delta = float(b_raw) - float(b_stab)   # > 0: stabilized wins
        st = _load()
        st["n"] += 1
        st["sum_raw"] = round(st["sum_raw"] + float(b_raw), 5)
        st["sum_stab"] = round(st["sum_stab"] + float(b_stab), 5)
        st["ewma_delta"] = round(
            (1 - EWMA_RATE) * st["ewma_delta"] + EWMA_RATE * delta, 5)
        st["since_move"] += 1
        changes = {"delta": round(delta, 4), "ewma": st["ewma_delta"],
                   "n": st["n"]}

        old = float(st["alpha_base"])
        today = datetime.now(ET).date().isoformat()
        may_move = (st["n"] >= MIN_N and abs(st["ewma_delta"]) > DEADBAND
                    and st["since_move"] > COOLDOWN
                    and not (ONE_MOVE_A_DAY and st.get("moved_on") == today))   # at most one a day
        if may_move:
            new = old * (1 - STEP) if st["ewma_delta"] > 0 else old * (1 + STEP)
            new = round(min(max(new, ALPHA_MIN), ALPHA_MAX), 4)
            if abs(new - old) > 1e-4:
                st["alpha_base"] = new
                st["since_move"] = 0
                st["moved_on"] = today
                st["quiet"] = 0
                st["settled"] = False
                winner = "stabilized" if st["ewma_delta"] > 0 else "raw"
                st.setdefault("history", []).append({
                    "ts": datetime.now(ET).isoformat(timespec="seconds"),
                    "from": round(old, 4), "to": new,
                    "reason": (f"EWMA brier delta {st['ewma_delta']:+.4f} "
                               f"over n={st['n']} paired samples ({winner} "
                               f"winning) -> alpha {'more' if new < old else 'less'} smoothing"),
                })
                changes["alpha"] = f"{old:.3f} -> {new:.3f}"
        else:
            st["quiet"] += 1
            if st["quiet"] >= QUIET_SETTLE:
                if not st.get("settled"):
                    st["settled"] = True
                    changes["settled"] = True
        _save(st)
        return changes
    except Exception:
        return {}


def summary() -> dict:
    """Display payload (Settings/engine card + score_pass line)."""
    try:
        st = _load()
        n = st["n"]
        return {
            "alpha_base": current_alpha(),
            "n": n,
            "ewma_delta": st["ewma_delta"],
            "settled": bool(st.get("settled")),
            "avg_brier_raw": round(st["sum_raw"] / n, 4) if n else None,
            "avg_brier_stab": round(st["sum_stab"] / n, 4) if n else None,
            "alpha_trail": [h["to"] for h in st.get("history", [])[-10:]],
            "recent": st.get("history", [])[-5:],
            "bounds": [ALPHA_MIN, ALPHA_MAX],
        }
    except Exception:
        return {"alpha_base": ALPHA_DEFAULT, "n": 0, "settled": False,
                "error": "tuning state unreadable"}


def reset() -> dict:
    """Wipe learned α back to the neutral prior (Settings reset)."""
    fresh = _fresh()
    fresh["history"] = [{
        "ts": datetime.now(ET).isoformat(timespec="seconds"),
        "from": ALPHA_DEFAULT, "to": ALPHA_DEFAULT,
        "reason": "manual reset (Settings page)",
    }]
    _save(fresh)
    return summary()