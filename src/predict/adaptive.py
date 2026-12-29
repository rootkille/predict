"""Self-healing controller — the closed-loop calibration brain.

After every scored prediction, this module updates bounded correction
parameters so the system corrects its own systematic errors:

  1. BAND SCALE   — ACI-style (Gibbs & Candès 2021) multiplicative update on
     the 85%-band half-width: widen on misses (fast), tighten on hits (slow),
     asymmetric by design. Target miss rate = 15%.
  2. SIGMA SCALE  — EMA of realized-move / predicted-sigma ratio; fixes a
     systematically wrong vol estimate within days, not weeks.
  3. PROB BIAS    — online logistic step in logit space on prob_up; drives
     Brier down when confidence is systematically off (today's 0.95 lesson).
  4. DRIFT GUARD  — two-sided CUSUM on signed residuals; a regime shift
     triggers a temporary extra widening and a visible warning.

Guardrails (from the drift-detection literature — overfitting on small
samples is the #1 failure mode of self-correcting systems):
  * every multiplier is HARD-CAPPED
  * every learned parameter is SHRUNK toward its neutral prior (1.0 / 0.0)
    by n/(n+K), so early samples barely move the system
  * prob calibration only applies at n>=8; drift needs a defined scale
  * every update is written to an auditable history with its reason
"""
from __future__ import annotations

import json
import math
from datetime import datetime

from zoneinfo import ZoneInfo

from . import atomicio, config

ET = ZoneInfo("America/New_York")
STATE = config.DATA_DIR / "adaptive_state.json"
DEFAULT_SYMBOL = "^XSP"  # bucket used when no symbol is given (legacy/UI default)

# ---- tunables (deliberately conservative) ----
GAMMA_BAND = 0.08          # ACI learning rate on band scale
BAND_MIN, BAND_MAX = 0.75, 1.5
SIGMA_ALPHA = 0.25         # EMA rate for sigma scale
SIGMA_MIN, SIGMA_MAX = 0.6, 1.8
SIGMA_RATIO_CLIP = (0.4, 2.5)
PROB_LR = 0.15             # online logistic step
PROB_BIAS_CLIP = 1.2       # logit units
PROB_MIN_N = 8             # samples before prob bias is applied at all
SHRINK_K = 15              # shrinkage constant: applied = prior + (learned-prior)*n/(n+K)
CUSUM_K_SIGMAS = 0.4       # allowance before CUSUM accumulates
MU_RATE = 0.05             # slow reference-mean adaptation (fast adaptation
                           # absorbs gradual drift instead of flagging it)
CUSUM_H_SIGMAS = 4.0       # trigger threshold
DRIFT_EXTRA_WIDEN = 1.10   # +10% band width while drift is active
DRIFT_EXPIRY_UPDATES = 10  # drift stays "active" this many updates after trigger
HISTORY_LEN = 100
# Collect from the first grade, apply nothing before this many. On 2026-12-28
# nine grades moved the volatility scale from 0.89 to 0.61 inside an hour.
MIN_APPLY_N = 50
MAX_DAILY_STEP = 0.05      # applied values move at most 5% a day, after the close
SEEN_LEN = 2000            # outcome keys remembered, so none is counted twice
DAY_SUFFIX = "#DAY"        # longer horizons learn in their own bucket

DEFAULT_STATE = {
    "band_scale": 1.0,       # raw (pre-shrinkage) multiplier
    "sigma_scale": 1.0,
    "prob_bias": 0.0,        # logit-space shift on prob_up
    "n_band": 0,
    "n_sigma": 0,
    "n_prob": 0,
    "drift": {"cusum_pos": 0.0, "cusum_neg": 0.0, "mu": 0.0, "scale": None,
              "active": False, "updates_left": 0, "triggers": 0, "last_trigger": None},
    "history": [],           # newest last; each entry {ts, param, from, to, reason}
    "n_updates": 0,
    "applied": {"band": 1.0, "sigma": 1.0, "prob": 0.0},
    "applied_on": None,      # date of the last daily step
    "seen": [],
}


# ---------------------------------------------------------------- state

def _fresh_state() -> dict:
    # DEEP copy — a shallow dict() would share the nested "drift" dict with
    # the module-level default and leak mutations across loads.
    return json.loads(json.dumps(DEFAULT_STATE))


def _empty() -> dict:
    return {"version": 2, "symbols": {}}


def _migrate(raw: dict) -> dict:
    """Full v2 file: {"version": 2, "symbols": {SYM: <state>}}.

    Migrates a v1 flat state file into the DEFAULT_SYMBOL bucket."""
    if not isinstance(raw, dict):
        return _empty()
    if raw.get("version") == 2 and isinstance(raw.get("symbols"), dict):
        return raw
    # v1 (or unknown) → treat the flat state as the default symbol's bucket
    return {"version": 2, "symbols": {DEFAULT_SYMBOL: raw}}


def _load_all() -> dict:
    """A torn controller file is QUARANTINED, not reset.

    This file is the calibration evidence base — the sigma EMA, the prob-bias
    fit, the CUSUM history. The old loader returned an empty state on any
    parse error, so one truncated write looked exactly like "never learned
    anything", the controller started from neutral priors, and the next save
    wrote that over the real history with nothing logged."""
    return _migrate(atomicio.read_json_or_default(STATE, _empty()))


def _save_all(all_st: dict) -> None:
    atomicio.write_json(STATE, all_st)


def _key(symbol: str | None, tmin=None) -> str:
    """Bucket key. A 30-minute read and a day read are different questions, so
    past an hour of trading time the evidence goes to SYMBOL#DAY."""
    key = (symbol or DEFAULT_SYMBOL).upper()
    if tmin is not None and float(tmin) > 60 and not key.endswith(DAY_SUFFIX):
        key += DAY_SUFFIX
    return key


def _bucket(all_st: dict, symbol: str | None) -> dict:
    key = (symbol or DEFAULT_SYMBOL).upper()
    st = all_st["symbols"].get(key)
    if st is None:
        st = _fresh_state()
        all_st["symbols"][key] = st
    # fill any missing keys from defaults (schema evolution safety)
    for k, v in DEFAULT_STATE.items():
        st.setdefault(k, json.loads(json.dumps(v)))
    return st


def load_state(symbol: str | None = None) -> dict:
    """Per-symbol state bucket (default symbol when unspecified)."""
    all_st = _load_all()
    return _bucket(all_st, symbol)


def save_state(st: dict, symbol: str | None = None) -> None:
    """Persist one symbol's bucket.

    Read-modify-write in ONE locked transaction: the app thread's controller
    and the score_pass subprocess both update this file, and the old
    load-then-save let the later writer replace the whole file with its
    older read — dropping the other symbol's bucket, or the same bucket's
    newer history, without either process noticing."""
    st["history"] = st.get("history", [])[-HISTORY_LEN:]
    key = (symbol or DEFAULT_SYMBOL).upper()

    def _apply(all_st: dict) -> dict:
        all_st = _migrate(all_st)
        all_st["symbols"][key] = st
        return all_st

    atomicio.update_json(STATE, _apply, _empty())


def all_summaries() -> dict:
    """{SYMBOL: summary} for every symbol with a state bucket (Settings page)."""
    return {sym: summary(sym) for sym in _load_all().get("symbols", {})}


def reset(symbol: str | None = None) -> dict:
    """Wipe a symbol's learned corrections back to neutral priors
    (Settings page). Scored history is untouched — only the controller state.

    Stamps a reset epoch: scoring will not re-grade predictions created
    before it, so a reset really means a clean evidence base (without the
    stamp, the next scoring pass re-scores the archived records and the
    controller silently re-learns the very parameters being discarded)."""
    key = (symbol or DEFAULT_SYMBOL).upper()
    all_st = _load_all()
    # what is already graded stays counted, so a reset cannot be re-learned
    seen = (all_st["symbols"].get(key) or {}).get("seen", [])
    if key + DAY_SUFFIX in all_st["symbols"]:
        reset(key + DAY_SUFFIX)
        all_st = _load_all()
    fresh = _fresh_state()
    fresh["seen"] = seen
    fresh["reset_epoch"] = datetime.now(ET).isoformat(timespec="seconds")
    fresh["history"] = [{
        "ts": datetime.now(ET).isoformat(timespec="seconds"),
        "param": "reset", "from": 0.0, "to": 0.0,
        "reason": "manual reset from Settings page",
    }]
    all_st["symbols"][key] = fresh
    _save_all(all_st)
    return summary(key)


def reset_epoch(symbol: str | None = None) -> str | None:
    """ISO timestamp of the symbol's last calibration reset (None = never).
    Predictions created before it belong to the discarded evidence base."""
    return load_state(symbol).get("reset_epoch")


def _shrink(learned: float, n: int, prior: float = 1.0) -> float:
    """Blend a learned parameter toward its neutral prior by sample size."""
    w = n / (n + SHRINK_K)
    return prior + (learned - prior) * w


def _log(st: dict, param: str, frm: float, to: float, reason: str) -> None:
    st.setdefault("history", []).append({
        "ts": datetime.now(ET).isoformat(timespec="seconds"),
        "param": param, "from": round(frm, 4), "to": round(to, 4),
        "reason": reason,
    })


# ---------------------------------------------------------------- read APIs (used by analyze)

def _applying(st: dict, count: str) -> bool:
    return st.get(count, 0) >= MIN_APPLY_N


def get_band_scale(symbol: str | None = None, tmin=None) -> float:
    """Multiplier on the 85%-band half-width. Neutral until MIN_APPLY_N."""
    st = load_state(_key(symbol, tmin))
    if not _applying(st, "n_band"):
        return 1.0
    scale = st["applied"]["band"]
    if st.get("drift", {}).get("active"):
        scale *= DRIFT_EXTRA_WIDEN
    return round(min(max(scale, BAND_MIN), BAND_MAX), 4)


def get_sigma_scale(symbol: str | None = None, tmin=None) -> float:
    st = load_state(_key(symbol, tmin))
    if not _applying(st, "n_sigma"):
        return 1.0
    return round(min(max(st["applied"]["sigma"], SIGMA_MIN), SIGMA_MAX), 4)


def get_prob_bias(symbol: str | None = None, tmin=None) -> float:
    st = load_state(_key(symbol, tmin))
    return round(st["applied"]["prob"], 4) if _applying(st, "n_prob") else 0.0


def roll_daily(now: datetime | None = None) -> dict:
    """Move the APPLIED values one capped step toward what was learned.

    Once per trading day, after the close. Within a session the correction is
    constant, so a run of quiet slots cannot retune the next one."""
    now = now or datetime.now(ET)
    d = now.date()
    if not config.is_trading_day(d) or \
            now.hour * 60 + now.minute < config.session_close_min(d):
        return {}
    if not STATE.exists():
        return {}                 # nothing learned yet, nothing to move
    moved: dict = {}

    def _apply(all_st: dict) -> dict:
        all_st = _migrate(all_st)
        for key in list(all_st["symbols"]):
            st = _bucket(all_st, key)
            if st.get("applied_on") == d.isoformat():
                continue
            st["applied_on"] = d.isoformat()
            for name, raw, count in (("band", "band_scale", "n_band"),
                                     ("sigma", "sigma_scale", "n_sigma"),
                                     ("prob", "prob_bias", "n_prob")):
                if not _applying(st, count):
                    continue
                old = st["applied"][name]
                want = _shrink(st[raw], st[count], 0.0 if name == "prob" else 1.0)
                cap = MAX_DAILY_STEP if name == "prob" else old * MAX_DAILY_STEP
                new = round(old + min(max(want - old, -cap), cap), 4)
                if new != old:
                    st["applied"][name] = new
                    moved.setdefault(key, {})[name] = [old, new]
                    _log(st, f"applied_{name}", old, new,
                         f"daily step toward {want:.3f} (n={st[count]})")
            st["history"] = st.get("history", [])[-HISTORY_LEN:]
        return all_st

    atomicio.update_json(STATE, _apply, _empty())
    return moved


def summary(symbol: str | None = None, tmin=None) -> dict:
    symbol = _key(symbol, tmin)
    st = load_state(symbol)
    return {
        "symbol": symbol,
        "min_apply_n": MIN_APPLY_N,
        "applying": any(_applying(st, k) for k in ("n_band", "n_sigma", "n_prob")),
        "band_scale_applied": get_band_scale(symbol),
        "sigma_scale_applied": get_sigma_scale(symbol),
        "prob_bias_applied": get_prob_bias(symbol),
        "band_scale_raw": round(st["band_scale"], 4),
        "sigma_scale_raw": round(st["sigma_scale"], 4),
        "prob_bias_raw": round(st["prob_bias"], 4),
        "n_band": st["n_band"], "n_sigma": st["n_sigma"], "n_prob": st["n_prob"],
        "drift_active": st.get("drift", {}).get("active", False),
        "drift_triggers": st.get("drift", {}).get("triggers", 0),
        "n_updates": st.get("n_updates", 0),
        "recent_updates": st.get("history", [])[-8:],
    }


# ---------------------------------------------------------------- write APIs (used by scoring)

def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def update(score: dict) -> dict:
    """Apply ONE self-healing step from a freshly scored prediction.

    `score` must contain: in_85 (bool), residual_pct (float, optional),
    spot_at_analysis, actual, and the source record's features (passed via
    score["_pred_sigma_pct"] set by scoring.score_all).
    Returns a dict describing every change made (for the audit log).

    ONE OUTCOME COUNTS ONCE. The :00/:30 score pass (a subprocess) and the
    analysis that starts in the same minute both call score_all(). The
    scorecard merge dropped the second grade, but the controller had already
    learned from both. The key check and the update share one locked write.
    """
    bucket = _key(score.get("symbol"), score.get("horizon_tmin"))
    ident = "|".join(str(score.get(k) or "") for k in ("target_et", "created_at"))
    result: dict = {}

    def _apply(all_st: dict) -> dict:
        result.clear()
        all_st = _migrate(all_st)
        st = _bucket(all_st, bucket)
        if ident != "|" and ident in st["seen"]:
            result["duplicate"] = "already counted"
            return all_st
        result.update(_learn(st, score))
        if ident != "|":
            st["seen"] = (st["seen"] + [ident])[-SEEN_LEN:]
        st["history"] = st.get("history", [])[-HISTORY_LEN:]
        return all_st

    atomicio.update_json(STATE, _apply, _empty())
    return dict(result)


def _learn(st: dict, score: dict) -> dict:
    """Fold one outcome into the RAW learned values of one bucket, in place."""
    changes = {}

    # 1) band scale — ACI multiplicative update (asymmetric: widen fast)
    if "in_85" in score:
        miss = 0.0 if score["in_85"] else 1.0
        old = st["band_scale"]
        new = min(max(old * math.exp(GAMMA_BAND * (miss - 0.15)), BAND_MIN), BAND_MAX)
        if abs(new - old) > 1e-6:
            st["band_scale"] = round(new, 4)
            changes["band"] = f"{'✓' if score['in_85'] else '✗'} → scale {old:.3f} → {new:.3f}"
            _log(st, "band_scale", old, new,
                 f"85% band {'hit' if score['in_85'] else 'missed'} (ACI update, gamma={GAMMA_BAND})")
        st["n_band"] += 1

    # 2) sigma scale — realized vs predicted move ratio (EMA)
    spot = score.get("spot_at_analysis")
    actual = score.get("actual")
    pred_sigma = score.get("_pred_sigma_pct")
    if spot and actual and pred_sigma and pred_sigma > 0.01:
        realized = abs(actual / spot - 1.0) * 100.0
        raw = realized / pred_sigma
        ratio = min(max(raw, SIGMA_RATIO_CLIP[0]), SIGMA_RATIO_CLIP[1])
        old = st["sigma_scale"]
        new = min(max((1 - SIGMA_ALPHA) * old + SIGMA_ALPHA * ratio, SIGMA_MIN), SIGMA_MAX)
        if abs(new - old) > 1e-4:
            st["sigma_scale"] = round(new, 4)
            # disclose the clip: a clipped ratio shown beside the realized /
            # predicted pair reads as arithmetic that doesn't add up
            clip = "" if ratio == raw else f" → {ratio:.2f} clipped"
            changes["sigma"] = (f"{realized:.3f}% vs σ {pred_sigma:.3f}% "
                                f"(ratio {raw:.2f}{clip}) → scale {old:.3f} → {new:.3f}")
            _log(st, "sigma_scale", old, new,
                 f"realized move {realized:.3f}% vs predicted {pred_sigma:.3f}%")
        st["n_sigma"] += 1

    # 3) prob bias — online logistic gradient step
    prob_up = score.get("_prob_up")
    if prob_up is not None and spot and actual:
        y = 1.0 if actual > spot else 0.0
        z = _logit(float(prob_up)) + st["prob_bias"]
        err = y - _sigmoid(z)
        old = st["prob_bias"]
        new = min(max(old + PROB_LR * err, -PROB_BIAS_CLIP), PROB_BIAS_CLIP)
        if abs(new - old) > 1e-4:
            st["prob_bias"] = round(new, 4)
            mv = (actual / spot - 1.0) * 100.0
            changes["prob"] = (f"p {prob_up} vs actual {'up' if y else 'down'}"
                               f" ({mv:+.3f}%) → bias {old:+.3f} → {new:+.3f}")
            _log(st, "prob_bias", old, new, f"prob_up={prob_up}, actual_{'up' if y else 'down'}")
        st["n_prob"] += 1

    # 4) drift guard — two-sided CUSUM on signed residuals
    r = score.get("residual_pct")
    if r is not None:
        d = st["drift"]
        # robust running scale of residuals
        if d.get("scale") is None:
            d["scale"] = max(abs(r), 0.05)
        else:
            d["scale"] = 0.85 * d["scale"] + 0.15 * max(abs(r - d["mu"]), 0.02)
            d["mu"] = (1 - MU_RATE) * d["mu"] + MU_RATE * r
        s = max(d["scale"], 0.02)
        k = CUSUM_K_SIGMAS * s
        d["cusum_pos"] = max(0.0, d["cusum_pos"] + (r - d["mu"] - k))
        d["cusum_neg"] = min(0.0, d["cusum_neg"] + (r - d["mu"] + k))
        if d.get("active"):
            d["updates_left"] -= 1
            if d["updates_left"] <= 0:
                d["active"] = False
                changes["drift"] = "drift window expired — returning to normal band scale"
                _log(st, "drift", 1, 0, "drift window expired")
        if (d["cusum_pos"] > CUSUM_H_SIGMAS * s or d["cusum_neg"] < -CUSUM_H_SIGMAS * s) and not d.get("active"):
            # cusum_neg is clamped to <= 0, so the old test for it being ABOVE
            # +H could never pass: a downward drift was never reported.
            direction = ("upward" if d["cusum_pos"] > CUSUM_H_SIGMAS * s
                         else "downward")
            d["active"] = True
            d["updates_left"] = DRIFT_EXPIRY_UPDATES
            d["triggers"] = d.get("triggers", 0) + 1
            d["last_trigger"] = datetime.now(ET).isoformat(timespec="seconds")
            d["cusum_pos"] = d["cusum_neg"] = 0.0  # reset after trigger
            changes["drift"] = (f"REGIME DRIFT detected (CUSUM {direction}, residual series shifted) — "
                                f"+{int((DRIFT_EXTRA_WIDEN-1)*100)}% band widening for {DRIFT_EXPIRY_UPDATES} updates")
            _log(st, "drift", 0, 1, f"CUSUM trigger {direction}; temp widening active")

    st["n_updates"] = st.get("n_updates", 0) + 1
    return changes


# ---------------------------------------------------------------- apply APIs (used by analyze)

def apply_to_feats(feats: dict, symbol: str | None = None) -> dict:
    """Scale horizon sigma and rebuild bands with the learned multipliers.
    Called before the LLM sees the numbers and before the validator runs,
    so the LLM, the bands, and the guardrails all share one calibrated view.
    Returns notes describing what was applied."""
    notes = {}
    tmin = (feats.get("horizon") or {}).get("trading_minutes_ahead")
    symbol = _key(symbol, tmin)
    bs, ss = get_band_scale(symbol), get_sigma_scale(symbol)
    sigma = feats.get("horizon_sigma_pct")
    if sigma:
        feats["sigma_pct_base"] = sigma
        feats["horizon_sigma_pct"] = round(sigma * ss, 3)
        if abs(ss - 1.0) > 0.01:
            notes["sigma"] = f"sigma {sigma}% -> {feats['horizon_sigma_pct']}% (learned scale x{ss})"
    center = feats.get("center") or feats.get("spot")
    if center and sigma:
        s = feats["horizon_sigma_pct"] / 100.0
        feats["bands"] = {
            "one_sigma": [round(center * (1 - s), 2), round(center * (1 + s), 2)],
            # bs was computed and announced but never multiplied in
            "eighty_five": [round(center * (1 - 1.44 * bs * s), 2), round(center * (1 + 1.44 * bs * s), 2)],
            "two_sigma": [round(center * (1 - 2 * s), 2), round(center * (1 + 2 * s), 2)],
        }
        feats["band_scale"] = bs
        if abs(bs - 1.0) > 0.01:
            notes["band"] = f"85% band scaled x{bs} (learned from scored history)"
        if bs != 1.0 and load_state(symbol).get("drift", {}).get("active"):
            notes["drift"] = "REGIME DRIFT active — extra widening applied to all bands"
    return notes


def apply_to_prediction(parsed: dict | None, symbol: str | None = None,
                        tmin=None) -> dict | None:
    """Apply the learned prob_up bias (logit shift). Runs before validation."""
    if not parsed or parsed.get("prob_up") is None:
        return parsed
    bias = get_prob_bias(symbol, tmin)
    if abs(bias) < 0.01:
        return parsed
    z = _logit(float(parsed["prob_up"])) + bias
    old = parsed["prob_up"]
    parsed["prob_up"] = round(_sigmoid(z), 3)
    parsed["_prob_note"] = f"prob_up {old} -> {parsed['prob_up']} (learned calibration bias {bias:+.3f})"
    return parsed
