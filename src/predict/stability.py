"""Probability stabilization — P(up) is SAMPLED, not measured.

The Dec-23 tape proved it: P(up) ran 0.62 -> 0.40 (confidence: low) -> 0.70
-> 0.76 over 32 minutes while spot only ever rose, news was identical and
trend features were frozen. A 30-point swing on unchanged information is
sampling noise, and every consumer (verdicts, paper loop, Brier) inherited
it raw.

Fix: decompose the prob change into information vs noise using INPUT
similarity as the proxy —

    if spot / VIX1D / news-burst state barely moved since the previous
    prediction for this symbol, the new prob is mostly noise: shrink it
    hard toward the accumulated prior (EWMA chain).

    if the regime genuinely moved (>=1-sigma spot jump, burst onset/end,
    VIX1D shift), the new read carries information: trust it fully.

    alpha  = ALPHA_BASE + (1 - ALPHA_BASE) * min(info_score, 1)
    stab   = alpha * prob_raw + (1 - alpha) * prob_prev_effective

alpha ~ 0.35 when nothing changed, ~1.0 on a real regime move. Low
self-reported confidence shrinks 25% further (trust a shaky read less).
Session gaps (> GAP_RESET_HOURS) reset the chain — yesterday's tape says
nothing about today's open.

The stabilized value REPLACES prediction.prob_up (raw preserved as
prob_up_raw) so every downstream consumer — options verdicts, Telegram,
calibration scoring, adaptive learning — sees exactly one number, and the
learned corrections train on what was actually used.
"""
from __future__ import annotations

import json
from datetime import datetime

from . import config

ALPHA_BASE = 0.35        # neutral prior — weight on the new read when inputs
                         # are unchanged. The AUTO-TUNER (tuning.py) learns
                         # the live value from paired Brier scores; this is
                         # the fallback and the shrinkage anchor.
LOW_CONF_FACTOR = 0.75   # confidence:"low" shrinks the new read further
SPREAD_FLOOR = 0.5       # measured sample spread shrinks weight, never to zero
GAP_RESET_HOURS = 12.0   # chain resets across sessions/overnight


def _alpha_base() -> float:
    """Learned α-base (auto-tuned); falls back to the neutral prior."""
    try:
        from . import tuning
        return tuning.current_alpha()
    except Exception:
        return ALPHA_BASE

def _previous_record(symbol: str, target_et: str | None = None) -> dict | None:
    """Latest stored record for symbol (and target time, when given) — the
    record being built is not on disk yet, so this is strictly the
    predecessor for the same question.

    Scan is bounded: records are named SYMBOL_YYYYMMDD_HHMMSS.json and the
    chain can never span more than GAP_RESET_HOURS, so only today's and
    yesterday's files for THIS symbol can possibly qualify — anything else
    is skipped without parsing."""
    try:
        from datetime import timedelta
        from zoneinfo import ZoneInfo
        # ET, not the host's clock. Records are named with an ET stamp
        # (scoring.record_path) and the session board and autorefresh both glob
        # on datetime.now(ET); this glob was the odd one out. On a host not set
        # to New York it looks for the wrong day's files and finds none, so
        # the stability chain silently starts over instead of chaining.
        now = datetime.now(ZoneInfo("America/New_York"))
        dates = (f"{now:%Y%m%d}", f"{now - timedelta(days=1):%Y%m%d}")
        best = None
        for f in sorted(config.DATA_DIR.glob(f"{symbol.upper()}_*.json"),
                        reverse=True):
            if not any(d in f.name for d in dates):
                continue
            try:
                rec = json.loads(f.read_text())
            except Exception:
                continue
            if (rec.get("symbol") or "").upper() != symbol.upper():
                continue
            if target_et and not _targets_match(
                    (rec.get("horizon") or {}).get("target_et"), target_et):
                continue
            if best is None or (rec.get("created_at") or "") > \
                    (best.get("created_at") or ""):
                best = rec
        return best
    except Exception:
        return None


def _targets_match(a, b) -> bool:
    if not a or not b:
        return True  # best effort when horizon metadata is missing
    try:
        return datetime.fromisoformat(a) == datetime.fromisoformat(b)
    except Exception:
        return a == b


def _gap_hours(prev: dict, cur: dict) -> float | None:
    """Signed hours from prev to cur. Negative = prev is NEWER than cur
    (not a valid predecessor). None = unparseable/mixed tz."""
    try:
        a = datetime.fromisoformat(prev.get("created_at") or "")
        b = datetime.fromisoformat(cur.get("created_at") or "")
        if (a.tzinfo is None) != (b.tzinfo is None):
            return None
        return (b - a).total_seconds() / 3600.0
    except Exception:
        return None


def _same_question(cur: dict, prev: dict) -> bool:
    """Only repeated reads of the SAME question may chain: same symbol,
    same target time. P(up by 12:20) and P(up at close) are different
    questions — averaging across them is meaningless."""
    try:
        if (prev.get("symbol") or "").upper() != (cur.get("symbol") or "").upper():
            return False
        return _targets_match((cur.get("horizon") or {}).get("target_et"),
                              (prev.get("horizon") or {}).get("target_et"))
    except Exception:
        return False


def info_score(cur: dict, prev: dict) -> float:
    """How much NEW INFORMATION the current record carries vs the previous
    one, in [0, 1]: spot move measured in horizon-sigma units, burst
    onset/end, VIX1D shift. 0 = identical tape, 1 = full regime change."""
    z = 0.0
    try:
        cs = (cur.get("snapshot_at_analysis") or {}).get("spot")
        ps = (prev.get("snapshot_at_analysis") or {}).get("spot")
        sig = (cur.get("snapshot_at_analysis") or {}).get("sigma_pct") or 0.1
        if cs and ps:
            d_sigma = abs(cs - ps) / ps * 100.0 / max(float(sig), 0.05)
            z += 1.0 * min(d_sigma, 1.0)
    except Exception:
        pass
    try:
        cb = bool((cur.get("news_velocity") or {}).get("burst"))
        pb = bool((prev.get("news_velocity") or {}).get("burst"))
        if cb != pb:
            z += 1.0
    except Exception:
        pass
    try:
        cv = ((cur.get("features") or {}).get("vol_proxies") or {}).get("^VIX1D")
        pv = ((prev.get("features") or {}).get("vol_proxies") or {}).get("^VIX1D")
        if cv is not None and pv is not None:
            z += 0.4 * min(abs(float(cv) - float(pv)) / 5.0, 1.0)
    except Exception:
        pass
    return min(z, 1.0)


def stabilize_prob(record: dict, prev: dict | None = None) -> dict | None:
    """Stabilize record['prediction']['prob_up'] against the previous
    prediction for the symbol. Mutates the record in place:
    prob_up <- stabilized, prob_up_raw <- sampled value, plus a
    'prob_stabilization' transparency block. Returns the block, or None
    when there is nothing to stabilize (no prob, no comparable predecessor,
    session gap). Never raises."""
    try:
        pred = record.get("prediction") or {}
        # a record stabilized upstream (replay of a stored one) carries its
        # sampled value in prob_up_raw — re-smoothing the stabilized value
        # would chain the chain onto itself
        raw = pred.get("prob_up_raw")
        if raw is None:
            raw = pred.get("prob_up")
        if raw is None:
            return None
        raw = float(raw)
        symbol = (record.get("symbol") or "").upper()
        if prev is None:
            prev = _previous_record(
                symbol, (record.get("horizon") or {}).get("target_et"))
        if not prev:
            return None
        prev_pred = (prev.get("prediction") or {})
        prev_eff = prev_pred.get("prob_up")
        if prev_eff is None:
            return None
        prev_eff = float(prev_eff)

        if not _same_question(record, prev):
            return None  # different symbol or different target time
        gap = _gap_hours(prev, record)
        if gap is not None:
            if gap <= 0:
                return None  # prev is not actually a predecessor
            if gap > GAP_RESET_HOURS:
                return None  # new session — yesterday's read must not anchor

        info = info_score(record, prev)
        base = _alpha_base()
        alpha = base + (1.0 - base) * info
        if str(pred.get("confidence") or "").lower() == "low":
            alpha *= LOW_CONF_FACTOR
        # measured within-read disagreement: when the model's own re-samples
        # diverge, this read is less trustworthy. Continuous, no gate — every
        # point of sample spread costs a point of new-read weight, floored so
        # a read is never discarded entirely. Plugs into the SAME shrinkage
        # the auto-tuner learns, so it stays self-tuning rather than a knob.
        spread = (record.get("sampling") or {}).get("prob_spread")
        spread_factor = 1.0
        if spread is not None:
            spread_factor = max(SPREAD_FLOOR, 1.0 - float(spread))
            alpha *= spread_factor
        stab = round(alpha * raw + (1.0 - alpha) * prev_eff, 3)

        pred["prob_up_raw"] = raw
        pred["prob_up"] = stab
        block = {
            "raw": raw,
            "stabilized": stab,
            "prev_effective": round(prev_eff, 3),
            "alpha": round(alpha, 3),
            "alpha_base": round(base, 3),
            "info_score": round(info, 3),
            "prob_spread": spread,
            "spread_factor": round(spread_factor, 3),
            "prev_created_at": prev.get("created_at"),
            "reason": ("inputs unchanged since previous prediction — "
                       "new read shrunk toward accumulated prior"
                       if info < 0.3 else
                       "regime moved — new read largely trusted"),
        }
        record["prob_stabilization"] = block
        return block
    except Exception:
        return None