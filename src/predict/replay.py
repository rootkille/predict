"""Deterministic replay & audit — turning "trust me" into "verify me".

The LLM read is a stochastic draw; everything AFTER it (features -> sigma ->
bands -> verdict gates) is a deterministic function of the record's stored
inputs. Two tools follow:

  * snapshot_fingerprint(): a stable hash of the market state that shapes a
    verdict. Two records with the same fingerprint were produced from the
    same tape — if their prob_up differs, that difference is PURE LLM
    sampling noise, measurable instead of argued about.

  * replay_verdict(): re-derive the options verdict from a stored record's
    inputs through the CURRENT deterministic gates. A match proves the
    verdict was a faithful function of its inputs; a mismatch surfaces
    pipeline drift (e.g. a new event gate or U-factor changes how an old
    record would trade today) instead of hiding it.

No LLM call happens here — replay is pure, repeatable, and testable.
"""
from __future__ import annotations

import hashlib
import json

# The market inputs that shape the verdict. Hashing exactly these (and
# nothing path-dependent) makes the fingerprint a property of the TAPE, not
# of when or how the analysis ran.
_FINGERPRINT_FIELDS = (
    ("symbol", None),
    ("target_et", ("horizon", "target_et")),
    ("spot", ("snapshot_at_analysis", "spot")),
    ("sigma_pct", ("snapshot_at_analysis", "sigma_pct")),
    ("previous_close", ("snapshot_at_analysis", "previous_close")),
    ("vix1d", ("features", "vol_proxies", "^VIX1D")),
    ("burst", ("news_velocity", "burst")),
)


def _dig(rec: dict, path: tuple) -> object:
    cur = rec
    for k in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur


def snapshot_fingerprint(rec: dict) -> str:
    """sha256 over the canonicalized verdict-shaping market state. Truncates
    floats to 4 decimals so sub-pip feed jitter doesn't fork the fingerprint
    of the same tape."""
    parts = {}
    for name, path in _FINGERPRINT_FIELDS:
        v = rec.get(name) if path is None else _dig(rec, path)
        if isinstance(v, float):
            v = round(v, 4)
        parts[name] = v
    canonical = json.dumps(parts, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def replay_verdict(rec: dict, open_pos: dict | None = None) -> dict:
    """Re-run the deterministic verdict layer on a stored record.

    Returns {stored, recomputed, match, fingerprint, inputs}. `match` is
    False when the current gates would produce a different action/side than
    the record carries — pipeline drift made visible, not silent."""
    from . import options

    stored = rec.get("options_signal") or {}
    stored_action = stored.get("action")
    try:
        sig = options.evaluate(dict(rec), open_pos=open_pos)
    except Exception as e:  # never raise out of an audit endpoint
        return {"stored": stored_action, "recomputed": None, "match": None,
                "error": f"{type(e).__name__}: {e}",
                "fingerprint": snapshot_fingerprint(rec),
                "inputs": _inputs_view(rec)}

    recomputed_action = (sig or {}).get("action")
    recomputed_side = (sig or {}).get("side")
    match = None
    if stored_action is not None and recomputed_action is not None:
        # strict: action AND side must agree. A mismatch means the current
        # gates would trade this old tape differently — drift, made visible.
        match = (stored_action == recomputed_action
                 and stored.get("side") == recomputed_side)
    return {
        "stored": stored_action,
        "recomputed": recomputed_action,
        "recomputed_side": recomputed_side,
        "stored_reasons": stored.get("reasons"),
        "recomputed_reasons": (sig or {}).get("reasons"),
        "match": match,
        "fingerprint": snapshot_fingerprint(rec),
        "inputs": _inputs_view(rec),
    }


def _inputs_view(rec: dict) -> dict:
    """The exact inputs the deterministic layer consumes — so a human (or a
    test) can see WHY a verdict is what it is."""
    pred = rec.get("prediction") or {}
    snap = rec.get("snapshot_at_analysis") or {}
    vp = (rec.get("features") or {}).get("vol_proxies") or {}
    return {
        "prob_up": pred.get("prob_up"),
        "prob_up_raw": pred.get("prob_up_raw"),
        "spot": snap.get("spot"),
        "sigma_pct": snap.get("sigma_pct"),
        "vix1d": vp.get("^VIX1D"),
        "burst": bool((rec.get("news_velocity") or {}).get("burst")),
        "target_et": (rec.get("horizon") or {}).get("target_et"),
        "created_at": rec.get("created_at"),
    }
