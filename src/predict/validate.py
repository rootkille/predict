"""Output validation: hard guardrails on the LLM's prediction numbers.

The LLM does the judgment; this module enforces arithmetic sanity so an
overconfident or internally-inconsistent report can never reach the user
unflagged. Everything it changes is recorded in `flags` and shown in the UI.
"""
from __future__ import annotations

import math

# Probability caps by horizon length (trading minutes) — overconfidence guard.
# Rationale from Dec-23 grading: P(up)=0.95 on a 14-min window is indefensible
# precision; headline risk does not respect short horizons.
PROB_CAPS = [
    (30, 0.85),    # <= 30 trading min
    (120, 0.90),   # <= 2 hours
    (390, 0.93),   # <= 1 day
    (10**9, 0.95), # longer
]

# A two-sided 85% band is ±1.44σ (7.5% in each tail). The old floor was 1.35,
# which let a band through that covered about 82% while still being labelled
# range_85 — and the grading that follows compares realised closes against it,
# so a systematically narrow band reads as a well-calibrated model that keeps
# missing. Live on 2026-12-25 the run widened a 1.3σ band; under 1.44 the same
# band is still under-covered and the flag never fires.
#
# This is a FLOOR, not a correction: widening makes the band honest about how
# little it says, it does not make the thesis better.
Z_85 = 1.4395
MIN_BAND_SIGMA = Z_85
MAX_BAND_SIGMA = 3.0   # wider than 3σ means it stopped being a confidence band


def validate(prediction: dict | None, feats: dict) -> tuple[dict | None, list[str]]:
    """Validate/repair a parsed prediction against the deterministic features.

    Returns (possibly-adjusted prediction, list of flag strings).
    Adjustments are conservative: we widen/clamp, never invent new point values.
    """
    flags: list[str] = []
    if not prediction:
        return prediction, ["prediction JSON missing or unparseable"]

    spot = feats.get("spot")
    sigma = feats.get("horizon_sigma_pct")
    tmin = (feats.get("horizon") or {}).get("trading_minutes_ahead")
    floor = round(MIN_BAND_SIGMA * float(feats.get("band_scale") or 1.0), 4)

    # --- 1. probability caps ---
    p = prediction.get("prob_up")
    if p is not None:
        try:
            p = float(p)
        except (TypeError, ValueError):
            prediction.pop("prob_up", None)
            flags.append("prob_up was not numeric — removed")
            p = None
    if p is not None:
        if not (0.0 <= p <= 1.0):
            flags.append(f"prob_up {p} out of [0,1] — clamped")
            p = min(max(p, 0.0), 1.0)
        cap = next(c for lim, c in PROB_CAPS if (tmin is None or tmin <= lim))
        if p > cap:
            flags.append(f"prob_up {p:.2f} exceeds {cap} cap for this horizon — clamped (overconfidence guard)")
            p = cap
        prediction["prob_up"] = round(p, 2)

    # --- 2. range sanity vs sigma ---
    if spot and sigma:
        for key, sigma_mult in (("range_85", 1.0), ("max_range", None)):
            r = prediction.get(key)
            if not r or len(r) != 2:
                continue
            try:
                lo, hi = float(r[0]), float(r[1])
            except (TypeError, ValueError):
                flags.append(f"{key} not numeric — removed")
                prediction.pop(key, None)
                continue
            if hi < lo:
                prediction[key] = [hi, lo]
                flags.append(f"{key} was inverted — swapped")
                lo, hi = prediction[key]
            width_sigma = ((hi - lo) / 2) / spot * 100 / sigma if sigma else None
            if width_sigma is not None:
                if key == "range_85" and width_sigma < floor:
                    # widen to floor around midpoint
                    mid = (hi + lo) / 2
                    half = sigma * floor / 100 * spot
                    prediction[key] = [round(mid - half, 2), round(mid + half, 2)]
                    flags.append(
                        f"range_85 width was only {width_sigma:.1f}σ (<{floor}σ) "
                        f"— widened to {floor}σ band"
                    )
                elif width_sigma > MAX_BAND_SIGMA:
                    flags.append(f"{key} spans {width_sigma:.1f}σ — suspiciously wide, verify thesis")

    # --- 3. point prediction must sit inside its own ranges ---
    pp = prediction.get("point_prediction")
    if pp is not None:
        try:
            pp = float(pp)
        except (TypeError, ValueError):
            pp = None
    if pp and spot:
        r85 = prediction.get("range_85")
        if r85 and not (r85[0] <= pp <= r85[1]):
            flags.append(f"point prediction {pp} outside its own range_85 {r85} — clamped to nearest edge")
            prediction["point_prediction"] = min(max(pp, r85[0]), r85[1])
        mr = prediction.get("max_range")
        if mr and not (mr[0] <= pp <= mr[1]):
            flags.append(f"point prediction outside max_range {mr} — clamped")
            prediction["point_prediction"] = min(max(pp, mr[0]), mr[1])

    # --- 4. direction consistency ---
    d = prediction.get("direction")
    pp2 = prediction.get("point_prediction")
    if d in ("up", "down") and pp2 and spot:
        implied = "up" if pp2 > spot else "down" if pp2 < spot else "flat"
        if implied != d and abs(pp2 - spot) / spot > 0.0005:
            flags.append(f"direction '{d}' inconsistent with point {pp2} vs spot {spot} — set to '{implied}'")
            prediction["direction"] = implied

    # --- 5. NaN/inf sweep ---
    for k, v in list(prediction.items()):
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            prediction.pop(k)
            flags.append(f"{k} was NaN/inf — removed")

    return prediction, flags


def resolve_direction(prediction: dict | None, spot, up_min: float = 0.55,
                      down_max: float = 0.45) -> list[str]:
    """The ONE direction, derived from the final P(up). Edits in place.

    Runs last, after every adjustment to the probability and to the point. The
    model's own word used to survive next to a probability that later steps had
    moved, so the page printed "UP 60%" over a target below spot and "DOWN"
    over P(up) 54%.

    When the point sits on the other side of spot, the read contradicts itself
    and there is no direction. The point is NOT moved to force agreement."""
    if not prediction:
        return []
    said = prediction.get("direction")
    prediction.setdefault("direction_model", said)
    prediction["direction_conflict"] = False
    p = prediction.get("prob_up")
    if p is None:
        prediction["direction"] = "none"
        return ["no probability — direction set to none"]
    p = float(p)
    d = "up" if p >= up_min else "down" if p <= down_max else "none"
    flags = []
    pt = prediction.get("point_prediction")
    if d != "none" and pt is not None and spot:
        gap = float(pt) - float(spot)
        if (d == "up" and gap < 0) or (d == "down" and gap > 0):
            prediction["direction_conflict"] = True
            flags.append(f"P(up) {p:.2f} says {d} but the point {pt} is on the "
                         f"other side of spot {spot} — no direction")
            d = "none"
    if said != d and not flags:
        flags.append(f"direction '{said}' replaced by '{d}' (P(up) {p:.2f})")
    prediction["direction"] = d
    return flags
