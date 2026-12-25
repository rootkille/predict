"""Error attribution engine — the 'why the difference?' half of self-healing.

For every scored prediction, explains the error with weighted causes drawn
from the record itself (quality report, signals, news velocity, features)
plus the score. Causes are heuristic attributions, not causal proofs — each
carries an evidence string so a human can audit the reasoning.

Cause taxonomy (each maps to a distinct corrective lever):
  vol_underpriced   -> adaptive sigma/band scales widen
  vol_overpriced    -> scales tighten
  systematic_bias   -> bias correction strengthens
  stale_data        -> quality layer should have bridged harder
  unpriced_news     -> nothing to fix mechanically; widen uncertainty only
  coin_flip         -> no action (honest noise)
  bridge_suspect    -> discount the whole grade (actual came from a bridge)
"""
from __future__ import annotations


def diagnose(score: dict, rec: dict) -> list[dict]:
    """Returns a list of {cause, evidence, weight(0-1), action} — [] if clean."""
    causes: list[dict] = []
    pred = rec.get("prediction") or {}
    feats = rec.get("features") or {}
    q = rec.get("quality_report") or {}
    feed = q.get("feed") or {}
    nv = rec.get("news_velocity") or {}

    resid = score.get("residual_pct")          # + = we over-predicted
    actual = score.get("actual")
    spot = score.get("spot_at_analysis")
    err_abs = abs(resid) if resid is not None else None
    sigma = feats.get("horizon_sigma_pct")
    realized = None
    if actual and spot:
        realized = abs(actual / spot - 1.0) * 100.0

    # 0) grade itself may be unreliable
    if "bridge" in (score.get("actual_method") or "") or "approximate" in (score.get("actual_method") or ""):
        causes.append({
            "cause": "bridge_suspect", "weight": 0.5,
            "evidence": f"actual graded via '{score.get('actual_method')}', not direct feed",
            "action": "discount this sample's diagnostic weight",
        })

    # 1) vol misestimation — the market moved more/less than our sigma said
    if realized is not None and sigma and sigma > 0:
        ratio = realized / sigma
        if ratio > 1.6 and not score.get("in_85", True):
            causes.append({
                "cause": "vol_underpriced", "weight": min(0.9, 0.3 + 0.2 * ratio),
                "evidence": f"realized move {realized:.2f}% was {ratio:.1f}x predicted sigma {sigma:.2f}%",
                "action": "sigma_scale/band_scale will widen automatically (ACI + EMA)",
            })
        elif ratio > 1.6 and score.get("in_85", False):
            causes.append({
                "cause": "vol_underpriced", "weight": 0.4,
                "evidence": f"realized {realized:.2f}% vs sigma {sigma:.2f}% — inside band but tails thin",
                "action": "watch; two consecutive of these trigger widening",
            })
        elif ratio < 0.35 and score.get("in_85", False) and err_abs is not None and err_abs < 0.05:
            # only flag over-wide vol when the market was BOTH quiet and we nailed it
            causes.append({
                "cause": "vol_overpriced", "weight": 0.3,
                "evidence": f"realized {realized:.2f}% far inside predicted sigma {sigma:.2f}%; band wider than needed",
                "action": "band scale tightens on hits (asymmetric ACI does this slowly by design)",
            })

    # 2) systematic point bias
    if resid is not None and err_abs is not None and err_abs > 0.1:
        # same-sign residuals recently?
        from . import scoring
        try:
            recent = [e.get("residual_pct") for e in scoring.load_scorecard()[-6:]
                      if e.get("residual_pct") is not None and e is not score]
            same_sign = sum(1 for r in recent if r * resid > 0)
        except Exception:
            same_sign = 0
        if len(recent) >= 3 and same_sign >= max(2, len(recent) - 1):
            causes.append({
                "cause": "systematic_bias", "weight": 0.7,
                "evidence": f"residual {resid:+.3f}% matches sign of {same_sign}/{len(recent)} recent predictions",
                "action": "bias correction engages automatically at >=5 bucket samples",
            })

    # 3) stale/bad data at analysis time
    if feed.get("lagging") and err_abs is not None and err_abs > 0.15:
        causes.append({
            "cause": "stale_data", "weight": 0.5,
            "evidence": f"feed lagged {feed.get('lag_min')} min at analysis; large error ({resid:+.3f}%) plausible from anchor",
            "action": "verify futures-anchor + bridge fired; if not, quality layer needs tuning",
        })
    for w in rec.get("quality_warnings") or []:
        if "disagreement" in w and err_abs is not None and err_abs > 0.1:
            causes.append({
                "cause": "stale_data", "weight": 0.3,
                "evidence": f"prev-close source disagreement logged: {w}",
                "action": "reconciler already prefers official field; monitor",
            })

    # 4) unpriced news event
    if nv.get("burst") and err_abs is not None and err_abs > 0.2:
        causes.append({
            "cause": "unpriced_news", "weight": 0.6,
            "evidence": "headline BURST was active at analysis and error is large — classic event risk",
            "action": "no mechanical fix exists; band widening is the correct response (validator enforces floor)",
        })

    # 5) honest noise — say so instead of inventing a cause
    if not causes and err_abs is not None and err_abs <= 0.1:
        return []
    if not causes:
        causes.append({
            "cause": "coin_flip", "weight": 0.3,
            "evidence": f"error {resid:+.3f}% with no data-quality, vol, or news explanation — irreducible noise",
            "action": "none; this is the martingale floor, not a bug",
        })
    return causes


def summarize(causes: list[dict]) -> str:
    if not causes:
        return "clean — within noise"
    top = max(causes, key=lambda c: c["weight"])
    return f"{top['cause']} ({top['evidence'][:90]})"
