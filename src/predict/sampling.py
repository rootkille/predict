"""Within-read variance: P(up) is a SAMPLED estimate, not a measured one.

A single LLM read at temperature 0.3 is one draw from a distribution. When
that draw lands near a decision boundary, sampling noise ALONE can flip the
verdict category (CALL <-> SKIP) — the Dec-23 tape showed P(up) swinging
0.62 -> 0.40 -> 0.70 -> 0.76 on an unchanged tape.

Re-reading every prediction 3x would cost 3x compute and latency to refine
reads that are already decisive. So this module re-samples ONLY where the
verdict is noise-sensitive:

    resample when prob_up sits within RESAMPLE_MARGIN of either verdict
    boundary (call_min_prob / put_max_prob). A decisive read — clear CALL,
    clear PUT, or deep coin-flip (verdict is SKIP regardless) — pays exactly
    one sample.

RESAMPLE_MARGIN is DERIVED, not tuned: a quarter of the coin-flip band width
(call_min - put_max)/4. Widen the band and the margin widens with it; there
is no free knob to fiddle.

On trigger the caller re-reads TOTAL_SAMPLES times total. Here we keep the
parses, choose the read nearest the MEDIAN prob_up as canonical (so
point_prediction / direction / range stay consistent with the prob we trade),
and record the sample RANGE as a measured confidence signal. The stability
chain consumes that range: the more the model disagrees with itself, the
harder it shrinks toward the prior — continuously, no new gate."""
from __future__ import annotations

import statistics

TOTAL_SAMPLES = 3   # odd, minimum for a robust median (1 initial + 2 re-reads)


def resample_margin(cfg: dict) -> float:
    """Quarter of the coin-flip band width — derived from the verdict
    thresholds, so it scales with them instead of being a magic number."""
    call_min = float(cfg.get("call_min_prob", 0.60))
    put_max = float(cfg.get("put_max_prob", 0.40))
    return max(0.0, (call_min - put_max) / 4.0)


def should_resample(prob: float, cfg: dict) -> bool:
    """True when a single noisy draw could flip the verdict category: the
    read sits near a CALL/PUT boundary. Deep coin-flip reads (verdict SKIP
    regardless) and decisive reads do NOT resample."""
    margin = resample_margin(cfg)
    if margin <= 0:
        return False
    call_min = float(cfg.get("call_min_prob", 0.60))
    put_max = float(cfg.get("put_max_prob", 0.40))
    return (abs(prob - call_min) <= margin) or (abs(prob - put_max) <= margin)


def aggregate_reads(reads: list[dict]) -> dict:
    """Collapse sampled reads into one canonical prediction + a spread.

    The canonical read is the one whose prob_up is nearest the median, so the
    traded point/direction/range are internally consistent. Spread = range of
    the sample probs (max - min), the measured within-read disagreement."""
    probs = [float(r["prob_up"]) for r in reads if r.get("prob_up") is not None]
    reads = [r for r in reads if r.get("prob_up") is not None]
    if not probs:
        return {"canonical": reads[0] if reads else None,
                "spread": None, "probs": [], "median": None}
    median = statistics.median(probs)
    spread = round(max(probs) - min(probs), 4)
    canonical = min(reads, key=lambda r: abs(float(r["prob_up"]) - median))
    return {"canonical": canonical, "spread": spread,
            "probs": [round(p, 4) for p in probs],
            "median": round(median, 4)}
