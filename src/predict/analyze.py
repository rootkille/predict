"""Stages 3+5: context assembly, LLM prompt, report parsing, prediction storage."""
from __future__ import annotations

import json
import re
from datetime import datetime
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")

from . import adaptive, config, data as data_mod, features as feat_mod, llm, quality, scoring, telegram, validate

# Live reads sample at this temperature (the stability chain filters the noise
# it creates). Audit mode overrides to 0.0 for reproducibility.
TEMPERATURE_LIVE = 0.3

SYSTEM_PROMPT = """\
You are a quantitative market analyst producing short-horizon price predictions \
for calibration purposes (not financial advice). You are given:
  1. A live market snapshot (spot, ranges, vol proxies, computed sigma bands)
  2. Recent news headlines
  3. A prediction horizon

Follow this methodology strictly:

1. EVENT/CATALYST MAPPING: Build a timeline of the last ~72h of relevant events \
from the headlines. Classify each as (a) already priced in, (b) a live binary risk, \
or (c) digested. The direction of the *surprise*, not the event, drives flow.

2. VOL-ANCHORED RANGES: Treat the computed horizon_sigma_pct and the bands \
(1σ, 85% = ±1.44σ, 2σ) as ground truth from the options/vol market (now \
RV-blended with the VIX anchor). Your realistic range_85 should closely match \
the provided 85% band — it is calibrated so the actual price lands inside it \
~85% of the time. Only widen it, with an explicit stated thesis, if headlines \
reveal binary headline risk the vol surface underprices (e.g. pending political \
decisions, scheduled data, retaliation threats) or the news-velocity section \
reports a headline BURST. Never contradict the arithmetic.

2b. CENTER ANCHOR: When an "adjusted center" is provided (futures lead-lag \
corrected spot + seasonal drift), center your point prediction on it rather \
than the raw spot — it is strictly more accurate for short horizons. Deviate \
from the center only with a stated news-based thesis.

3. SCENARIO WEIGHTING: Enumerate 2-3 scenarios with subjective probabilities that \
sum to ~100%. Compute a probability-weighted point prediction. Base cases should \
lean on: drift toward the vol-implied center, momentum/fade of the intraday tape, \
and known session characteristics (holiday thinness, lunch drift, close effects).

4. MAX RANGE: Give a max plausible excursion (tail scenario, <5-10% probability) \
separate from the realistic range.

5. FALSIFICATION CONDITIONS: List what observations would prove the analysis wrong.

Rules:
- Use ONLY the numbers provided in the snapshot/features section. Do not invent prices.
- If news is stale or missing, say so and reduce confidence.
- Be honest about horizon: sub-hour predictions are ~80% market pricing, ~20% judgment.
- Never give financial advice; frame everything as calibration analysis.

Respond in EXACTLY this format:

## Snapshot
(one short paragraph)

## Catalyst Map
(bullet timeline of events, each tagged [priced in] / [binary risk] / [digested])

## Vol & Range Math
(2-4 sentences referencing the given sigma/bands)

## Prediction
| Scenario | Prob. | Target range |
|---|---|---|
(rows...)

**Point prediction: <number> (<direction> vs current spot, NOT vs prior close)**
**Realistic range (~85% conf): <lo> – <hi>**
**Max plausible range: <lo> – <hi>**

Definitions that grading enforces (use exactly these semantics):
- direction: "up" if point prediction > current spot, "down" if < current spot, else "flat"
- prob_up: P(price at target time > current spot) — your honest probability, not hype
- range_85: an interval that contains the actual price ~85% of the time

## Calibration Checks
(bullets: what score confirms/refutes)

Then, on a new line, output a JSON block for machine scoring:

```json
{"point_prediction": <float>, "direction": "<up|down|flat>", "prob_up": <0-1 float>, \
"range_85": [<float>, <float>], "max_range": [<float>, <float>], \
"confidence": "<low|medium|high>", "key_risk": "<one sentence>", \
"news_burst_class": "<informational|low_information|not_bursting>"}
```

news_burst_class: ALWAYS emit this key, never omit it. Read the cluster of \
headlines the News velocity section counts and classify it: \
"informational" if it is a real market event (earnings, CPI, a release, a \
ruling), "low_information" if it is columns / op-eds / rehashed narrative / \
gift guides (the raw count cannot tell the difference — your reading can), \
"not_bursting" if the section reports normal flow. \
\
When the section reports a BURST, this key is the ONLY thing standing between \
the trade and an IV-crush entry, so an omitted value is read as \
"unclassified" and blocks the trade. Say which one it is.
"""


def build_briefing(symbol: str, collected: dict, feats: dict,
                   quality_report: dict | None = None,
                   calib: dict | None = None,
                   signal_notes: dict | None = None) -> str:
    q = collected.get("quote", {})
    parts = [f"SYMBOL: {symbol}", f"Fetched at (UTC): {collected.get('fetched_at')}"]

    parts.append("\n## Snapshot (live data)")
    for k in ("last_price", "previous_close", "open", "day_high", "day_low",
              "year_high", "year_low", "market_state", "currency"):
        parts.append(f"  {k}: {q.get(k)}")
    parts.append(f"  atm_iv_pct (nearest expiry, if stock): {collected.get('atm_iv_pct')}")
    vp = collected.get("vol_proxies", {})
    parts.append(f"  vol proxies: " + ", ".join(f"{k}={v}" for k, v in vp.items()))

    # --- data quality section ---
    if quality_report:
        parts.append("\n## Data quality (authoritative — respect these warnings)")
        feed = quality_report.get("feed", {})
        parts.append(f"  feed lag: {feed.get('lag_min')} min (last bar {feed.get('last_bar')} ET), lagging: {feed.get('lagging')}")
        for w in feed.get("warnings", []):
            parts.append(f"  WARNING: {w}")
        if quality_report.get("bridged_now_price"):
            parts.append(f"  bridged live price estimate: {quality_report['bridged_now_price']} ({quality_report.get('bridge_method')})")
            parts.append("  If the feed is lagging, prefer the bridged price as spot for short horizons.")
        for w in collected.get("quality_warnings", []):
            parts.append(f"  WARNING: {w}")

    parts.append("\n## Computed features (ground-truth anchors — do not recompute)")
    h = feats.get("horizon", {})
    parts.append(f"  horizon: {h.get('label')}  (target {h.get('target_et')}, "
                 f"{h.get('trading_minutes_ahead')} trading min ahead)")
    parts.append(f"  change from prev close: {feats.get('change_pct_from_prev_close')}%")
    parts.append(f"  vol source: {feats.get('vol_source')} = {feats.get('vol_annual_pct')}% annualized")
    parts.append(f"  horizon sigma: {feats.get('horizon_sigma_pct')}%")
    bands = feats.get("bands")
    if bands:
        parts.append(f"  1σ band: {bands['one_sigma']}   85% band (±1.44σ): {bands.get('eighty_five')}   2σ band: {bands['two_sigma']}")
    parts.append(f"  position in day range (0=low,1=high): {feats.get('position_in_day_range')}")

    # --- accuracy signal stack ---
    if feats.get("center"):
        parts.append(f"  adjusted center (futures-anchored spot + seasonality drift): {feats['center']}")
    if feats.get("seasonal_drift_pct") is not None:
        parts.append(f"  seasonal drift to horizon: {feats['seasonal_drift_pct']}%")
    if signal_notes:
        for k, v in signal_notes.items():
            parts.append(f"  signal[{k}]: {v}")
    if feats.get("trend"):
        t = feats["trend"]
        parts.append(f"  trend: 5d {t['pct_5d']}%, 1mo {t['pct_1mo']}%")

    parts.append("\n## Recent headlines (newest first; fast feeds + symbol news merged)")
    news = collected.get("news_merged") or collected.get("news", [])
    if not news:
        parts.append("  (no news retrieved — reduce confidence accordingly)")
    for n in news[:20]:
        pub = (n.get("published") or "")[:16]
        parts.append(f"  - [{pub}] {n['title']}  ({n.get('source','')})")

    # --- news velocity / burst detection ---
    nv = collected.get("news_velocity") or {}
    if nv.get("verdict"):
        parts.append(f"\n## News velocity\n  {nv['verdict']}")
        if nv.get("burst"):
            parts.append("  A headline burst means an active event the vol surface may not have priced — this justifies widening bands beyond 1σ with an explicit thesis.")
            # Asked HERE, at the point the cluster is on the page, not only in
            # the schema 100 lines up. Across the 21 stored analyses that
            # reported a burst, the model emitted news_burst_class on ZERO of
            # them — it dropped the key precisely when a burst fired, which is
            # the only case the options gate reads it for. The result was a
            # gate that blocked on "composition unverified" 21 times out of 21
            # and a composition read that never happened.
            parts.append(
                "  REQUIRED in the JSON below: news_burst_class for THIS cluster "
                "— \"informational\" (a real event) or \"low_information\" "
                "(columns / op-eds / rehashed narrative). Do not omit it.")

    # --- self-healing controller state (already baked into the numbers above) ---
    try:
        ad = adaptive.summary(symbol, h.get("trading_minutes_ahead"))
        if ad["applying"]:
            parts.append("\n## Self-calibration (already applied to the numbers above — respect it)")
            parts.append(f"  band scale x{ad['band_scale_applied']} (from {ad['n_band']} graded) | "
                         f"sigma scale x{ad['sigma_scale_applied']} (from {ad['n_sigma']}) | "
                         f"prob bias {ad['prob_bias_applied']:+.3f} (from {ad['n_prob']})")
            if ad["drift_active"]:
                parts.append("  DRIFT WARNING: a regime shift was detected; extra widening is active. "
                             "Prefer flatter point predictions and wider ranges.")
    except Exception:
        pass

    # --- calibration feedback from the system's own track record ---
    if calib and calib.get("n", 0) >= 3:
        # The day spread travels beside every rate. n alone cannot show how
        # THIN the sample is: 29 grades whose direction accuracy reads 0.61 may
        # be 29 days of evidence or 16 calls on one trending Tuesday, and the
        # two deserve opposite confidence. calibration_stats adds a
        # CORRECTION REQUIRED line when the spread is under THIN_SAMPLE_DAYS;
        # this is the part that survives even if that line is ignored.
        ndays = calib.get("days")
        spread = f" over {ndays} market day(s)" if ndays else ""
        parts.append("\n## Your calibration track record (this system's scored history)")
        parts.append(f"  scored predictions: {calib['n']}{spread} | "
                     f"MAE: {calib.get('mae_pct')}% | "
                     f"direction accuracy: {calib.get('direction_accuracy')}{spread} | "
                     f"85%-band hit rate: {calib.get('band85_hit_rate')} | "
                     f"mean Brier: {calib.get('mean_brier')}")
        for hint in calib.get("correction_hints", []):
            parts.append(f"  CORRECTION REQUIRED: {hint}")
        parts.append("  Apply these corrections to your ranges and confidence. If direction accuracy is "
                     "poor, prefer flatter predictions and wider bands.")

    parts.append(f"\n## Task\nProduce the prediction report for horizon: {h.get('label')}")
    return "\n".join(parts)


def parse_prediction(report: str) -> dict | None:
    # fenced ```json block (complete or truncated)
    m = re.search(r"```json\s*(\{.*?\})\s*```", report, re.DOTALL)
    if not m:
        # last balanced-ish {...} object containing point_prediction
        candidates = re.findall(r"\{[^{}]*\"point_prediction\".*?\}", report, re.DOTALL)
        m_str = candidates[-1] if candidates else None
        if m_str:
            try:
                return json.loads(m_str)
            except json.JSONDecodeError:
                return None
        return None
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------- session-plan scenarios
#
# A SEPARATE multi-horizon read for the slots remaining today. Deliberately
# its own prompt and its own record field: it is conditional narrative for the
# rest of the session — never graded, never traded directly, and it never
# touches the primary verdict, the calibration chain, or the options layer.
# Keeping it out of the primary prompt protects the calibrated baseline.

SCENARIO_SYSTEM_PROMPT = """\
You are an intraday session planner. You are given the current tape (spot, \
live session levels) and the 30-minute slots remaining in the session. For \
EACH listed slot, produce exactly one conditional scenario line.

Rules (strict):
- These are CONDITIONAL scenarios, not trade verdicts. Never output \
CALL/PUT/SKIP or any action — they are never graded and never traded directly.
- "lean" is your honest directional view for that slot: up, down, or neutral. \
Use "neutral" with p_up 0.5 whenever you have no real view — an honest 50% \
beats a manufactured lean.
- "condition" names the level or state that must hold for the lean to stay \
valid (e.g. "holds above VWAP 740.70", "reclaims OR high 742.09"). One \
short phrase, no prose.
- "p_up" is P(slot closes above its open | the condition holds), 0-1. \
Lean toward 0.5 for distant slots: your information about windows hours away \
is minimal, and saying so IS the honest output.
- "confidence": low/medium/high — high ONLY when structure and news clearly \
support the lean for that specific window.

Output ONLY this JSON block, one entry per listed slot, in order:
```json
{"slots": [{"slot": "<HH:MM>", "lean": "up|down|neutral", \
"condition": "...", "p_up": 0.0, "confidence": "low"}]}
```"""


def build_scenario_briefing(symbol: str, collected: dict, lv: dict,
                            slots_remaining: list[dict],
                            latest_pred: dict | None) -> str:
    """Briefing for the session-plan scenario read. Separate from the primary
    prompt on purpose: this read must never contaminate the calibrated
    verdict chain."""
    q = collected.get("quote", {})
    parts = [f"SYMBOL: {symbol}"]
    parts.append("\n## Current tape")
    for k in ("last_price", "previous_close", "open", "day_high", "day_low",
              "market_state"):
        if q.get(k) is not None:
            parts.append(f"  {k}: {q[k]}")
    if lv:
        parts.append("\n## Session structure (live levels)")
        for k in ("open", "vwap", "day_high", "day_low", "last", "prev_close"):
            if lv.get(k) is not None:
                parts.append(f"  {k}: {lv[k]}")
        orr = lv.get("opening_range")
        if orr:
            parts.append(f"  opening_range: {orr[0]}–{orr[1]}")
        if lv.get("bars_source"):
            parts.append(f"  levels source: {lv['bars_source']}")
    if latest_pred:
        parts.append("\n## This run's verdict (context only — do NOT repeat it)")
        parts.append(f"  next-30m: direction={latest_pred.get('direction')} "
                     f"prob_up={latest_pred.get('prob_up')} "
                     f"point={latest_pred.get('point_prediction')}")
    parts.append("\n## Remaining slots — produce ONE scenario per slot")
    for s in slots_remaining:
        parts.append(f"  {s['start']}–{s['end']}")
    return "\n".join(parts)


def parse_scenarios(report: str, valid_slots: list[str]) -> list[dict] | None:
    """Parse + sanitize the scenario read. Unknown slots are dropped, malformed
    entries skipped, p_up clamped — the board must never render junk. Returns
    None when nothing usable survived (the record simply carries no plan)."""
    m = re.search(r"```json\s*(\{.*?\})\s*```", report or "", re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(1))
    except json.JSONDecodeError:
        return None
    out = []
    for it in (obj.get("slots") or []):
        if not isinstance(it, dict):
            continue
        slot = str(it.get("slot") or "").strip()
        if slot not in valid_slots:
            continue
        lean = it.get("lean")
        if lean not in ("up", "down", "neutral"):
            continue
        try:
            p = float(it.get("p_up"))
        except (TypeError, ValueError):
            p = 0.5
        conf = it.get("confidence")
        out.append({
            "slot": slot,
            "lean": lean,
            "condition": str(it.get("condition") or "")[:120],
            "p_up": round(min(max(p, 0.0), 1.0), 3),
            "confidence": conf if conf in ("low", "medium", "high") else "medium",
        })
    return out or None


def analyze(symbol: str, horizon: str, mode: str = "live",
            trigger: str = "manual") -> dict:
    """Full pipeline: score-due -> collect -> quality -> features -> LLM -> validate -> store.

    mode: "live" (default) samples at temperature with conditional re-reads
    near verdict boundaries; "audit" forces greedy decoding (temperature 0,
    fixed seed) and skips re-sampling, so the read is reproducible from the
    record's stored provenance."""
    # trigger: "scheduled" or "manual". Only scheduled forecasts count in the
    # headline record: a re-run on the same window would score one move twice.

    # 0) score any predictions whose horizon has passed (keeps calibration fresh)
    try:
        scoring.score_all()
    except Exception:
        pass  # scoring must never block a new analysis

    collected = data_mod.collect_all(symbol)
    if collected.get("quote", {}).get("last_price") is None:
        raise ValueError(f"Could not fetch quote for {symbol!r} — check the symbol.")

    # 1) data quality assessment (feed lag, bridging, source reconciliation)
    quality_report = None
    try:
        quality_report = quality.full_quality_report(symbol)
    except Exception:
        pass

    # 2) reconcile previous close across sources
    qwarnings = []
    try:
        q = collected["quote"]
        hist_closes = q.get("recent_closes_1mo") or []
        chosen, w = quality.reconcile_prev_close(symbol, q.get("previous_close"), hist_closes)
        qwarnings.extend(w)
        if chosen is not None and q.get("previous_close") != chosen:
            q["previous_close"] = round(chosen, 2)
    except Exception:
        pass
    collected["quality_warnings"] = qwarnings

    hz = feat_mod.parse_horizon(horizon)
    feats = feat_mod.compute_features(collected, hz)

    # if feed is lagging and we have a bridged price, use it as the spot anchor
    if quality_report and quality_report.get("bridged_now_price"):
        bridge_price = quality_report["bridged_now_price"]
        stale = feats.get("spot")
        if stale and abs(bridge_price - stale) / stale > 0.0005:
            feats["spot_stale"] = stale
            feats["spot"] = bridge_price
            qwarnings.append(f"spot updated {stale} -> {bridge_price} via bridge (feed lag)")

    # 2b) accuracy signal stack: futures lead-lag, RV blend, seasonality drift
    signal_notes = {}
    try:
        from . import signals
        signal_notes = signals.enrich(symbol, feats, hz)
    except Exception as e:
        qwarnings.append(f"signal stack failed ({e}); using base features")

    # 2c) self-healing controller: apply learned sigma/band scales so the LLM,
    #     the briefing, and the validator all share one calibrated view
    adapt_notes = {}
    try:
        adapt_notes = adaptive.apply_to_feats(feats, symbol.upper())
    except Exception as e:
        qwarnings.append(f"adaptive layer failed ({e}); using uncalibrated anchors")

    # 3) LLM analysis with quality + calibration context
    calib = None
    try:
        calib = scoring.calibration_stats(
            horizon=scoring.horizon_bucket(hz.get("trading_minutes_ahead")),
            symbol=symbol.upper())
    except Exception:
        pass
    briefing = build_briefing(symbol, collected, feats, quality_report, calib, signal_notes)

    # audit mode: greedy decoding + fixed seed -> a reproducible read.
    # live mode: temperature sampling, so the stability chain has real noise
    # to filter and the multi-sample spread measures it.
    audit = (mode == "audit") or config.AUDIT_MODE
    temperature = 0.0 if audit else TEMPERATURE_LIVE
    seed = config.AUDIT_SEED if audit else None

    report = llm.chat(SYSTEM_PROMPT, briefing, temperature=temperature, seed=seed)
    parsed = parse_prediction(report)
    # An unreadable answer used to store an empty forecast AND mark the slot
    # covered, so nothing retried it: the slot was silently lost. Ask once more.
    if not parsed or parsed.get("prob_up") is None:
        again = llm.chat(SYSTEM_PROMPT, briefing, temperature=temperature, seed=seed)
        reparsed = parse_prediction(again)
        if reparsed:
            report, parsed = again, reparsed

    # 3z) conditional multi-sample: P(up) is a SAMPLED estimate. Re-read only
    #     where a single noisy draw could flip the verdict category (near a
    #     decision boundary); decisive reads pay exactly one sample. Skipped in
    #     audit mode — there the read is deterministic, so re-sampling is moot.
    sampling_meta = {"resampled": False, "n_samples": 1,
                     "prob_samples": None, "prob_spread": None}
    if not audit:
        try:
            from . import sampling, options as options_mod
            prob0 = (parsed or {}).get("prob_up")
            if prob0 is not None and sampling.should_resample(
                    float(prob0), options_mod._cfg()):
                reads = [parsed]
                for _ in range(sampling.TOTAL_SAMPLES - 1):
                    extra = parse_prediction(
                        llm.chat(SYSTEM_PROMPT, briefing, temperature=temperature))
                    if extra and extra.get("prob_up") is not None:
                        reads.append(extra)
                if len(reads) >= 2:
                    agg = sampling.aggregate_reads(reads)
                    if agg["canonical"]:
                        parsed = agg["canonical"]
                    sampling_meta = {"resampled": True, "n_samples": len(reads),
                                     "prob_samples": agg["probs"],
                                     "prob_spread": agg["spread"],
                                     "median": agg["median"],
                                     "trigger": "verdict_boundary"}
        except Exception:
            pass  # re-sampling is an enhancement, never blocks the analysis

    # 3a) self-healing: learned prob_up calibration (logit-space bias)
    try:
        parsed = adaptive.apply_to_prediction(
            parsed, symbol.upper(), hz.get("trading_minutes_ahead"))
    except Exception:
        pass

    # 3b) learned residual bias correction (needs MIN_LEARN_N scored samples)
    bias_info = None
    try:
        bc = scoring.bias_correction(symbol.upper(), hz.get("trading_minutes_ahead"))
        if bc and parsed and parsed.get("point_prediction"):
            mean_resid, n = bc
            # positive residual = we historically over-predict -> subtract it
            adj = parsed["point_prediction"] * (1 - mean_resid / 100)
            shift = adj - parsed["point_prediction"]
            if abs(shift) > 1e-9:
                parsed["point_prediction"] = round(adj, 2)
                bias_info = {"mean_residual_pct": mean_resid, "n_samples": n,
                             "point_shift": round(shift, 2)}
    except Exception:
        pass

    # 4) validate/repair the prediction against deterministic anchors
    validated, vflags = validate.validate(parsed, feats)

    record = {
        "symbol": symbol.upper(),
        "horizon_input": horizon,
        "trigger": trigger,
        "horizon": hz,
        # Naive, but NEW YORK wall clock. Every consumer of created_at assumes
        # that: app.py, session.py and scoring.py each do
        # `created.replace(tzinfo=ET)` on the naive value. datetime.now() with
        # no zone writes the HOST's wall clock, so on any machine not set to
        # America/New_York the record's timestamp is wrong by the UTC offset,
        # silently — horizon_minutes off by hours, the 30-min slot grid
        # matching the wrong slot, the stability chain measuring a gap that
        # never happened. The container sets TZ=America/New_York, which is the
        # only reason this has never shown up.
        "created_at": datetime.now(ET).replace(tzinfo=None).isoformat(
            timespec="seconds"),
        "snapshot_at_analysis": {
            "spot": feats.get("spot"),
            "previous_close": feats.get("previous_close"),
            "sigma_pct": feats.get("horizon_sigma_pct"),
        },
        "features": {k: v for k, v in feats.items() if k != "horizon"},
        "prediction": validated,
        "validation_flags": vflags,
        "quality_warnings": qwarnings,
        "quality_report": quality_report,
        "signals": signal_notes,
        "bias_correction": bias_info,
        "news_velocity": collected.get("news_velocity"),
        # real near-ATM bid/ask slice (None when the chain fetch failed —
        # the model-premium path must survive its absence)
        "chain_slice": collected.get("chain_slice"),
        "adaptive": {"applied": adapt_notes, "state": adaptive.summary(
            symbol.upper(), hz.get("trading_minutes_ahead"))},
        "calibration_at_analysis": calib,
        "report_markdown": report,
        "model": llm.detect_model(),
        "llm_temperature": temperature,
        "llm_seed": seed,
        "sampling": sampling_meta,
    }
    # deterministic fingerprint of the tape that shaped this verdict: two
    # records sharing a hash were read from the same market state, so any
    # difference in their prob_up is pure sampling noise (replay.py).
    try:
        from . import replay as replay_mod
        record["snapshot_hash"] = replay_mod.snapshot_fingerprint(record)
    except Exception:
        pass
    # 3c) probability stabilization: P(up) is sampled, not measured — when
    #     inputs are unchanged since the previous prediction for this symbol,
    #     shrink the new read toward the accumulated prior (stability.py).
    #     Runs BEFORE the options verdict so the decision, the Telegram push,
    #     and the calibration scoring all consume one stabilized number.
    try:
        from . import stability
        stability.stabilize_prob(record)
    except Exception:
        pass

    # 3c-bis) one direction, from the final probability. Nothing after this
    #     line may change prob_up, the point or the direction.
    try:
        from . import settings as settings_mod
        ps = settings_mod.load()["predict"]
        up_min, down_max = ps["direction_up_min"], ps["direction_down_max"]
    except Exception:
        up_min, down_max = 0.55, 0.45
    record["validation_flags"] = (record.get("validation_flags") or []) + \
        validate.resolve_direction(record.get("prediction"), feats.get("spot"),
                                   up_min, down_max)

    # options verdict (CALL/PUT/SKIP) — stored on the record, drives the
    # Telegram verdict line and the paper-trading loop. Position-aware: the
    # verdict respects the symbol's open position (hold duplicates, flip guard).
    try:
        from . import options as options_mod
        if options_mod.enabled():
            record["options_signal"] = options_mod.evaluate(
                record, open_pos=options_mod._open_position(record.get("symbol")))
    except Exception:
        pass

    # 3d) session-plan scenarios: a SEPARATE multi-horizon read for the slots
    #     remaining today (conditional narrative, labeled, ungraded, never
    #     traded directly). Runs AFTER the verdict chain so the primary
    #     prediction, calibration and options never see it. Skipped after the
    #     final slot — nothing left to plan. Same temperature/seed contract as
    #     the primary read (audit mode => greedy + seeded).
    try:
        from . import session as session_mod
        now_et = datetime.now(session_mod.ET)
        now_hm = now_et.strftime("%H:%M")
        remaining = [s for s in session_mod.session_slots(now_et)
                     if s["end"] > now_hm]
        if remaining:
            try:
                lv = session_mod.levels(symbol)
            except Exception:
                lv = {}
            sb = build_scenario_briefing(symbol, collected, lv, remaining, parsed)
            srep = llm.chat(SCENARIO_SYSTEM_PROMPT, sb,
                            temperature=temperature, seed=seed)
            slots_out = parse_scenarios(srep, [s["start"] for s in remaining])
            if slots_out:
                record["session_plan"] = {
                    "slots": slots_out,
                    "created_at": record["created_at"],
                    "provenance": ("scenario-only · conditional on structure "
                                   "holding · ungraded · never traded directly"),
                }
    except Exception:
        pass  # the plan is an enhancement; it never blocks or taints the verdict

    fname = _store(record)
    # push to Telegram (background thread; never blocks or fails the analysis)
    try:
        telegram.notify_prediction(record, fname)
    except Exception:
        pass
    # paper position for non-SKIP verdicts (graded by the 30-min scoring pass)
    try:
        from . import options as options_mod
        options_mod.maybe_open(record, fname)
    except Exception:
        pass
    return record


def _store(record: dict):
    """Write the record, atomically, under a sanitized name.

    write_text() truncates and then fills: a crash or a full disk between the
    two left a half-written JSON that every later reader had to skip, and the
    analysis that had just taken 45 seconds and a model call was gone. The
    symbol also arrives from a URL parameter and was going straight into a
    path."""
    from . import atomicio
    fname = scoring.record_path(record.get("symbol") or "")
    atomicio.write_json(fname, record)
    return fname
