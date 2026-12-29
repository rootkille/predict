"""Auto-scoring + calibration engine.

On every analyze run (or via /api/score), expired predictions are scored
against actual prices. Rolling stats (MAE, direction accuracy, band hit-rates,
Brier score) are injected back into the LLM prompt so the system corrects its
own systematic errors over time.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from zoneinfo import ZoneInfo

from . import atomicio, config, quality

ET = ZoneInfo("America/New_York")
SCORECARD = config.DATA_DIR / "scorecard.json"

# State files that live in DATA_DIR but are NOT prediction records. Kept in
# one place: this list used to be duplicated in scoring, app.py, options.py
# and both backfill scripts, and a new state file added to only some of them
# got parsed as a prediction record.
STATE_FILES = frozenset({
    "scorecard.json", "adaptive_state.json", "settings.json", "watchlist.json",
    "paper_positions.json", "tuning_state.json", "slot_log.json", "lateday.json",
})


def is_state_file(name: str) -> bool:
    return name in STATE_FILES


# ---------------------------------------------------------------- records

_SAFE_SYMBOL = re.compile(r"[^A-Z0-9.^=_\-]")


def safe_symbol(symbol: str) -> str:
    """A symbol reduced to characters that cannot escape the data directory.

    The symbol reaches the filesystem twice — into the record's filename and
    into the glob that lists them — and it arrives from a URL query parameter.
    A symbol of '../settings' would write outside predictions/; a symbol of '*'
    would make every record match every history query. Everything a real ticker
    needs (^ . - = _ and alphanumerics) survives untouched."""
    return _SAFE_SYMBOL.sub("", (symbol or "").strip().upper())


def record_path(symbol: str, when: datetime | None = None) -> Path:
    """Where a record for `symbol` runs now. Atomic writes, sanitized name."""
    when = when or datetime.now(ET)
    return config.DATA_DIR / f"{safe_symbol(symbol)}_{when:%Y%m%d_%H%M%S}.json"


def iter_records(symbol: str | None = None):
    """Stored prediction records, newest first, optionally for one symbol.

    Two bugs this replaces, in the two places that had their own copy:

    - The file list was sliced to limit*3 BEFORE the symbol filter ran. Filenames
      sort by symbol first, so asking for history on the second symbol in
      alphabetical order could return nothing at all while dozens of records sat
      on disk — the slice had taken only the other symbol's files.
    - Sorting by filename is only a sort by time WITHIN one symbol. Mixed
      together it orders by ticker, so "the newest 20" was "the 20 newest of
      whichever ticker sorts last".

    Sorting by the record's own created_at costs one json.loads per file, which
    is the price of the answer being about time rather than about names."""
    pat = f"{safe_symbol(symbol)}_*.json" if symbol else "*.json"
    out = []
    for f in config.DATA_DIR.glob(pat):
        if is_state_file(f.name):
            continue
        try:
            r = json.loads(f.read_text())
        except Exception:
            continue
        if not isinstance(r, dict) or "prediction" not in r:
            continue
        if symbol and r.get("symbol") != symbol.upper():
            continue
        out.append((str(r.get("created_at") or ""), f, r))
    out.sort(key=lambda t: t[0], reverse=True)
    return out


# ---------------------------------------------------------------- actuals

# How far the newest available bar may sit from the target before an
# "approximate" grade stops meaning anything. Past this the prediction is not
# being graded imprecisely — it is being graded against a DIFFERENT DAY's
# tape, which is not the question that was asked.
MAX_APPROX_GAP_MIN = 24 * 60


def actual_price_at(symbol: str, target: datetime) -> tuple[float | None, str]:
    """Best-effort actual price at target time. Tries direct feed, then bridge.

    Returns (None, reason) rather than a number it cannot stand behind: a
    wrong grade is worse than no grade, because it feeds the calibration stats
    that are injected back into the LLM prompt.

    THE WINDOW HAS TO CONTAIN THE TARGET. This asked for period="1d", which
    reaches only the newest session, so any prediction not graded within about
    a day of its target found no bar at all and was dropped permanently. That
    is not a hypothetical: the 14 confident calls of 2026-12-23 — P(up) 0.62
    to 0.95, the only records that ever crossed a verdict threshold — were all
    silently discarded, and the scorecard was left holding nothing but
    coin-flip-band calls. A calibration fitted to that sample would be
    fitted to the trades the app declined to make.

    Minute bars are capped by the feed at eight days, so the lookback is
    chosen to cover the target and then walks back until it does; past that
    cap the session's DAILY close is used for a target at or after the close,
    which is what a day-horizon prediction is asking about anyway."""
    from datetime import timedelta

    for period in _periods_covering(target):
        h = quality.minute_bars(symbol, period=period)
        if h is None or h.empty:
            continue
        cand = h[h.index <= target + timedelta(minutes=1)]
        if not cand.empty and (target - cand.index[-1]) <= timedelta(minutes=10):
            return round(float(cand.Close.iloc[-1]), 2), "direct feed"

    # feed lagging or missing -> bridge
    price, method = quality.bridged_price(symbol, target)
    if price is not None:
        return price, method or "bridge"

    # a day-horizon target IS the session close, and daily bars reach further
    # back than the eight days of 1-min granularity the feed allows
    close = _daily_close(symbol, target)
    if close is not None:
        return close, "daily close"

    # last resort: the newest bar, but ONLY while it is still near the target
    h = quality.minute_bars(symbol, period="1d")
    if h is not None and not h.empty:
        gap_min = abs((h.index[-1] - target).total_seconds()) / 60.0
        if gap_min > MAX_APPROX_GAP_MIN:
            return None, (f"unavailable — target rolled over "
                          f"{gap_min / 1440:.1f} day(s) before the newest bar")
        return (round(float(h.Close.iloc[-1]), 2),
                f"latest available (approximate, {gap_min:.0f} min from target)")
    return None, "unavailable"


# Minute granularity is capped at eight days per request. Widen until the
# target is inside the window rather than guessing one period that fits.
_MINUTE_PERIODS = ("1d", "3d", "5d", "7d")


def _periods_covering(target: datetime) -> tuple[str, ...]:
    """Lookback periods to try, nearest first. Each reaches further back, so
    the first one whose window contains the target wins and the rest are never
    fetched."""
    return _MINUTE_PERIODS


def _daily_close(symbol: str, target: datetime) -> float | None:
    """The close of the target's own session, for a target at or after the
    close. None when that session is not in the daily history, or when the
    target is mid-session and a daily close would answer a different question
    than the one asked."""
    try:
        import yfinance as yf
        h = yf.Ticker(symbol).history(period="1mo", interval="1d")
    except Exception:
        return None
    if h is None or h.empty:
        return None
    day = target.date()
    for idx, row in h.iterrows():
        stamp = idx.date() if hasattr(idx, "date") else idx
        if stamp != day:
            continue
        # only a target at or after the 16:00 ET close can be answered by the
        # daily close; an 11:00 target wants the tape at 11:00
        close_et = target.replace(hour=16, minute=0, second=0, microsecond=0)
        if target < close_et:
            return None
        try:
            close = float(row["Close"])
        except Exception:
            return None
        # the feed can list a session before it has the close; NaN is no price
        return round(close, 2) if close == close else None
    return None


def _lean_delta(rec: dict, sig: dict) -> tuple[float, str]:
    """(delta, basis) for the counterfactual lean P&L.

    The chain-solved delta of the actual quoted strike when one exists; the
    ATM 0.5 otherwise. The basis travels with the number because the two are
    not interchangeable: an OTM contract solved from its own mid can be a
    quarter of an ATM's, and a grader that silently assumes 0.5 on a 0.25-delta
    fill overstates the loss as well as the gain."""
    from . import options
    try:
        d = options.strike_delta(rec.get("chain_slice"),
                                 (rec.get("snapshot_at_analysis") or {}).get("spot"),
                                 str(sig.get("side") or "call").lower(),
                                 sig.get("strike"))
        if d:
            return float(d), "chain"
    except Exception:
        pass
    return options.ATM_DELTA, "atm_assumed"


# ---------------------------------------------------------------- scoring

# Nothing learned from grades is applied before this many. Same number as the
# controller's, imported rather than retyped.
from .adaptive import MIN_APPLY_N as MIN_LEARN_N  # noqa: E402


def target_was_open(target) -> bool:
    """Did the exchange have a tape at this target time?

    2026-12-25 was graded: the forecast was stored while the calendar lacked
    that holiday, and the grader then found the nearest earlier bar and called
    it the answer. The close itself counts as open; 14:00 on a 13:00 half day
    does not."""
    try:
        t = datetime.fromisoformat(target) if isinstance(target, str) else target
        t = t.replace(tzinfo=ET) if t.tzinfo is None else t.astimezone(ET)
    except Exception:
        return False
    if not config.is_trading_day(t.date()):
        return False
    m = t.hour * 60 + t.minute
    return config.MARKET_OPEN_MIN <= m <= config.session_close_min(t.date())


def horizon_bucket(tmin) -> str:
    """30-minute, day and longer forecasts are never scored together."""
    if tmin is None:
        return "other"
    t = float(tmin)
    return ("intraday_short" if t <= 60 else "intraday" if t <= 390
            else "weekly" if t <= 390 * 5 else "longer")


HORIZON_NAMES = {"intraday_short": "30-minute", "intraday": "Day (close)",
                 "weekly": "Up to 1 week", "longer": "Over 1 week",
                 "other": "Unknown"}


def verdict_fields(prob_up, spot, actual) -> dict:
    """The verdict the CALL/PUT gate WOULD have issued, graded on the outcome.

    call_min_prob / put_max_prob govern a CALL-or-PUT decision, and until this
    existed nothing recorded what that decision was: score_record graded
    prediction["direction"], the point forecast's SIGN, and never read prob_up.
    The scorecard therefore could not answer the only question the thresholds
    are fitted against.

    That mattered. Sweeping the two thresholds across the 27 graded records on
    2026-12-28, 1400 of 2116 pairs tied at a perfect score — every record above
    P(up) 0.62 went up, every record below 0.55 went down or flat. Perfect
    separation over two trending days leaves the likelihood with no interior
    maximum to find: there was nothing to fit, and the scorecard as it stood
    could not have shown that.

    Shared by score_record and by the backfill in score_all, so the two cannot
    drift into grading the same record two ways.

    The thresholds are read NOW and cannot be recovered from a prediction
    record, which stores no verdict — so the pair actually used is returned
    beside the verdict. Each entry stays self-describing, and changing a
    threshold later does not silently reinterpret history.

    Graded on the RAW sign, not the ±0.05% deadband direction_hit uses: a CALL
    bought into a flat tape still loses its premium, so "flat" is not a win
    here, and the raw sign is the cleaner target for the question the thresholds
    are fitted against — whether P(up) is associated with up. The move is stored
    so a cost-based regrade is possible later without re-scoring.
    """
    if prob_up is None or not spot or not actual:
        return {}
    try:
        from . import options as _opt
        _cfg = _opt._cfg()
        cm, pm = float(_cfg["call_min_prob"]), float(_cfg["put_max_prob"])
        side = ("CALL" if float(prob_up) >= cm
                else "PUT" if float(prob_up) <= pm else "SKIP")
        out = {"verdict": side, "verdict_thresholds": [cm, pm]}
        # The move is stored for EVERY record, including a SKIP, because it does
        # not depend on the thresholds — and without it the fit is circular. A
        # sweep over candidate thresholds could otherwise only re-grade records
        # that already got a verdict under the shipped pair, so it could never
        # see what a DIFFERENT threshold would have done with the records that
        # were skipped. That is exactly the counterfactual a threshold is fitted
        # against. (Found 2026-12-28: the first version stored the move only for
        # non-SKIP, and the sweep it was written for returned 598 tied pairs and
        # a nonsense optimum at put_max 0.95 — "PUT almost always" — because it
        # had 15 records to choose from instead of 27.)
        move_pct = (float(actual) / float(spot) - 1.0) * 100.0
        out["verdict_move_pct"] = round(move_pct, 3)
        if side == "SKIP":
            return out
        up = move_pct > 0
        out["verdict_hit"] = bool(up if side == "CALL" else not up)
        return out
    except Exception:
        return {}  # degraded, not fatal: the grade itself still lands


def score_record(rec: dict) -> dict | None:
    """Score one stored prediction record. Returns score dict or None if not yet due."""
    hz = rec.get("horizon", {})
    target_s = hz.get("target_et")
    if not target_s:
        return None
    target = datetime.fromisoformat(target_s)
    now = datetime.now(ET)
    if now < target:
        return None  # not due yet
    if not target_was_open(target):
        return {"error": "excluded — the market was closed at the target time"}

    pred = rec.get("prediction") or {}
    spot = (rec.get("snapshot_at_analysis") or {}).get("spot")
    if spot is None:
        return None

    actual, method = actual_price_at(rec["symbol"], target)
    if actual is None:
        return {"error": f"actual price unavailable ({method})"}

    score = {
        "symbol": rec["symbol"],
        "horizon": hz.get("label"),
        "horizon_tmin": hz.get("trading_minutes_ahead"),
        "target_et": target_s,
        "actual": actual,
        "actual_method": method,
        "spot_at_analysis": spot,
        "scored_at": now.isoformat(timespec="seconds"),
        "trigger": rec.get("trigger"),
        "prob_up": pred.get("prob_up"),
    }

    pp = pred.get("point_prediction")
    if pp:
        score["point_error"] = round(pp - actual, 2)
        score["point_error_pct"] = round((pp / actual - 1) * 100, 3)
        score["point_hit"] = abs(pp - actual) <= 0.005 * actual  # within 0.5%
        # signed residual: positive = we over-predicted. Used for bias correction.
        score["residual_pct"] = round((pp / actual - 1) * 100, 3)

    # naive baseline: "predict today's spot" — the bar any model must beat.
    # This used to be a COPY of point_hit, which made the skill-vs-naive trust
    # meter compare the model against itself and report skill 0 by construction.
    # It is now the same 0.5% tolerance applied to the naive error, and it no
    # longer depends on point_hit existing (a record with no point_prediction
    # used to raise KeyError here).
    score["naive_error_pct"] = round((spot / actual - 1) * 100, 3)
    score["naive_hit"] = abs(spot - actual) <= 0.005 * actual

    r85 = pred.get("range_85")
    if r85 and len(r85) == 2:
        score["in_85"] = bool(r85[0] <= actual <= r85[1])

    mr = pred.get("max_range")
    if mr and len(mr) == 2:
        score["in_max"] = bool(mr[0] <= actual <= mr[1])

    # counterfactual trade P&L for the grade: what the lean would have netted
    # per contract to the target under the endpoint rule (TP crossed -> TP,
    # SL crossed -> SL, else held to the time stop), net of round-trip cost.
    # Calibration feedback in P&L, not just in band containment — the line a
    # trader actually reads.
    sig = rec.get("options_signal") or {}
    prem = sig.get("premium_x100")
    if sig.get("side") and spot and actual and prem:
        sign = 1 if str(sig.get("side")).lower() == "call" else -1
        pts = (actual - spot) * sign
        exit_tag = "target"
        tp, sl = sig.get("exit_target"), sig.get("exit_stop")
        if tp is not None and (actual - tp) * sign >= 0:
            pts, exit_tag = abs(tp - spot), "tp"
        elif sl is not None and (actual - sl) * sign <= 0:
            pts, exit_tag = -abs(spot - sl), "sl"
        # Index points are NOT dollars-per-contract. `pts * 100` assumes delta
        # 1.0 — as if every point of index move moved the contract a point. An
        # ATM contract moves about half that (delta ~0.5) and an OTM one less
        # still, so the old line printed a P&L roughly double the real one on
        # the trade it was grading. Use the contract's own solved delta when a
        # chain is available, the ATM 0.5 otherwise, and say which.
        delta, basis = _lean_delta(rec, sig)
        score["lean_side"] = sig.get("side")
        score["lean_exit"] = exit_tag
        score["lean_delta"] = delta
        score["lean_delta_basis"] = basis
        score["lean_pnl_usd"] = round(
            pts * delta * 100 - prem * (1 + sig.get("cost_pct", 20.0) / 100.0))

    direction = pred.get("direction")
    # "none" is an abstention: neither right nor wrong
    if direction and direction != "none" and spot:
        move_pct = (actual / spot - 1.0) * 100.0
        # deadband: a sub-±0.05% tape is FLAT, not a direction. Stored on the
        # entry so the message can explain a dir ✗ on a 2-cent move as a
        # non-move instead of implying the sign was wrong.
        actual_dir = ("up" if move_pct > 0.05
                      else "down" if move_pct < -0.05 else "flat")
        score["actual_dir"] = actual_dir
        if direction == "flat":
            # a flat call is right when the market genuinely didn't move
            score["direction_hit"] = abs(move_pct) < 0.1
        else:
            score["direction_hit"] = bool(direction == actual_dir)

    prob_up = pred.get("prob_up")
    if prob_up is not None:
        actual_up = 1.0 if actual > spot else 0.0
        score["brier"] = round((float(prob_up) - actual_up) ** 2, 4)
        # paired comparison for the α auto-tuner: when this prediction was
        # stabilized, the raw sampled prob is kept — grading BOTH against
        # the same outcome is exactly the signal the tuner learns from
        raw_p = pred.get("prob_up_raw")
        if raw_p is not None:
            score["prob_up_raw"] = float(raw_p)
            score["brier_raw"] = round((float(raw_p) - actual_up) ** 2, 4)
            score["alpha_used"] = (rec.get("prob_stabilization") or {}).get("alpha")

    # see verdict_fields: grades the CALL/PUT gate itself, which nothing above
    # reads — direction_hit grades the point forecast's sign
    score.update(verdict_fields(prob_up, spot, actual))

    return score


def score_all() -> list[dict]:
    """Score every expired, unscored prediction file, then self-heal:
    each new score is diagnosed (why the error) and fed to the adaptive
    controller (correct the parameters). Writes scorecards + adaptive state."""
    from . import adaptive, diagnose

    results = []
    existing = load_scorecard()
    # key includes created_at: two predictions for the same (symbol, target) —
    # e.g. a manual analyze and an automated one — are BOTH graded
    by_key = {(e.get("symbol"), e.get("target_et"), e.get("created_at")): e for e in existing}
    scored_keys = set(by_key)
    # legacy entries (scored before created_at was part of the key) match by
    # (symbol, target) alone, so old predictions are never re-scored
    legacy_keys = {(e.get("symbol"), e.get("target_et")) for e in existing if not e.get("created_at")}
    backfilled = False
    for f in sorted(config.DATA_DIR.glob("*.json")):
        if is_state_file(f.name):
            continue
        try:
            rec = json.loads(f.read_text())
        except Exception:
            continue
        key = (rec.get("symbol"), (rec.get("horizon") or {}).get("target_et"),
               rec.get("created_at"))
        sym_tgt = (key[0], key[1])

        # A calibration reset clears the CONTROLLER's learned parameters, so
        # the next pass must not let it silently re-learn what was discarded
        # (happened 2026-12-23 17:47). It must NOT clear the GRADES.
        #
        # This used to `continue` past the whole record, which threw the grade
        # away too — and a prediction that happened, whose outcome is knowable,
        # is evidence about calibration no matter when the reset button was
        # pressed. Deleting it destroys the very sample needed to refit the
        # thresholds the reset was meant to re-derive. On 2026-12-28 that had
        # left the scorecard holding eleven coin-flip-band calls and none of
        # the fourteen predictions that ever crossed a verdict threshold.
        #
        # So pre-reset records are graded, diagnosed and kept; they are simply
        # not fed to the controller. Same shape as the approximate-grade rule
        # further down, which already separates "worth recording" from "worth
        # learning from".
        pre_reset = False
        try:
            from . import adaptive as _adaptive
            _ep = _adaptive.reset_epoch(key[0])
            if _ep:
                _e = datetime.fromisoformat(_ep)
                _c = datetime.fromisoformat(rec.get("created_at") or "")
                if _c.tzinfo is None and _e.tzinfo is not None:
                    _c = _c.replace(tzinfo=_e.tzinfo)
                pre_reset = bool(_c < _e)
        except Exception:
            pass

        # backfill: predictions graded BEFORE the self-healing controller existed
        # get fed to it once, using context recovered from the original record
        entry = by_key.get(key)
        if entry is not None and "self_healing" not in entry:
            entry["_prob_up"] = (rec.get("prediction") or {}).get("prob_up")
            entry["_pred_sigma_pct"] = ((rec.get("snapshot_at_analysis") or {}).get("sigma_pct")
                                        or (rec.get("features") or {}).get("horizon_sigma_pct"))
            if pre_reset:
                entry["self_healing"] = {
                    "skipped": "predates the calibration reset — graded, not fed"}
                # still a backfill: an existing entry was edited, and without
                # this flag nothing triggers the persist at all, so the mark
                # never reaches the file and the next pass tries again
                backfilled = True
            else:
                try:
                    entry["self_healing"] = adaptive.update(entry) or {"backfilled": True}
                    backfilled = True
                except Exception:
                    entry["self_healing"] = {}
            entry.pop("_prob_up", None)
            entry.pop("_pred_sigma_pct", None)

        # backfill: grades recorded BEFORE verdict_fields existed carry no
        # verdict, and they are never re-scored — score_all skips anything in
        # scored_keys. Without this the measurement would apply only to future
        # grades, and the records already on disk would stay unfittable.
        # prob_up lives on the prediction record, not the entry, so the join
        # here is the only way to recover it.
        #
        # Fills MISSING fields rather than requiring the whole verdict to be
        # absent. An entry already carrying a verdict keeps it — the pair it was
        # graded under is part of the record — but a field that is simply not
        # there yet (a SKIP written before the move was stored for skips, say)
        # is filled in. The move does not depend on the thresholds, so filling
        # it cannot reinterpret anything.
        if entry is not None:
            vf = verdict_fields((rec.get("prediction") or {}).get("prob_up"),
                                entry.get("spot_at_analysis"),
                                entry.get("actual"))
            # derived copies for the per-horizon record; the forecast itself
            # is never edited
            vf["prob_up"] = (rec.get("prediction") or {}).get("prob_up")
            vf["trigger"] = rec.get("trigger")
            missing = {k: v for k, v in vf.items() if k not in entry}
            if missing:
                entry.update(missing)
                # without this flag nothing triggers the persist, so the fields
                # never reach the file and the next pass redoes the work
                backfilled = True

        if key in scored_keys or (sym_tgt in legacy_keys and not any(
                e.get("created_at") and (e.get("symbol"), e.get("target_et")) == sym_tgt
                for e in existing)):
            # already graded under this exact key, or graded under the legacy key
            continue
        try:
            s = score_record(rec)
        except Exception as e:
            s = {"error": str(e)}
        if s and "error" not in s:
            s["created_at"] = rec.get("created_at")
            # context the adaptive layer + diagnosis need from the original record
            s["_prob_up"] = (rec.get("prediction") or {}).get("prob_up")
            s["_pred_sigma_pct"] = ((rec.get("snapshot_at_analysis") or {}).get("sigma_pct")
                                    or (rec.get("features") or {}).get("horizon_sigma_pct"))
            # 1) diagnose WHY (audit trail; stays in scorecard for review)
            try:
                s["diagnosis"] = diagnose.diagnose(s, rec)
            except Exception:
                s["diagnosis"] = []
            # 2) heal: one bounded update step per scored prediction — but
            #    approximate grades (bridge/latest-available) are diagnosis-only;
            #    feeding them to the controller would teach it noise
            approximate = "approximate" in (s.get("actual_method") or "")
            if approximate:
                s["self_healing"] = {"skipped": "approximate actual — not fed to controller"}
            elif pre_reset:
                # graded and kept, but the controller starts from the reset,
                # not from a record it was told to forget
                s["self_healing"] = {
                    "skipped": "predates the calibration reset — graded, not fed"}
                s["pre_reset"] = True
            else:
                try:
                    s["self_healing"] = adaptive.update(s)
                except Exception:
                    s["self_healing"] = {}
                counted_before = "duplicate" in (s["self_healing"] or {})
                # α auto-tuner: same exactness rule — paired Briers from
                # stabilized predictions steer the stabilizer's trust param
                try:
                    from . import tuning
                    tchg = {} if counted_before else tuning.update_from_score(s)
                    if tchg:
                        s["alpha_tuning"] = tchg
                except Exception:
                    pass
            s.pop("_prob_up", None)
            s.pop("_pred_sigma_pct", None)
            existing.append(s)
            results.append(s)
    if results or backfilled:
        _persist_scorecard(existing)
    try:
        adaptive.roll_daily()      # one capped step a day, after the close
    except Exception:
        pass
    return results


# Fields a backfill may add to an entry that is already on disk. Filled in only
# when missing, so a field another pass landed is never rewritten.
_BACKFILL_FIELDS = ("self_healing", "verdict", "verdict_thresholds",
                    "verdict_hit", "verdict_move_pct", "pre_reset",
                    "prob_up", "trigger")


def _persist_scorecard(mine: list) -> None:
    """Merge our grades into the on-disk scorecard, under the lock.

    score_all() reads the file and then spends seconds per prediction fetching
    actual prices before it writes. Holding the lock across that would block
    every other process for minutes, so the merge happens at the END: re-read
    whatever is on disk now — another pass may have landed grades while we
    worked — and append only the keys we are missing.

    This is the fix for the lost-update race. Two passes used to each write
    their whole in-memory list, so whichever finished second erased the
    other's grades; and because write_text truncates before writing, a crash
    mid-write left a file that load_scorecard read as "no history", which the
    next pass then faithfully overwrote. The entire calibration evidence base
    could vanish from a single overlap, with nothing logged.
    """
    def _merge(cur):
        if not isinstance(cur, list):
            cur = []
        seen = {(e.get("symbol"), e.get("target_et"), e.get("created_at"))
                for e in cur if isinstance(e, dict)}
        for e in mine:
            if not isinstance(e, dict):
                continue
            k = (e.get("symbol"), e.get("target_et"), e.get("created_at"))
            if k in seen:
                # A grade already on disk is never overwritten — that is the
                # race fix above, and it stays. But the BACKFILLS edit an
                # existing entry in place, and skipping the key meant those
                # edits were persisted as nothing at all: score_all set the
                # field, flagged backfilled, and the merge then dropped the
                # entry because its key was already present. The backfill had
                # therefore never reached the file. Fill in only MISSING fields
                # on the entry the merge re-read, which cannot erase a grade
                # another pass landed.
                if not (e.get("self_healing") or e.get("verdict")):
                    continue
                for c in cur:
                    if not (isinstance(c, dict)
                            and (c.get("symbol"), c.get("target_et"),
                                 c.get("created_at")) == k):
                        continue
                    for field in _BACKFILL_FIELDS:
                        if field not in c and field in e:
                            c[field] = e[field]
                continue
            seen.add(k)
            cur.append(e)
        return cur

    atomicio.update_json(SCORECARD, _merge, [])


def load_scorecard() -> list:
    """The scored history. An unreadable file is quarantined, not erased.

    read_json_or_default moves a corrupt scorecard.json aside before
    returning the empty default, so the grades survive in
    scorecard.json.corrupt-<ts> and the next save cannot overwrite them.
    """
    data = atomicio.read_json_or_default(SCORECARD, [])
    return data if isinstance(data, list) else []


# ---------------------------------------------------------------- calibration stats

def valid_entries(symbol: str | None = None, horizon: str | None = None) -> list:
    """Grades that may be counted: exact price, market open at the target."""
    return [e for e in load_scorecard()
            if "error" not in e
            and "approximate" not in (e.get("actual_method") or "")
            and (not e.get("target_et") or target_was_open(e["target_et"]))
            and (symbol is None or e.get("symbol") == symbol)
            and (horizon is None
                 or horizon_bucket(e.get("horizon_tmin")) == horizon)]


def headline(entries: list) -> list:
    """One forecast per window. 13:35 and 13:45 describe the same move, so
    counting both counts one outcome twice. Manual runs never count. Records
    from before `trigger` existed: the first in the window stands."""
    out, seen = [], set()
    for e in sorted(entries, key=lambda e: str(e.get("created_at") or "")):
        if e.get("trigger") == "manual":
            continue
        c = e.get("created_at")
        if c:
            b = horizon_bucket(e.get("horizon_tmin"))
            try:
                t = datetime.fromisoformat(c)
                win = (f"{t:%Y%m%d%H}{t.minute // 30}" if b == "intraday_short"
                       else str(e.get("target_et"))[:10])
            except ValueError:
                win = c
            k = (e.get("symbol"), b, win)
            if k in seen:
                continue
            seen.add(k)
        out.append(e)
    return out


def wilson(hits: int, n: int, z: float = 1.96) -> list | None:
    """95% interval for a hit rate; stays inside 0-1 on small samples."""
    if not n:
        return None
    p, d = hits / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(max(mid - half, 0.0), 3), round(min(mid + half, 1.0), 3)]


def _dir_cfg() -> tuple[float, float]:
    try:
        from . import settings
        ps = settings.load()["predict"]
        return float(ps["direction_up_min"]), float(ps["direction_down_max"])
    except Exception:
        return 0.55, 0.45


def direction_call(e: dict, cfg: tuple | None = None) -> bool | None:
    """Was the direction right? None = no call was made, or no move happened.

    Every entry is judged by the app's one rule on its stored P(up), against
    the raw sign of the move. The old test required a move over 0.05%, which
    scores a pure coin flip well under 50% and made 50% the wrong yardstick."""
    p, spot, actual = e.get("prob_up"), e.get("spot_at_analysis"), e.get("actual")
    if p is None or not spot or actual is None:
        return None
    up, down = cfg or _dir_cfg()
    if down < float(p) < up or actual == spot:
        return None
    return (float(p) >= up) == (float(actual) > float(spot))


PROVEN_MIN_N, PROVEN_MIN_DAYS = 100, 20


def horizon_record(symbol: str | None = None) -> list[dict]:
    """The accuracy record, one row per horizon, never pooled."""
    cfg, rows = _dir_cfg(), []
    for b, name in HORIZON_NAMES.items():
        raw = valid_entries(symbol, b)
        ents = headline(raw)
        if not ents:
            continue
        calls = [c for c in (direction_call(e, cfg) for e in ents) if c is not None]
        band = [e["in_85"] for e in ents if "in_85" in e]
        err = [(abs(e["point_error_pct"]), abs(e["naive_error_pct"])) for e in ents
               if "point_error_pct" in e and "naive_error_pct" in e]
        naive = sum(n for _, n in err)
        br = [(float(e["prob_up"]) - (e["actual"] > e["spot_at_analysis"])) ** 2
              for e in ents if e.get("prob_up") is not None
              and e.get("actual") is not None and e.get("spot_at_analysis")]
        days = len({(e.get("target_et") or "")[:10] for e in ents})
        ci = wilson(sum(calls), len(calls))
        skill = round(1 - sum(m for m, _ in err) / naive, 3) if naive else None
        proven = bool(ci and ci[0] > 0.5 and (skill or 0) > 0
                      and len(calls) >= PROVEN_MIN_N and days >= PROVEN_MIN_DAYS)
        rows.append({
            "horizon": b, "name": name, "n": len(ents), "days": days,
            "left_out": len(raw) - len(ents),
            "n_calls": len(calls),
            "hit_rate": round(sum(calls) / len(calls), 3) if calls else None,
            "hit_ci": ci,
            "band85": round(sum(band) / len(band), 3) if band else None,
            "n_band": len(band), "skill_vs_no_change": skill,
            "brier": round(sum(br) / len(br), 3) if br else None,
            "n_brier": len(br), "proven": proven,
            "label": "Beats a coin flip so far" if proven else "Not proven",
        })
    return rows


def calibration_stats(min_samples: int = 3, horizon: str | None = None,
                      symbol: str | None = None) -> dict:
    """Rolling accuracy stats + suggested corrections for the prompt.

    Pass `horizon` whenever a forecast will read the result: pooled rates mix
    different questions."""
    # Approximate grades are excluded here for the SAME reason score_all
    # keeps them out of the adaptive controller: actual_price_at's last-resort
    # fallback returns today's close however far the target has rolled over,
    # so a prediction whose target day has passed gets graded against a price
    # from a different day. Those used to flow into MAE / Brier / direction
    # accuracy — and calibration_stats() is injected into the LLM prompt, so
    # bogus grades were shaping the next prediction.
    entries = headline(valid_entries(symbol, horizon))
    if len(entries) < min_samples:
        return {"n": len(entries), "note": f"insufficient scored samples (<{min_samples})"}

    def rate(key):
        vals = [e[key] for e in entries if key in e]
        return (round(sum(vals) / len(vals), 3), len(vals)) if vals else (None, 0)

    point_errs = [abs(e["point_error_pct"]) for e in entries if "point_error_pct" in e]
    mae = round(sum(point_errs) / len(point_errs), 3) if point_errs else None
    naive_errs = [abs(e["naive_error_pct"]) for e in entries if "naive_error_pct" in e]
    naive_mae = round(sum(naive_errs) / len(naive_errs), 3) if naive_errs else None
    # skill vs naive baseline: >0 means we beat "predict spot"; this is THE trust meter
    skill = round(1 - mae / naive_mae, 3) if (mae is not None and naive_mae) else None
    dir_hit, n_dir = _dir_rate(entries)
    in85, n85 = rate("in_85")
    in_max, n_max = rate("in_max")
    point_hit, n_ph = rate("point_hit")
    briers = [e["brier"] for e in entries if "brier" in e]
    brier = round(sum(briers) / len(briers), 3) if briers else None

    # How many DISTINCT market days the sample spans. n alone cannot show this,
    # and the prompt is written from n: on 2026-12-28 the scorecard held 29
    # grades whose direction accuracy read 0.61, but 16 of those grades were
    # targets on ONE trending day (2026-12-23, +0.83%) where every call said up
    # and was right. A forecaster told "direction accuracy: 0.61" with no idea
    # the sample is three days wide has no way to know it is one good Tuesday.
    # The spread travels with the rate so the prompt can say how thin it is.
    days = sorted({(e.get("target_et") or "")[:10] for e in entries
                   if (e.get("target_et") or "")})

    # Verdict accuracy — the number the CALL/PUT thresholds are fitted against.
    #
    # Only entries graded under the pair in force NOW are pooled. An entry
    # carrying a different pair is one threshold's record being scored against
    # another's, which is worse than omitting it; those are counted as `stale`
    # rather than dropped silently. `days` is reported beside `n` on purpose:
    # 15 verdicts landing on one trending day is not a sample of 15, and the
    # 2026-12-28 sweep that motivated this block was fooled by exactly that.
    vstats: dict[str, dict] = {}
    stale = 0
    try:
        from . import options as _opt
        _cur = (_opt._cfg()["call_min_prob"], _opt._cfg()["put_max_prob"])
        _cur = (float(_cur[0]), float(_cur[1]))
    except Exception:
        _cur = None
    for e in entries:
        side = e.get("verdict")
        if side in (None, "SKIP") or "verdict_hit" not in e:
            continue
        pair = e.get("verdict_thresholds")
        if _cur is None or not isinstance(pair, (list, tuple)) or len(pair) != 2 \
                or (float(pair[0]), float(pair[1])) != _cur:
            stale += 1
            continue
        d = vstats.setdefault(side, {"n": 0, "hit": 0, "days": set()})
        d["n"] += 1
        d["hit"] += 1 if e["verdict_hit"] else 0
        day = (e.get("target_et") or "")[:10]
        if day:
            d["days"].add(day)
    verdict = {}
    for side, d in vstats.items():
        verdict[side] = {"n": d["n"], "hit": d["hit"],
                         "accuracy": round(d["hit"] / d["n"], 3),
                         "days": len(d["days"])}
    if verdict:
        verdict["_thresholds"] = list(_cur)
        verdict["_stale"] = stale

    # suggested corrections
    hints = []
    # Thinness first, and stated as a limit on READING the numbers below rather
    # than as a correction to the method. Every other hint assumes the rate is
    # established; a rate measured over two trending days is not, and the
    # "direction accuracy is coin-flip" hint below would not fire on a 0.61 that
    # came from one good Tuesday. Ordered first so it qualifies the rest.
    if days and len(days) < THIN_SAMPLE_DAYS:
        hints.append(
            f"this track record spans only {len(days)} market day(s) "
            f"({', '.join(days)}) — read every rate below as provisional, "
            f"not established. A day that trended one way makes every call "
            f"that day look right.")
    if in85 is not None and n85 >= 5:
        if in85 < 0.75:
            hints.append(f"85% bands only hit {in85:.0%} — widen ranges by ~25%")
        elif in85 > 0.95 and n85 >= 8:
            hints.append(f"85% bands hit {in85:.0%} — ranges may be too wide; tighten ~10%")
    if dir_hit is not None and n_dir >= 5 and dir_hit < 0.55:
        hints.append(f"direction accuracy {dir_hit:.0%} is coin-flip — reduce directional confidence, lean flat")
    if skill is not None:
        if skill < 0:
            hints.append(f"MAE worse than naive 'predict spot' baseline (skill {skill:+.0%}) — defer more heavily to spot/vol anchors")
        elif skill > 0.15:
            hints.append(f"beating naive baseline by {skill:.0%} — signal is real, keep current methodology")

    return {
        "n": len(entries),
        "days": len(days),
        "mae_pct": mae,
        "naive_mae_pct": naive_mae,
        "skill_vs_naive": skill,
        "direction_accuracy": dir_hit,
        "band85_hit_rate": in85,
        "maxrange_hit_rate": in_max,
        "point_hit_rate_0.5pct": point_hit,
        "mean_brier": brier,
        "verdict": verdict or None,
        "correction_hints": hints,
        "recent": entries[-5:],
        "trend": _trend(entries),
    }


# Below this many distinct market days, the track record is reported as
# provisional. Chosen as "a week of sessions", not tuned: the point is that a
# rate measured over a handful of days cannot separate skill from a day that
# happened to trend, and no number of intraday calls changes that.
THIN_SAMPLE_DAYS = 5

TREND_WINDOW = 8  # graded grades per window: recent vs the one before it


def _trend(entries: list[dict]) -> dict:
    """Rolling improvement meter: cumulative stats cannot show whether the
    tool is getting BETTER — they only average. Compare the last W grades
    against the W before (chronological scorecard order) on the two metrics
    that matter: Brier (probability honesty) and direction hit rate."""
    W = TREND_WINDOW

    def window_stats(ws):
        if not ws:
            return None

        def rate(key):
            vals = [e[key] for e in ws if key in e]
            return round(sum(vals) / len(vals), 3) if vals else None

        errs = [abs(e["point_error_pct"]) for e in ws if "point_error_pct" in e]
        brs = [e["brier"] for e in ws if "brier" in e]
        d, nd = _dir_rate(ws)
        # sample sizes travel with the rates: direction skips abstentions,
        # Brier does not, so the two describe different forecasts
        return {"n": len(ws), "dir": d, "n_dir": nd, "n_brier": len(brs), "band": rate("in_85"),
                "brier": round(sum(brs) / len(brs), 3) if brs else None,
                "mae": round(sum(errs) / len(errs), 3) if errs else None}

    recent = window_stats(entries[-W:])
    prior = window_stats(entries[-2 * W:-W])
    t = {"window": W, "recent": recent, "prior": prior, "direction": None}
    if recent and prior:
        votes = 0
        if recent["brier"] is not None and prior["brier"] is not None:
            votes += 1 if recent["brier"] < prior["brier"] else -1 if recent["brier"] > prior["brier"] else 0
        if recent["dir"] is not None and prior["dir"] is not None:
            votes += 1 if recent["dir"] > prior["dir"] else -1 if recent["dir"] < prior["dir"] else 0
        t["direction"] = "improving" if votes > 0 else "degrading" if votes < 0 else "flat"
    return t


def _dir_rate(entries: list) -> tuple[float | None, int]:
    """Direction hit rate by the one rule. Entries graded before P(up) was
    stored on the grade keep the hit they were given."""
    cfg = _dir_cfg()
    v = [c for c in ((direction_call(e, cfg) if e.get("prob_up") is not None
                      else e.get("direction_hit")) for e in entries)
         if c is not None]
    return (round(sum(v) / len(v), 3), len(v)) if v else (None, 0)


# ---------------------------------------------------------------- residual bias correction

def bias_correction(symbol: str, horizon_tmin: float | None) -> tuple[float, int] | None:
    """Learned systematic bias for (symbol, horizon bucket) from scored history.

    Returns (mean_signed_residual_pct, n_samples) or None if insufficient data.
    A positive residual means we historically OVER-predict; the caller subtracts it.
    Horizon buckets keep the estimate stable: <=60min, <=1day, <=1week, longer.
    """
    b = horizon_bucket(horizon_tmin)
    residuals = [
        e["residual_pct"] for e in headline(valid_entries(symbol, b))
        if "residual_pct" in e
    ]
    if len(residuals) < MIN_LEARN_N:
        return None
    return round(sum(residuals) / len(residuals), 4), len(residuals)
