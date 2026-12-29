"""Session board — the trading day as a slot map.

An intraday options trader doesn't need one close prediction; they need a
plan for each 30-minute slot of the session:

  * how much movement is PRICED into each slot (deterministic sigma ladder —
    session vol scaled by sqrt(time) with a U-shaped intraday profile:
    the opening and closing slots carry the day's movement, midday drifts),
  * where the invalidation lines are (prev close, open, opening range, VWAP,
    day high/low),
  * what the system currently thinks for each slot (the 30-min cron verdicts
    drop into their slot as they're generated), and
  * whether each call actually hit — the intraday scoreboard fills in as
    slots complete.

Three data layers, in order of authority:
  1. deterministic — slot corridors, levels, realized moves (this module)
  2. live opinions — stored prediction records (options verdicts, stabilized
     P(up)) mapped to the slot they were made for
  3. outcomes — actual slot moves from 1-min bars, graded vs the opinion

No LLM is called here: the board is measurement and aggregation, not
opinion. Opinions arrive through the regular 30-min pipeline.

Variance budget: slot sigmas are normalized so the SUM of slot variances
equals the session variance — the ladder cannot invent movement the daily
vol doesn't support.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, time as dtime, timedelta
from zoneinfo import ZoneInfo

from . import config, data, quality, signals

ET = ZoneInfo("America/New_York")

SLOT_MINUTES = 30
# Standard equity/index option multiplier: gross $ per point per contract.
# Same convention the options layer uses for its $/ct exit plan.
CONTRACT_MULT = 100
# U-shaped intraday vol: opening + closing slots carry the day's moves,
# midday is drift (half-hour option-return studies show the 9:30-10:00 and
# pre-close intervals dominate; mid-session is mostly noise/reversal).
U_END, U_MID = 1.35, 0.75   # weight at session edges vs middle


# ---------------------------------------------------------------- slot grid

def session_slots(now_et: datetime | None = None) -> list[dict]:
    """The day's 30-min slots from open to (half-day-aware) close, each with
    its U-shaped variance weight normalized so total variance = session."""
    now_et = now_et or datetime.now(ET)
    d = now_et.date()
    if not config.is_trading_day(d):
        return []
    cm = config.session_close_min(d)
    close = now_et.replace(hour=cm // 60, minute=cm % 60,
                           second=0, microsecond=0)
    open_t = now_et.replace(hour=9, minute=30, second=0, microsecond=0)
    n_slots = max(1, int((close - open_t).total_seconds() // 60 // SLOT_MINUTES))
    # U-shape by midpoint fraction of the session
    raw = []
    for i in range(n_slots):
        f = (i + 0.5) / n_slots
        w = U_MID + (U_END - U_MID) * (math.cos(2 * math.pi * f) + 1) / 2
        raw.append(w)
    mean_w = sum(raw) / len(raw)  # equal slot lengths -> normalize the mean
    slots = []
    for i, w in enumerate(raw):
        s = open_t + timedelta(minutes=SLOT_MINUTES * i)
        e = s + timedelta(minutes=SLOT_MINUTES)
        slots.append({
            "start": s.strftime("%H:%M"), "end": e.strftime("%H:%M"),
            "start_et": s.isoformat(), "end_et": e.isoformat(),
            "weight": round(w / mean_w, 3),   # variance multiplier, mean 1
            "status": "upcoming",
        })
    return slots


def slot_sigma_pts(session_sigma: float, slot: dict,
                   session_minutes: float) -> float:
    """1-sigma expected move for one slot, in % — variance budget preserved:
    sum(slot_sigma^2) over the session == session_sigma^2 (slot weights are
    variance multipliers normalized to mean 1)."""
    w = slot.get("weight", 1.0)
    frac = (SLOT_MINUTES * w) / max(session_minutes, 1.0)
    return session_sigma * math.sqrt(frac)


def intraday_factor(now_et: datetime, target: datetime) -> float:
    """Variance of window [now, target] under the U-shaped intraday vol
    profile vs under uniform sqrt(t) scaling — the correction the verdict
    layer was missing (the board already laddered; uniform scaling called
    11:00 as volatile as 09:30).

    >1 when the window concentrates on the open/close edges, <1 across
    midday. Mean of the cosine profile over the session is closed-form
    (U_MID+U_END)/2, so the ratio is exact. Returns 1.0 (no correction —
    the honest fallback) unless the WHOLE window sits inside one trading
    session; multi-day or overnight windows keep plain sqrt scaling."""
    d = now_et.date()
    if not config.is_trading_day(d) or target.date() != d:
        return 1.0
    cm = config.session_close_min(d)
    close = now_et.replace(hour=cm // 60, minute=cm % 60,
                           second=0, microsecond=0)
    open_t = now_et.replace(hour=9, minute=30, second=0, microsecond=0)
    if target > close:
        return 1.0
    start = max(now_et, open_t)          # pre-market analysis: window starts at the bell
    if target <= start:
        return 1.0
    total_min = (close - open_t).total_seconds() / 60.0
    if total_min <= 0:
        return 1.0

    def wmin(t: datetime) -> float:
        f = (t - open_t).total_seconds() / 60.0 / total_min
        return U_MID + (U_END - U_MID) * (math.cos(2 * math.pi * f) + 1) / 2

    # 1-minute numeric integration over the window (smooth cosine, tiny error)
    wsum, t = 0.0, start
    while t < target:
        wsum += wmin(t + timedelta(minutes=0.5))
        t += timedelta(minutes=1)
    win_min = (target - start).total_seconds() / 60.0
    mean_w = (U_MID + U_END) / 2.0
    # factor^2 = (window variance under U) / (window variance under uniform)
    return math.sqrt((wsum / mean_w) / win_min)


# ---------------------------------------------------------------- vol + levels

def annual_sigma_pct(symbol: str) -> tuple[float | None, str]:
    """Session-level vol as ANNUALIZED % — EWMA realized vol blended with
    the 1-day implied anchor, same philosophy as signals.enrich. Callers
    scale by sqrt(minutes / (390*252)) for the horizon they need."""
    rv = signals.realized_vol_pct(symbol)
    anchor = None
    try:
        vp = data.fetch_vol_proxies() or {}
        anchor = vp.get("^VIX1D") or vp.get("^VIX")
    except Exception:
        pass
    if rv is not None and anchor is not None:
        return round(signals.RV_WEIGHT * rv + (1 - signals.RV_WEIGHT) * anchor, 2), \
            f"RV-EWMA {rv}% / anchor {anchor}% ({int(signals.RV_WEIGHT*100)}/" \
            f"{int((1-signals.RV_WEIGHT)*100)})"
    if rv is not None:
        return rv, f"RV-EWMA {rv}%"
    if anchor is not None:
        return float(anchor), f"anchor {anchor}%"
    return None, "no vol source"


def horizon_sigma_pct(annual: float | None, minutes: float) -> float | None:
    """Annualized vol -> sigma % over `minutes` of trading time."""
    if annual is None or minutes <= 0:
        return None
    return round(annual * (minutes / (390 * 252)) ** 0.5, 3)


def levels(symbol: str, today=None) -> dict:
    """Session structure from TODAY's 1-min bars: open, day H/L, VWAP,
    opening range (first 30 min), last price. Prev close from the quote
    feed. Pre-market / holiday: bar-derived levels are omitted (the unfiltered
    '1d' feed would silently show YESTERDAY's session)."""
    today = today or datetime.now(ET).date()
    out: dict = {}
    q_last = None
    try:
        q = data.fetch_quote(symbol) or {}
        if q.get("previous_close") is not None:
            out["prev_close"] = q["previous_close"]
        if q.get("last_price") is not None:
            out["last"] = q_last = q["last_price"]
    except Exception:
        pass
    try:
        h, bars_src = quality.effective_bars(symbol)
        if bars_src and bars_src != "native":
            out["bars_source"] = bars_src   # e.g. "bridged:SPY (daily basis …)"
        if h is not None and not h.empty:
            h = h[h.index.date == today]  # today's session only
        if h is None or h.empty:
            return out
        out["open"] = round(float(h["Open"].iloc[0]), 2)
        out["day_high"] = round(float(h["High"].max()), 2)
        out["day_low"] = round(float(h["Low"].min()), 2)
        out["last"] = round(float(h["Close"].iloc[-1]), 2)
        # After the bell the exchange's own closing print is the price. The
        # last bar of a bridged tape is an estimate from SPY, and the page
        # showed both: 741.40 in the header, "last 741.87" on the board.
        now = datetime.now(ET)
        if (q_last is not None and today == now.date()
                and now.hour * 60 + now.minute >= config.session_close_min(today)):
            out["last"] = q_last
        # VWAP: volume-weighted typical price; close-based if no volume
        try:
            vol = h["Volume"]
            if vol is not None and float(vol.sum()) > 0:
                tp = (h["High"] + h["Low"] + h["Close"]) / 3
                out["vwap"] = round(float((tp * vol).sum() / vol.sum()), 2)
            else:
                out["vwap"] = round(float(h["Close"].mean()), 2)
        except Exception:
            pass
        # opening range = first 30 minutes
        or_end = h.index[0].replace(hour=10, minute=0, second=0,
                                    microsecond=0)
        or_bars = h[h.index < or_end]
        if len(or_bars):
            out["opening_range"] = [round(float(or_bars["Low"].min()), 2),
                                    round(float(or_bars["High"].max()), 2)]
    except Exception:
        pass
    return out


# ---------------------------------------------------------------- merge

def _today_records(symbol: str) -> list[dict]:
    """Today's stored prediction records for the symbol, oldest first."""
    today = datetime.now(ET).strftime("%Y%m%d")
    recs = []
    for f in sorted(config.DATA_DIR.glob(f"{symbol.upper()}_{today}_*.json")):
        try:
            recs.append(json.loads(f.read_text()))
        except Exception:
            continue
    return recs


def _slot_predictions(symbol: str, slots: list[dict]) -> dict[str, dict]:
    """Map each 30-min-horizon prediction to the slot it was made for.
    A record belongs to the slot containing its created_at when its target
    is within ~35 min (the intraday cron's shape). Close-target records
    are NOT slot opinions — they're skipped."""
    by_slot: dict[str, dict] = {}
    sched: set = set()
    for rec in _today_records(symbol):
        try:
            created = datetime.fromisoformat(rec.get("created_at") or "")
            if created.tzinfo is None:  # stored naive — it's ET wall clock
                created = created.replace(tzinfo=ET)
            target = datetime.fromisoformat(
                (rec.get("horizon") or {}).get("target_et") or "")
            if target.tzinfo is None:
                target = target.replace(tzinfo=ET)
            if (target - created).total_seconds() > 36 * 60:
                continue
            ct = created.strftime("%H:%M")
            for s in slots:
                if s["start"] <= ct < s["end"]:
                    p = rec.get("prediction") or {}
                    os_ = rec.get("options_signal") or {}
                    snap = rec.get("snapshot_at_analysis") or {}
                    pt, spot = p.get("point_prediction"), snap.get("spot")
                    # The slot keeps the forecast it was issued: the scheduled
                    # one, else the first. A later re-run used to replace it.
                    is_sched = rec.get("trigger") == "scheduled"
                    if p.get("prob_up") is None:
                        by_slot.setdefault(s["start"], {"failed": True})
                        break
                    have = by_slot.get(s["start"])
                    if have and not have.get("failed") and (
                            s["start"] in sched or not is_sched):
                        break
                    if is_sched:
                        sched.add(s["start"])
                    by_slot[s["start"]] = {
                        "spot": spot,
                        "sigma_pct": snap.get("sigma_pct"),
                        "range_85": p.get("range_85"),
                        "created_at": ct,
                        "target": target.strftime("%H:%M"),
                        "direction": p.get("direction"),
                        "prob_up": p.get("prob_up"),
                        "prob_up_raw": p.get("prob_up_raw"),
                        "confidence": p.get("confidence"),
                        "action": os_.get("action"),
                        "side": os_.get("side"),
                        "point": pt,
                        "premium_x100": os_.get("premium_x100"),
                        # gross expected $/contract for the verdict's move
                        # (100× pts) — before premium and costs
                        "move_usd": (round((pt - spot) * CONTRACT_MULT)
                                     if pt is not None and spot else None),
                        "hit": None,
                    }
                    break
        except Exception:
            continue
    return by_slot


# ---------------------------------------------------------------- session plan
#
# Future slots get a CONDITIONAL plan — a plan, not a prediction. The line:
# a CALL/PUT verdict requires the fresh information state at decision time
# (the C-trap boundary); a plan is honest because it is contingent (named
# levels that must hold), labeled (as-of provenance), provisional (replaced
# by the slot's real verdict at its open), and never graded.

def _norm_cdf(x: float) -> float:
    """Standard normal CDF — the scenario-probability transform."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _plan_inputs(symbol: str) -> dict:
    """Plan inputs from today's records: the latest run's drift signal (its
    point prediction minus its spot anchor — the current 30-min expected move)
    and the latest LLM scenario section. Both optional: with no records the
    plan degrades to lean + trigger, which need only the live levels."""
    pi: dict = {"drift_pts": None, "as_of": None, "llm_plan": {}}
    for rec in reversed(_today_records(symbol)):
        if pi["drift_pts"] is None:
            p = rec.get("prediction") or {}
            snap = rec.get("snapshot_at_analysis") or {}
            pt, spot = p.get("point_prediction"), snap.get("spot")
            if pt is not None and spot:
                pi["drift_pts"] = round(float(pt) - float(spot), 2)
                ct = rec.get("created_at") or ""
                try:
                    pi["as_of"] = datetime.fromisoformat(ct).strftime("%H:%M")
                except Exception:
                    pi["as_of"] = ct[-5:] if len(ct) >= 5 else None
        if not pi["llm_plan"]:
            for it in ((rec.get("session_plan") or {}).get("slots") or []):
                if isinstance(it, dict) and it.get("slot"):
                    pi["llm_plan"][it["slot"]] = it
        if pi["drift_pts"] is not None and pi["llm_plan"]:
            break
    return pi


def _direction_cfg() -> tuple[float, float]:
    from . import scoring
    return scoring._dir_cfg()


def plan_row(slot: dict, lv: dict, pi: dict, now_et: datetime,
             annual: float | None) -> dict:
    """A CONDITIONAL plan for a slot that hasn't opened yet.

    lean:   structural read of the tape RIGHT NOW (price vs VWAP, falling
            back to prev close) — which side of the pivot the day is on
    trigger: the level that keeps the lean valid; a break through it flips it
            (session-level — shown once in the legend, not repeated per row)
    drift:  the latest run's expected move and its size vs this slot's priced
            corridor — signal strength, not a forecast
    target: the scenario's price number for THIS slot — where price sits at
            slot end IF the drift persists (unique per slot)
    usd_drift: gross $/contract of one slot's drift (signed, 100× pts)
    p_up_if_persists: scenario math — P(slot-end price > spot now) IF the
            current drift persists at this rate. Conditional by construction:
            it answers "what follows IF X", never "X will happen".

    No action/verdict ever lands here."""
    row: dict = {
        "lean": None, "trigger": None,
        "drift_pts": pi.get("drift_pts"),
        "drift_sigma": None, "p_up_if_persists": None,
        "target": None, "usd_drift": None,
        "as_of": pi.get("as_of"),
        "llm": (pi.get("llm_plan") or {}).get(slot["start"]),
    }
    last = lv.get("last")
    pivot, pivot_name = lv.get("vwap"), "VWAP"
    if pivot is None and lv.get("prev_close") is not None:
        pivot, pivot_name = lv["prev_close"], "prev close"
    if last is not None and pivot is not None:
        lean = "up" if last > pivot else "down"
        row["lean"] = lean
        holds = "above" if lean == "up" else "below"
        row["trigger"] = f"if holds {holds} {pivot_name} {pivot}"
    anchor = lv.get("last") or lv.get("prev_close")
    drift = pi.get("drift_pts")
    if drift and anchor and annual is not None:
        # signal strength vs this slot's priced corridor
        if slot.get("sigma_pct"):
            slot_pts = anchor * slot["sigma_pct"] / 100.0
            if slot_pts > 0:
                row["drift_sigma"] = round(abs(drift) / slot_pts, 2)
        # conditional scenario: drift persists at this rate until slot end
        try:
            end_et = datetime.fromisoformat(slot["end_et"])
            if end_et.tzinfo is None:
                end_et = end_et.replace(tzinfo=ET)
            mins = max((end_et - now_et).total_seconds() / 60.0, 1.0)
            sig = horizon_sigma_pct(annual, mins)
            if sig:
                sig *= intraday_factor(now_et, end_et)
                drift_to_end = drift * (mins / float(SLOT_MINUTES))
                # the scenario's price number for THIS slot (unique per slot:
                # it grows with time-to-end under the persistence assumption)
                row["target"] = round(anchor + drift_to_end, 2)
                # gross $/contract of one slot's drift (signed, 100× pts)
                row["usd_drift"] = round(drift * CONTRACT_MULT)
                z = drift_to_end / (anchor * sig / 100.0)
                row["p_up_if_persists"] = round(_norm_cdf(z), 3)
                # An up arrow beside "P(up) 47%" and a target below spot is
                # two answers. The arrow stays only when both agree.
                up_min, down_max = _direction_cfg()
                pu = row["p_up_if_persists"]
                drift_dir = ("up" if pu >= up_min else
                             "down" if pu <= down_max else None)
                if row["lean"] != drift_dir:
                    row["structure"], row["lean"] = row["lean"], None
        except Exception:
            pass
    return row


def _next_trading_day(d) -> datetime:
    """First trading day after `d` (holiday/weekend aware, max 14 days)."""
    for i in range(1, 15):
        cand = d + timedelta(days=i)
        if config.is_trading_day(cand):
            return cand
    return d + timedelta(days=1)


def market_status(now_et: datetime | None = None) -> dict:
    """Deterministic market state from the calendar — not the quote feed's
    market_state (which lags and misreports on half-days/holidays).

    state: open | pre | closed; label is the badge text, detail the tooltip.
    """
    now_et = now_et or datetime.now(ET)
    d = now_et.date()
    half = d.isoformat() in config.HALF_DAYS
    open_dt = now_et.replace(hour=9, minute=30, second=0, microsecond=0)
    if not config.is_trading_day(d):
        nxt = _next_trading_day(d)
        kind = "weekend" if d.weekday() >= 5 else "market holiday"
        return {"state": "closed", "label": "CLOSED",
                "detail": f"{kind} · reopens {nxt:%a %b %d} 09:30 ET"}
    cm = config.session_close_min(d)
    close_dt = now_et.replace(hour=cm // 60, minute=cm % 60,
                              second=0, microsecond=0)
    bell = f"{cm // 60:02d}:{cm % 60:02d}" + (" (half-day)" if half else "")
    if now_et < open_dt:
        return {"state": "pre", "label": "PRE-MARKET",
                "detail": f"opens 09:30 ET · closes {bell}"}
    if now_et < close_dt:
        return {"state": "open", "label": "OPEN",
                "detail": f"closes {bell}"}
    nxt = _next_trading_day(d)
    return {"state": "closed", "label": "CLOSED",
            "detail": f"session complete · next open {nxt:%a %b %d} 09:30 ET"}


def status_line(now_et: datetime, slots: list[dict]) -> str:
    """Plain-language phase of the session — the board must never look
    'broken' pre-market: an empty slot list before the open is correct,
    and the board should say why."""
    if not slots:
        return ""
    open_dt = now_et.replace(hour=config.MARKET_OPEN_MIN // 60,
                             minute=config.MARKET_OPEN_MIN % 60,
                             second=0, microsecond=0)
    close_hm = slots[-1]["end"]
    close_dt = now_et.replace(hour=int(close_hm[:2]), minute=int(close_hm[3:]),
                              second=0, microsecond=0)
    if now_et < open_dt:
        return (f"pre-market · opens {slots[0]['start']} ET · first verdict "
                f"lands at the open, slot by slot")
    if now_et >= close_dt:
        return "session closed · the day's record stands — grading runs on the 30-min pass"
    # live: next scheduled verdict = next :00/:30 tick inside the session
    tick_min = 0 if now_et.minute < 30 else 30
    tick = now_et.replace(minute=tick_min, second=0, microsecond=0)
    if tick <= now_et:
        tick = tick + timedelta(minutes=30)
    if tick >= close_dt:
        # Was f"{h}:{int(m) - 30:02d}", which on a 13:00 half-day printed
        # "last call 13:-30" — arithmetic on a clock face, not a time.
        last_call = close_dt - timedelta(minutes=30)
        nxt_txt = (f"last call {last_call:%H:%M} clamped to the bell")
    else:
        nxt_txt = f"next verdict {tick.strftime('%H:%M')} ET"
    return f"live · {nxt_txt}"


def grade_slot(pred: dict | None, status: str, actual_dir: str | None) -> None:
    """Grade one slot's prediction in place. `hit` stays None until the slot is
    done AND the tape says which way it went.

    Extracted from board() so it can be tested. The test for this used to
    reimplement the grading inline and assert on its own reimplementation,
    which passes no matter what board() does — a green test that cannot fail.
    """
    if not pred or status != "done" or not actual_dir:
        return
    pred["hit"] = (pred["direction"] == actual_dir
                   if pred.get("direction") in ("up", "down") else None)


def board(symbol: str, now_et: datetime | None = None) -> dict:
    """Full session board payload for the UI/API."""
    now_et = now_et or datetime.now(ET)
    d = now_et.date()
    if not config.is_trading_day(d):
        return {"symbol": symbol, "error": "not a trading day"}
    slots = session_slots(now_et)
    if not slots:
        return {"symbol": symbol, "error": "no session"}
    cm = config.session_close_min(d)
    session_minutes = (cm - 9 * 60 - 30)
    annual, sigma_src = annual_sigma_pct(symbol)
    # consistency with the verdict layer: the pipeline trades against the
    # ADAPTIVE-corrected sigma, so the board's corridors must use the same
    # corrected number (otherwise the board and the verdicts disagree)
    try:
        from . import adaptive
        _ad = adaptive.summary(symbol, SLOT_MINUTES)
        _ss = _ad.get("sigma_scale_applied") or 1.0
        if annual is not None and abs(_ss - 1.0) > 1e-6:
            annual = round(annual * _ss, 2)
            sigma_src += f" · ×{_ss} adaptive (n={_ad.get('n_sigma', 0)})"
    except Exception:
        pass
    lv = levels(symbol, today=d)

    close_dt = now_et.replace(hour=cm // 60, minute=cm % 60,
                              second=0, microsecond=0)
    open_dt = now_et.replace(hour=9, minute=30, second=0, microsecond=0)
    # expected move anchored at last price over the REMAINING session time
    # (clamped: pre-market counts the full session, post-close counts zero)
    anchor = lv.get("last") or lv.get("prev_close")
    remaining_min = max((close_dt - max(now_et, open_dt)).total_seconds() / 60.0, 0.0)
    rem_sigma = horizon_sigma_pct(annual, remaining_min)
    to_close = None
    if rem_sigma and anchor and remaining_min > 0:
        pts = anchor * rem_sigma / 100
        to_close = {"lo": round(anchor - pts, 2), "hi": round(anchor + pts, 2),
                    "pts": round(pts, 2), "sigma_pct": rem_sigma,
                    "minutes": round(remaining_min)}

    # slot corridors + status; slot sigma shares the session variance budget
    sess_sigma = horizon_sigma_pct(annual, session_minutes)
    pred_by_slot = _slot_predictions(symbol, slots)
    moves = _slot_moves(symbol, slots, now_et)
    for s in slots:
        if sess_sigma:
            sp = slot_sigma_pts(sess_sigma, s, session_minutes)
            s["sigma_pct"] = round(sp, 3)
            if anchor:
                s["sigma_pts"] = round(anchor * sp / 100, 2)
        pred = pred_by_slot.get(s["start"])
        failed = bool(pred and pred.get("failed"))
        if failed:
            pred = None
        st = moves.get(s["start"]) or {}
        s["status"] = st.get("status", "upcoming")
        if s["status"] == "upcoming" and s["end_et"] <= now_et.isoformat():
            s["status"] = "done"          # no bars, but the slot is over
        frozen = pred and pred.get("spot") and pred.get("sigma_pct")
        if frozen:
            # What was forecast, as it was forecast. Every row used to be
            # rebuilt around the live price, so 09:30's range moved all day.
            pts = pred["spot"] * pred["sigma_pct"] / 100.0
            s["sigma_pct"], s["sigma_pts"] = pred["sigma_pct"], round(pts, 2)
            s["band"] = [round(pred["spot"] - pts, 2), round(pred["spot"] + pts, 2)]
            s["usd_band"] = round(pts * CONTRACT_MULT)
            s["band_source"] = "issued"
        elif s["status"] == "done":
            for k in ("sigma_pct", "sigma_pts"):
                s.pop(k, None)
            s["band"], s["band_source"] = None, "not recorded"
        elif anchor and s.get("sigma_pts"):
            s["band_source"] = "live estimate"
            # concrete 1σ band + gross $/contract (100× pts) — the numbers a
            # small account sizes by, unique per slot via the U-weighted ladder
            s["band"] = [round(anchor - s["sigma_pts"], 2),
                         round(anchor + s["sigma_pts"], 2)]
            s["usd_band"] = round(s["sigma_pts"] * CONTRACT_MULT)
        if s["status"] == "done" and not pred:
            from . import autorefresh
            why = autorefresh.slot_note(
                symbol, datetime.fromisoformat(s["start_et"]).strftime("%Y%m%dT%H%M"))
            s["missed"] = ("the model's answer could not be read" if failed
                           else "the app was not running" if why is None
                           else why or "no forecast was made")
        s["actual_pts"] = st.get("actual_pts")
        s["actual_dir"] = st.get("actual_dir")
        grade_slot(pred, s["status"], s["actual_dir"])
        s["prediction"] = pred

    # session-plan layer: slots that haven't opened get a CONDITIONAL plan row
    # (structural lean + trigger + drift scenario + latest LLM scenario), never
    # a verdict. A verdict needs the fresh information state at decision time;
    # a plan is contingent, labeled, provisional, and ungraded. A live slot
    # whose cron hasn't fired yet also gets a plan — the verdict replaces it
    # within a minute.
    plan_pi = None
    for s in slots:
        if s["status"] != "done" and not s.get("prediction"):
            if plan_pi is None:
                plan_pi = _plan_inputs(symbol)
            s["plan"] = plan_row(s, lv, plan_pi, now_et, annual)

    n_done = sum(1 for s in slots if s["status"] == "done")
    hits = [s for s in slots if (s.get("prediction") or {}).get("hit") is not None]
    return {
        "symbol": symbol.upper(),
        "date": d.isoformat(),
        "half_day": d.isoformat() in config.HALF_DAYS,
        "status": status_line(now_et, slots),
        "market": market_status(now_et),
        "session": {"open": "09:30",
                    "close": f"{cm // 60:02d}:{cm % 60:02d}",
                    "minutes": session_minutes},
        "day_sigma_pct": annual,
        "sigma_source": sigma_src,
        "session_sigma_pct": sess_sigma,
        "expected_move_to_close": to_close,
        "levels": lv,
        "slots": slots,
        "score": {"slots_done": n_done, "of": len(slots),
                  "calls": len(hits),
                  "missed": sum(1 for s in slots if s.get("missed")),
                  "hits": sum(1 for s in hits if s["prediction"]["hit"])},
    }


def board_line(symbol: str) -> str:
    """One-line session scoreboard for the intraday Telegram push:
    'board: ✓2 ✗1 of 3 · slots 2/7 done · 1σ→13:00 [733.1, 742.6]'.
    Empty string on non-trading days or fetch failure — the push never
    dies on the board."""
    try:
        b = board(symbol)
    except Exception:
        return ""
    if b.get("error") or not b.get("slots"):
        return ""
    sc = b.get("score") or {}
    tc = b.get("expected_move_to_close") or {}
    parts = []
    if sc.get("calls"):
        parts.append(f"✓{sc.get('hits', 0)} ✗{sc['calls'] - sc.get('hits', 0)}"
                     f" of {sc['calls']}")
    parts.append(f"slots {sc.get('slots_done', 0)}/{sc.get('of', 0)}")
    if tc:
        close = (b.get("session") or {}).get("close", "close")
        parts.append(f"1σ→{close} [{tc['lo']}, {tc['hi']}]")
    return "board: " + " · ".join(parts) if parts else ""


def _slot_moves(symbol: str, slots: list[dict], now_et: datetime) -> dict:
    """Per-slot realized move + status from 1-min bars. Moves are chained:
    each slot's base is the previous slot's last close (first slot bases on
    the open print), so |move| across slots reconstructs the day's path."""
    out: dict[str, dict] = {}
    try:
        h, _bars_src = quality.effective_bars(symbol)
    except Exception:
        h = None
    if h is None or h.empty:
        return out
    closes = h["Close"]
    try:
        day_open = float(h["Open"].iloc[0])
    except Exception:
        day_open = None
    prev_close = None
    for s in slots:
        sh = int(s["start"][:2]), int(s["start"][3:])
        eh = int(s["end"][:2]), int(s["end"][3:])
        t0 = now_et.replace(hour=sh[0], minute=sh[1], second=0, microsecond=0)
        t1 = now_et.replace(hour=eh[0], minute=eh[1], second=0, microsecond=0)
        in_slot = closes[(h.index >= t0) & (h.index < t1)]
        if in_slot.empty:
            if t0 >= now_et:
                break  # genuinely in the future — nothing after it either
            # A gap, not the future: a feed outage or a half-day can leave one
            # slot empty while later slots have bars. `break` here dropped
            # every slot after the gap, so the board silently stopped grading
            # mid-session. Skip this slot and keep the chain: the next slot
            # bases on the last close we actually have.
            continue
        last = float(in_slot.iloc[-1])
        if prev_close is not None:
            base = prev_close
        elif day_open is not None:
            base = day_open  # first slot: measure from the open print
        else:
            base = float(in_slot.iloc[0])
        move = round(last - base, 2)
        out[s["start"]] = {
            "status": "done" if t1 <= now_et else "live",
            "actual_pts": move,
            "actual_dir": "up" if move > 0 else "down" if move < 0 else "flat",
        }
        prev_close = last
    return out