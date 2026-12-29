"""Options signal layer — CALL / PUT / SKIP verdicts + a paper-trading loop.

Direction (CALL vs PUT) is the easy part of an options decision. Whether the
move covers spread + theta + IV-crush is what decides P&L — and the only way
to know if we have that edge is to measure it. So every non-SKIP verdict
opens a PAPER position priced with Black-Scholes from the system's own sigma,
graded at its target by the 30-min scoring pass, net of a round-trip cost
allowance. Real money only after the paper log shows positive edge.

Verdict rules (all thresholds live in settings.json -> "options"):
  CALL  P(up) >= call_min_prob, expected move >= min_move_pct,
        VIX1D <= max_vix1d, no live news burst, and — when the live chain
        is reachable — the 1σ move must cover the REAL contract's cost
        (chain mid × round-trip allowance at ATM delta; the model premium
        prices a 30-min tenor that no chain sells)
  PUT   P(up) <= put_max_prob, same guards
  SKIP  any gate above fails (coin flip, small move, IV spike, burst,
        event window, real-contract cost) — the message names every failed
        gate and prices the override instead of suggesting a "lean"

The verdict is the GATE of a trade ticket: when it passes, the record also
carries the chain bid/ask at the strike, a limit-order instruction derived
from the real spread, the exit plan in $/contract, and the override cost —
direction → bid → exit, all verifiable from the numbers printed beside them.

Paper grading model (honest about its limits): settle at intrinsic vs the
spot at entry when the target passes, subtract premium x (1 + cost_pct/100)
as the spread+theta+slippage allowance. Before the target, check_exits()
enforces the exit plan: take-profit at the 1-sigma level, stop at ~0.4
sigma adverse (marked to market via BSM, friction split per leg). It
ignores mid-trade IV changes — cost_pct is the tunable honesty knob.
"""
from __future__ import annotations

import json
import math
from datetime import datetime
from zoneinfo import ZoneInfo

from . import atomicio, config

ET = ZoneInfo("America/New_York")
PAPER_FILE = config.DATA_DIR / "paper_positions.json"

_EMPTY_LEDGER = {"positions": []}

# fallback risk-free rate if ^TNX is missing from the vol proxies
RISK_FREE_FALLBACK = 0.043
MINUTES_PER_SESSION = 390
SESSIONS_PER_YEAR = 252

# ATM identity, not a knob: an at-the-money option's value moves ~0.5 per
# 1.0 of spot. Used to price what the 1σ take-profit is worth in DOLLARS on
# the contract you can actually buy (the chain one), since the model premium
# prices a 30-min tenor that no chain sells.
ATM_DELTA = 0.5


# ---------------------------------------------------------------- black-scholes

def _ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bsm(spot: float, strike: float, t_years: float, sigma_annual: float,
        r: float, side: str) -> float:
    """European Black-Scholes price per share. side: 'call' or 'put'."""
    if spot <= 0 or t_years <= 0 or sigma_annual <= 0:
        return 0.0
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma_annual ** 2) * t_years) \
        / (sigma_annual * math.sqrt(t_years))
    d2 = d1 - sigma_annual * math.sqrt(t_years)
    if side == "call":
        return spot * _ncdf(d1) - strike * math.exp(-r * t_years) * _ncdf(d2)
    return strike * math.exp(-r * t_years) * _ncdf(-d2) - spot * _ncdf(-d1)


def est_premium(spot: float, sigma_pct: float, minutes_ahead: float,
                side: str, r: float = RISK_FREE_FALLBACK) -> float:
    """ATM premium estimate per share. sigma_pct is the horizon 1-sigma move
    in percent; annualize via sigma_annual = sigma_period / sqrt(T) so the
    BSM price lands at ~0.4 x S x sigma_period (the ATM identity)."""
    if not spot or not sigma_pct or not minutes_ahead or minutes_ahead <= 0:
        return 0.0
    t_years = minutes_ahead / (MINUTES_PER_SESSION * SESSIONS_PER_YEAR)
    sigma_annual = (sigma_pct / 100.0) / math.sqrt(t_years)
    return round(bsm(spot, round(spot), t_years, sigma_annual, r, side), 2)


def theta_per_hr(spot: float | None, sigma_pct: float | None,
                 minutes_ahead: float | None, side: str,
                 r: float = RISK_FREE_FALLBACK) -> float | None:
    """Dollar theta burn per contract per TRADING hour (negative = decay).

    Finite difference on est_premium's ATM convention with sigma pinned —
    pure time decay, not a vol move. When the horizon is shorter than an hour
    the rate is extrapolated from half-life decay: at 0DTE tenor the burn
    exceeds the premium inside the hour, which is exactly why the time stop
    exists and why a 30-min option needs a different trade than a weekly."""
    if not spot or not sigma_pct or not minutes_ahead or minutes_ahead <= 0:
        return None
    ty = minutes_ahead / (MINUTES_PER_SESSION * SESSIONS_PER_YEAR)
    sa = (sigma_pct / 100.0) / math.sqrt(ty)
    dt = 60.0 / (MINUTES_PER_SESSION * SESSIONS_PER_YEAR)
    now = bsm(spot, round(spot), ty, sa, r, side)
    if now <= 0:
        return None
    if ty <= dt:
        half = bsm(spot, round(spot), ty / 2, sa, r, side)
        return round((half - now) / (ty / 2) * dt * 100.0, 1)
    return round((bsm(spot, round(spot), ty - dt, sa, r, side) - now) * 100.0, 1)


# ---------------------------------------------------------------- in-budget quote

# The trader's stated ceiling (2026-12-24): $1.25 per share = $125 per
# contract. A user constraint, not a model knob — and not a setting: it is a
# fact about the account, and every number it produces is still derived from
# the chain. The ATM contract on the Dec-24 chain ($138-$208/ct) sits ABOVE
# it, so the ticket quotes the best strike that FITS beside the ATM quote —
# with its own cost-gate verdict, because an in-budget contract that fails
# the gate is shown, not recommended.
BUDGET_UNIT_MAX = 1.25


IV_SOLVE_MAX = 5.0  # 500% annualized: beyond this the quote is not a price


def _solve_iv(target: float, spot: float, strike: float, t_years: float,
              r: float, side: str, lo: float = 0.005, hi: float = IV_SOLVE_MAX):
    """Implied vol (decimal) whose BSM price equals target — bisection.
    The contract's OWN mid is the honest vol input: the chain's IV column has
    been observed disagreeing with the quotes (data.py honesty rules), and a
    delta solved from the price you would actually pay cannot contradict it.

    Returns None when the target is unreachable in [lo, hi] — a deep-OTM or
    wide-spread quote the model cannot price. Bisection alone cannot tell
    "no solution" from "solution at the top of the bracket": it walks lo up to
    hi and hands back 5.0, which then reads as a 500%-vol contract with a
    delta solved from it. A price above the bracket is a refusal, not a vol."""
    if target <= 0 or t_years <= 0 or spot <= 0 or strike <= 0:
        return None
    if bsm(spot, strike, t_years, hi, r, side) < target:
        return None   # even 500% vol cannot reach this price
    if bsm(spot, strike, t_years, lo, r, side) > target:
        return None   # below the floor — a negative-probability quote
    for _ in range(60):
        v = (lo + hi) / 2.0
        if bsm(spot, strike, t_years, v, r, side) < target:
            lo = v
        else:
            hi = v
    return (lo + hi) / 2.0


def session_minutes_to_expiry(expiry: str | None, now: datetime | None = None) -> float | None:
    """Trading minutes from now to the expiry day's close."""
    from . import features
    now = now or datetime.now(ET)
    try:
        d = datetime.strptime(str(expiry), "%Y-%m-%d").date()
    except ValueError:
        return None
    end = features._session_bounds(d)[1]
    m = features._trading_minutes_between(now, end)
    return m if m > 0 else None


def market_iv(chain: dict | None, spot: float | None, strike, side: str,
              now: datetime | None = None, minutes: float | None = None,
              r: float = 0.0) -> dict | None:
    """The vol the market is charging, on the same clock as the app's own vol:
    TRADING minutes over 252 x 390. The chain's own IV column is not used; it
    read 3.6% beside a price that works out to 6.6%.

    When the call AND put are quoted at the strike, call - put + strike gives
    the index level the option quotes themselves imply. Using it removes the
    mismatch between a delayed chain and a live index price."""
    if not chain or strike is None:
        return None
    asof = now
    try:
        asof = asof or datetime.fromisoformat(chain["fetched_at"]).astimezone(ET)
    except Exception:
        asof = datetime.now(ET)
    mins = minutes if minutes is not None else session_minutes_to_expiry(
        chain.get("expiry"), asof)
    if not mins:
        return None
    mids = {}
    for q in chain.get("rows") or []:
        if abs(float(q.get("strike") or 0) - float(strike)) < 0.01 \
                and q.get("bid") and q.get("ask"):
            mids[q["side"]] = (float(q["bid"]) + float(q["ask"])) / 2.0
    side = side.lower()
    if side not in mids:
        return None
    level, basis = spot, "index price"
    if "call" in mids and "put" in mids:
        level, basis = mids["call"] - mids["put"] + float(strike), "option quotes"
    if not level:
        return None
    iv = _solve_iv(mids[side], level, float(strike),
                   mins / (MINUTES_PER_SESSION * SESSIONS_PER_YEAR), r, side)
    if iv is None:
        return None
    return {"iv_pct": round(iv * 100, 2), "minutes": round(mins, 1),
            "level": round(level, 2), "basis": basis}


def max_loss_usd(ask, commission_cents: float, contracts: int = 1) -> float | None:
    """The most a long option can lose: the ask, times 100, plus commission."""
    if not ask:
        return None
    return round((float(ask) * 100.0 + float(commission_cents) / 100.0) * contracts, 2)


def _bsm_delta(side: str, spot: float, strike: float, t_years: float,
               sigma_annual: float, r: float) -> float | None:
    """BSM delta (signed: puts negative). None on inputs BSM cannot price."""
    if spot <= 0 or t_years <= 0 or sigma_annual <= 0:
        return None
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma_annual ** 2) * t_years) \
        / (sigma_annual * math.sqrt(t_years))
    return _ncdf(d1) if side == "call" else _ncdf(d1) - 1.0


def budget_quote(chain_slice: dict | None, spot: float | None, side: str,
                 sigma_pct: float | None, r: float = RISK_FREE_FALLBACK,
                 cost_pct: float = 20.0, budget_x100: float | None = None,
                 now: datetime | None = None) -> dict | None:
    """The best contract WITHIN the trader's per-unit budget (BUDGET_UNIT_MAX,
    $1.25/sh = $125/ct), on the verdict's side — the overlay the ticket
    renders beside the ATM quote.

    Selection: highest |delta| among the in-budget rows — the closest-to-ATM
    strike that fits, the strongest expression of a directional view within
    the budget. (The cheapest in-budget strike is the farthest OTM: lowest
    delta, the worst way to express the same view — proximity to spot is the
    tie-break when delta cannot be solved.)

    Delta is solved from each contract's OWN mid (_solve_iv), and the gate is
    the ticket's own: 1σ gain (|delta| × 1σ points) must cover
    mid × (1 + cost_pct/100). Conservative for OTM: gamma ignored, residual
    time value at exit ignored.

    Returns None when there is nothing to say (no chain / no rows on the
    side / expired slice); otherwise {"in_budget": True, ...quote} or
    {"in_budget": False, "cheapest_*": ...} — the renderer decides how to
    print it. The chain is an enhancement, never a dependency."""
    budget_x100 = budget_x100 if budget_x100 else BUDGET_UNIT_MAX * 100.0
    rows = (chain_slice or {}).get("rows") or []
    expiry = (chain_slice or {}).get("expiry")
    if not spot or not sigma_pct or not rows or not expiry:
        return None
    try:
        exp_d = datetime.strptime(expiry, "%Y-%m-%d").replace(tzinfo=ET)
        now = now or datetime.now(ET)
    except Exception:
        return None
    t_years = (exp_d - now).total_seconds() / 86400.0 / 365.0
    if t_years <= 0:
        return None
    sigma_pts = sigma_pct / 100.0 * spot
    side_rows = [q for q in rows if q.get("side") == side
                 and q.get("bid") and q.get("ask")]
    if not side_rows:
        return None
    best, cheapest = None, None
    for q in side_rows:
        b100, a100 = float(q["bid"]) * 100.0, float(q["ask"]) * 100.0
        if a100 <= 0:
            continue
        mid100 = (b100 + a100) / 2.0
        if mid100 <= 0:
            continue
        k = float(q.get("strike") or 0)
        if cheapest is None or mid100 < cheapest[1]:
            cheapest = (k, mid100)
        if mid100 > budget_x100:
            continue
        iv = _solve_iv(mid100 / 100.0, spot, k, t_years, r, side)
        if iv is None and q.get("iv"):
            iv = float(q["iv"]) / 100.0
        delta = _bsm_delta(side, spot, k, t_years, iv, r) if iv else None
        gain = (abs(delta) * sigma_pts * 100.0) if delta else None
        req = mid100 * (1.0 + cost_pct / 100.0)
        # every printed number must reconcile with the ones beside it: the
        # sell floor is INTEGER arithmetic on the rounded mid + rounded gain,
        # never round(mid_raw + gain_raw) — a trader adding the printed
        # numbers must get the printed sum (the $118+$207=$324 field case)
        mid_r = round(mid100)
        gain_r = round(gain) if gain else None
        cand = {"in_budget": True, "side": side.upper(), "strike": k,
                "bid_x100": round(b100), "ask_x100": round(a100),
                "mid_x100": mid_r, "unit": round(mid_r / 100.0, 2),
                "delta": round(abs(delta), 2) if delta else None,
                "iv_pct": round(iv * 100.0, 1) if iv else None,
                "gain_x100": gain_r,
                "required_x100": round(req),
                "passes": bool(gain >= req) if gain else None,
                "sell_x100": mid_r + gain_r if gain_r else None,
                "expiry": expiry, "volume": q.get("volume"),
                "source": (chain_slice or {}).get("source")}
        key = (delta is not None, abs(delta or 0.0), -abs(k - spot))
        if best is None or key > best[0]:
            best = (key, cand)
    if best:
        return best[1]
    return {"in_budget": False, "side": side.upper(),
            "budget_x100": round(budget_x100),
            "cheapest_strike": cheapest[0] if cheapest else None,
            "cheapest_x100": round(cheapest[1]) if cheapest else None}


def strike_delta(chain_slice: dict | None, spot: float | None, side: str,
                 strike: float, r: float = RISK_FREE_FALLBACK,
                 now: datetime | None = None) -> float | None:
    """|delta| for ONE strike — solved from that contract's OWN mid, the same
    honesty path budget_quote uses. None when the chain/row/inputs are
    unusable; callers fall back to ATM_DELTA and label the basis (fills.py —
    an OTM fill must not inherit the ATM 0.5 basis)."""
    if not chain_slice or not spot or not strike:
        return None
    expiry = chain_slice.get("expiry")
    if not expiry:
        return None
    try:
        exp_d = datetime.strptime(expiry, "%Y-%m-%d").replace(tzinfo=ET)
        now = now or datetime.now(ET)
        t_years = (exp_d - now).total_seconds() / 86400.0 / 365.0
    except Exception:
        return None
    if t_years <= 0:
        return None
    row = None
    for q in chain_slice.get("rows") or []:
        if q.get("side") == side and abs(float(q.get("strike") or 0) - strike) < 0.51:
            row = q
            break
    if not row or not row.get("bid") or not row.get("ask"):
        return None
    mid = (float(row["bid"]) + float(row["ask"])) / 2.0
    if mid <= 0:
        return None
    iv = _solve_iv(mid, spot, strike, t_years, r, side)
    if iv is None and row.get("iv"):
        iv = float(row["iv"]) / 100.0
    d = _bsm_delta(side, spot, strike, t_years, iv, r) if iv else None
    return round(abs(d), 4) if d else None


# ---------------------------------------------------------------- verdict

# The fallbacks, named so another module can reason about them. features.py
# derives its minimum tradeable horizon from min_move_pct: a horizon shorter
# than the smallest move worth pricing is not a forecast.
DEFAULT_CONFIG = {
    "enabled": True, "call_min_prob": 0.60, "put_max_prob": 0.40,
    "flip_margin": 0.10,
    "min_move_pct": 0.15, "max_vix1d": 30.0, "cost_pct": 20.0,
}


def _cfg() -> dict:
    from . import settings
    try:
        return settings.load()["options"]
    except Exception:
        return dict(DEFAULT_CONFIG)


def enabled() -> bool:
    return bool(_cfg().get("enabled", True))


def _pos_key(pos: dict) -> tuple:
    """Stable identity of a paper position: one prediction opens at most one.

    Used both for the duplicate check at open and for matching a settlement
    back to the position it was computed from, so it must survive a JSON
    round-trip — object identity does not."""
    return (pos.get("symbol"), pos.get("target_et"), pos.get("created_at"))


def _open_position(symbol: str, now: datetime | None = None) -> dict | None:
    """Most recent OPEN paper position for symbol — the bet already on the
    table. Positions past their target are ignored (settled or settling; a
    late grade must not veto new signals)."""
    try:
        now = now or datetime.now(ET)
        best = None
        for pos in _paper_load().get("positions", []):
            if pos.get("status") != "open" or pos.get("symbol") != symbol:
                continue
            tgt = pos.get("target_et")
            if tgt:
                try:
                    t = datetime.fromisoformat(tgt)
                    if t.tzinfo is None:
                        t = t.replace(tzinfo=ET)
                    if now >= t:
                        continue
                except Exception:
                    pass
            if best is None or (pos.get("created_at") or "") > \
                    (best.get("created_at") or ""):
                best = pos
        return best
    except Exception:
        return None


def open_position(symbol: str, now: datetime | None = None) -> dict | None:
    """Public face of _open_position for callers outside this module.

    The ticket needs it to say "you already hold this", and the flip guard in
    evaluate() needs the same answer to decide whether a reversal is allowed.
    Both must ask the same question and get the same position, so there is one
    rule here and two callers."""
    return _open_position(symbol, now)


def _is_day(rec: dict) -> bool:
    """features.is_day_horizon, imported lazily and never raising: a signal
    must not die because the horizon predicate did."""
    try:
        from . import features as features_mod
        return bool(features_mod.is_day_horizon(rec))
    except Exception:
        return False


def evaluate(rec: dict, open_pos: dict | None = None) -> dict | None:
    """Derive the CALL/PUT/SKIP verdict for one prediction record.
    Returns None when the layer is disabled or the record lacks a verdict
    input (no prob_up).

    open_pos: the symbol's current open paper position, if any. A verdict is
    a trading recommendation, so it must respect what is already on:
      - same direction again  -> "hold" (same bet; no duplicate position)
      - opposite direction    -> FLIP GUARD: P(up) must clear the threshold
        by flip_margin (e.g. CALL->PUT needs <= put_max - margin). Borderline
        reads that wobble with LLM noise must not reverse an open position;
        only decisive ones may."""
    cfg = _cfg()
    if not cfg.get("enabled", True):
        return None
    pred = rec.get("prediction") or {}
    prob = pred.get("prob_up")
    if prob is None:
        return None
    prob = float(prob)
    snap = rec.get("snapshot_at_analysis") or {}
    spot = snap.get("spot")
    sigma_pct = snap.get("sigma_pct")
    hz = rec.get("horizon") or {}
    tmin = hz.get("trading_minutes_ahead") or 0
    vp = (rec.get("features") or {}).get("vol_proxies") or {}
    vix1d = vp.get("^VIX1D")
    burst = bool((rec.get("news_velocity") or {}).get("burst"))
    r = (vp.get("^TNX") or RISK_FREE_FALLBACK * 100) / 100.0

    reasons: list[str] = []
    # Gates that fired and were deliberately released. They never decide the
    # verdict — `reasons` does — but they are shown beside it, because a
    # waiver the trader cannot see is indistinguishable from a gate that
    # never ran.
    waived: list[str] = []
    action = "SKIP"
    side = "call"

    # 1) direction: prob band
    if pred.get("direction_conflict"):
        reasons.append("the probability and the price target point opposite "
                       "ways — no direction")
    if prob >= cfg["call_min_prob"]:
        side = "call"
    elif prob <= cfg["put_max_prob"]:
        side = "put"
    else:
        # coin-flip band: no TRADE, but the lean must still mean something —
        # follow P(up), never the "call" default (a 0.45 shown as "lean CALL"
        # contradicts the message's own "coin flip")
        side = "call" if prob > 0.5 else "put"
        reasons.append(f"coin flip (P(up) {prob:.2f} inside "
                       f"{cfg['put_max_prob']:.2f}–{cfg['call_min_prob']:.2f})")

    # 2) magnitude: does the expected move clear the cost floor?
    if sigma_pct is None:
        reasons.append("sigma unknown — cannot size the edge")
    elif sigma_pct < cfg["min_move_pct"]:
        reasons.append(f"move {sigma_pct:.2f}% < {cfg['min_move_pct']:.2f}% cost floor")

    # 3) IV guards
    if vix1d is not None and vix1d > cfg["max_vix1d"]:
        reasons.append(f"VIX1D {vix1d:.0f} > {cfg['max_vix1d']:.0f} cap — IV spike")
    if burst:
        # A gate that fires on 84% of analyses is not a gate, it is a constant
        # "no": over the 25 stored records 21 tripped it, and it was the
        # second-most-common reason for a SKIP. The count threshold is 6
        # headlines an hour, which for an index derivative inheriting every
        # market headline is ordinary flow.
        #
        # The digest already reads the composition and classifies it, and the
        # old comment here said the gate holds because "an unverified burst is
        # not worth overriding" — but in the case that mattered the burst WAS
        # verified, as low_information, and the gate ignored that. So:
        #
        #   low_information (columns, op-eds, gift guides) -> WAIVED. There is
        #     no event, so there is no IV to crush; the disclosure still goes
        #     out, in `waived`, so the trader can see the detector fired.
        #   informational (earnings, CPI, a real release)   -> BLOCKS. This is
        #     precisely the IV-inflation-then-crush entry the gate exists for.
        #   anything else / unclassified                     -> BLOCKS. Absent
        #     a classification there is nothing to waive on, and a gate that
        #     fails open by default is not a gate.
        nv = rec.get("news_velocity") or {}
        cnt = nv.get("count_window") or 0
        win = nv.get("burst_window_min") or 60
        srcs = nv.get("burst_sources")
        cls_raw = pred.get("news_burst_class")
        cls = {
            "informational": "digest: informational event",
            "low_information": "digest: LOW-information (columns/op-eds)",
        }.get(cls_raw, "composition unverified — columns/op-eds count")
        extra = f" · {srcs} sources" if srcs else ""
        head = f"news burst {cnt}/{win}min{extra} — {cls}"
        if cls_raw == "low_information" and cfg.get("burst_release_low_information", True):
            waived.append(head + " — WAIVED: no event behind it, "
                                "nothing for IV to crush")
        else:
            why = ("release is switched off in settings"
                   if cls_raw == "low_information"
                   else "IV-crush gate holds; verify before overriding")
            reasons.append(f"{head} — {why}")

    # 3b) scheduled macro events (CPI / NFP / FOMC) — known weeks ahead.
    # IV inflates into the release and crushes after it: paying inflated
    # premium before a crush is a negative-EV entry even when the direction
    # is right. Blocks NEW entries and flips inside the window; managing an
    # existing position (same-side hold, exits) continues regardless.
    event_gap = None
    try:
        from . import events as events_mod
        ev = events_mod.blocking_event(rec.get("created_at"), hz.get("target_et"))
        # No event found is NOT the same as no event possible. The calendar is
        # a hand-maintained table; a horizon outside it is simply ungated, and
        # saying nothing about that let a gate that never fired look like a
        # gate that found nothing.
        if not events_mod.is_covered(hz.get("target_et")):
            span = events_mod.coverage()
            event_gap = (f"macro-event calendar covers {span[0]} to {span[1]} "
                         f"only — this horizon is outside it, so the IV-crush "
                         f"gate did not run") if span else \
                        "macro-event calendar is empty — IV-crush gate did not run"
    except Exception:
        ev = None
    if ev:
        same_bet = (bool(open_pos)
                    and (open_pos.get("side") or "").upper() == side.upper())
        if not same_bet:
            reasons.append(f"scheduled {ev['name']} lands in the horizon "
                           f"({ev['window']} ET) — IV inflation into the print")

    # premium + the contract you can ACTUALLY buy. The model premium prices a
    # 30-min tenor — no chain sells one — so the real entry cost is the chain
    # mid at the nearest expiry, and the 1σ move must cover THAT (ATM delta
    # ~0.5, conservative: ignores residual time value at exit). This gate only
    # blocks NEW entries; an open same-side position keeps managing. Without
    # chain data the model gates above stand alone (the pre-chain behavior).
    premium = est_premium(spot, sigma_pct, tmin, side, r) if spot else 0.0
    chain = None
    real_check = None
    strike = round(spot) if spot else None
    try:
        from . import data as data_mod
        row = data_mod.chain_row_for(rec.get("chain_slice"), strike, side) if strike else None
    except Exception:
        row = None
    if row and row.get("bid") and row.get("ask"):
        b100, a100 = float(row["bid"]) * 100.0, float(row["ask"]) * 100.0
        mid100 = (b100 + a100) / 2.0
        chain = {"expiry": (rec.get("chain_slice") or {}).get("expiry"),
                 "strike": row["strike"], "side": side.upper(),
                 "bid_x100": round(b100), "ask_x100": round(a100),
                 "mid_x100": round(mid100),
                 # unrounded, per share — this is the cost BASIS, so it keeps
                 # full precision instead of inheriting the display rounding
                 "mid": round(mid100 / 100.0, 4),
                 "spread_pct": round((a100 - b100) / mid100 * 100.0, 1) if mid100 else None,
                 "iv": row.get("iv"), "volume": row.get("volume"),
                 "source": (rec.get("chain_slice") or {}).get("source")}
        if sigma_pct and spot:
            gain100 = ATM_DELTA * (sigma_pct / 100.0 * spot) * 100.0
            req100 = mid100 * (1.0 + cfg["cost_pct"] / 100.0)
            managing = (bool(open_pos)
                        and (open_pos.get("side") or "").upper() == side.upper())
            real_check = {"gain_x100": round(gain100), "required_x100": round(req100),
                          "passes": bool(gain100 >= req100), "delta": ATM_DELTA,
                          "note": "conservative: ignores residual time value at exit"}
            if not managing and not real_check["passes"]:
                reasons.append(
                    f"real-contract cost: 1σ gain ~${gain100:.0f}/ct (delta {ATM_DELTA}) "
                    f"< chain mid ${mid100:.0f} ×{1.0 + cfg['cost_pct'] / 100.0:.1f} "
                    f"= ${req100:.0f}/ct — model prem ${premium * 100:.0f} is a "
                    f"30-min tenor no chain sells")

    # the in-budget overlay (BUDGET_UNIT_MAX): what the trader's ceiling can
    # actually buy on this side. Chain-gated, None-safe, and NEVER part of
    # the verdict — it renders beside it (verdict_line / dashboard), because
    # the gate answers the SIGNAL; the overlay answers the ACCOUNT.
    budget = None
    try:
        budget = budget_quote(rec.get("chain_slice"), spot, side, sigma_pct,
                              r=r, cost_pct=cfg["cost_pct"])
    except Exception:
        budget = None

    if not reasons:
        action = "CALL" if side == "call" else "PUT"

    # position-aware guards (see docstring): hold duplicates, gate reversals
    hold_since = None
    if action != "SKIP" and open_pos is not None:
        open_side = (open_pos.get("side") or "").upper()
        since = (open_pos.get("created_at") or "?")[11:16]
        if open_side == side.upper():
            hold_since = since
        else:
            margin = float(cfg.get("flip_margin", 0.10))
            if side == "call":
                need = cfg["call_min_prob"] + margin
                ok = prob >= need
            else:
                need = cfg["put_max_prob"] - margin
                ok = prob <= need
            if not ok:
                action = "SKIP"
                reasons.append(
                    f"flip guard: {open_side} open since {since} — reversal "
                    f"needs P(up) {'>=' if side == 'call' else '<='} "
                    f"{need:.2f}, got {prob:.2f}")

    # exit plan (ATM delta ~0.5 math):
    #   take-profit = the 1-sigma expected-move level — the move the signal
    #                 actually claims. (NOT the point prediction: that level
    #                 often sits BELOW premium breakeven and selling there
    #                 locks a loss. The min-move floor keeps 1σ above it.)
    #   stop        = 0.4 sigma adverse ~= -50% of premium (0.5*S*move = P/2)
    #   time stop   = target time — the theta cliff
    sig_pts = (sigma_pct or 0) / 100.0 * spot if spot else 0.0
    adverse = 0.4 * sig_pts
    exit_target = None
    exit_stop = None
    if spot and sig_pts:
        exit_target = round(spot + sig_pts, 2) if side == "call" else round(spot - sig_pts, 2)
        exit_stop = round(spot - adverse, 2) if side == "call" else round(spot + adverse, 2)
    # what overriding the verdict costs: the per-contract outlay if the lean
    # is taken anyway — model-premium basis, the SAME basis the scored
    # counterfactual in scoring.py uses, so the number quoted before entry
    # and the number graded after are one number.
    override_cost_x100 = (round(premium * 100.0 * (1.0 + cfg["cost_pct"] / 100.0))
                          if premium else None)
    bid_line = None
    if chain:
        walk = round((chain["ask_x100"] - chain["bid_x100"]) / 2.0)
        bid_line = (f"limit ≤ ${chain['mid_x100']}/ct (mid) · never above "
                    f"${chain['ask_x100']} · walk up ≤ ${walk} total, then pass")
    return {
        "action": action,
        "side": side.upper(),
        "prob_up": round(prob, 3),
        "spot": spot,
        "est_move_pct": sigma_pct,
        "minutes_ahead": tmin,
        "vix1d": vix1d,
        "strike": strike,
        "premium": premium,                 # per share
        "premium_x100": round(premium * 100, 0) if premium else None,
        "cost_pct": cfg["cost_pct"],
        "target_et": hz.get("target_et"),
        "created_at": rec.get("created_at"),
        # Is this the DAILY call — the only kind maybe_open will trade? Stamped
        # on the signal so the UI and Telegram can label a verdict instead of
        # leaving the trader to infer that a CALL on a 30-minute record was
        # never a trade. Same test the trading gate uses, so the label cannot
        # disagree with what happened.
        "is_day": _is_day(rec),
        "exit_target": exit_target,         # take-profit level (1-sigma move)
        "exit_stop": exit_stop,             # thesis-invalidated level (~-50% prem)
        "time_stop_et": hz.get("target_et"),
        "hold_since": hold_since,           # set when same bet already open
        "event": ev,                        # scheduled event in the horizon, if any
        "event_gap": event_gap,             # horizon outside the calendar's span
        "reasons": reasons,
        "waived": waived,                   # gates that fired and were released
        # --- trade-ticket layer (chain-aware; all None-safe without chain) ---
        "chain": chain,                     # real bid/ask at the chosen strike
        "bid_line": bid_line,                # renderer-ready limit instruction
        "real_check": real_check,            # 1σ gain vs real-contract cost
        # a MODEL value, for grading only. The money at risk is max_loss_usd,
        # which exists only when there is a live ask.
        "override_cost_x100": override_cost_x100,
        "max_loss_usd": (max_loss_usd(chain["ask_x100"] / 100.0,
                                      cfg.get("commission_rt_x100") or 0)
                         if chain else None),
        "budget": budget,                    # in-budget overlay (chain-gated)
    }


def _h(s) -> str:
    """Escape a value on its way into an HTML message.

    verdict_line() emits HTML — it wraps its own labels in <b> — but most of
    what it interpolates is data: gate reasons, waiver notes, the event gap.
    A reason carrying a literal "<" makes Telegram reject the WHOLE message,
    and _post() swallows the 400, so the prediction is stored, the verdict is
    computed, and the group simply never hears about it. Escaping happens here
    rather than at the call site because these strings are also stored raw in
    the record and read back as plain text by the dashboard.

    Duplicated from telegram._esc rather than imported: telegram imports
    options, so importing it back here would close the cycle.
    """
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def verdict_line(rec: dict, with_header: bool = True) -> str:
    """One-line plain-text verdict for the 🎯 Telegram message.

    Small-account friendly: premium and exit-plan P&L are printed in
    DOLLARS PER CONTRACT (index points x100), so a <10-contract trader
    reads the trade in their account's currency, not in index points.

    `with_header=False` drops the "NO TRADE · SKIP" headline and keeps the gates
    under it. The caller in telegram.py prints its own action line first
    ("⏸ DO NOTHING — no trade on this read"), so the ticket's headline would be
    the second time the same words appear in four lines."""
    sig = rec.get("options_signal") or evaluate(
        rec, open_pos=_open_position(rec.get("symbol")))
    if not sig:
        return ""
    if sig["action"] == "SKIP":
        # Refinement 1 (the −$60 field case): a SKIP must NOT print
        # "lean CALL/PUT" — a side that flipped within minutes is noise, and
        # printing it beside "coin flip" invites overriding the verdict.
        # One failed gate per line (the trader's own rule), then the PRICE
        # OF OVERRIDING: the per-ct outlay if the lean is taken anyway
        # (model-premium basis — the same basis the scored counterfactual in
        # scoring.py uses, so the number quoted before entry and the number
        # graded after are one number).
        out = [] if not with_header else ["⏸ <b>NO TRADE · SKIP</b>"]
        for r in (sig["reasons"] or [])[:3]:
            out.append(f"gate ✗ {_h(r)}")
        # ...and the gates that fired and were let go. Without these the SKIP
        # reads as though the news detector never ran, when in fact it fired
        # and the digest's composition read decided not to hold.
        for w in (sig.get("waived") or [])[:2]:
            out.append(f"gate ~ {_h(w)}")
        oc = sig.get("override_cost_x100")
        if oc:
            ml = sig.get("max_loss_usd")
            out.append(f"overriding the SKIP: max loss ${ml:.0f}/ct (live ask + commission)"
                       if ml else
                       f"overriding the SKIP: no live ask, so the cost is unknown "
                       f"(model value ${oc}/ct)")
        return "\n".join(out)
    emoji = "📈" if sig["action"] == "CALL" else "📉"
    # premium: REAL bid/ask from the chain slice when it reached the record
    # (labelled verify-with-broker — holiday-stale prints exist), else the
    # model premium, which prices a 30-min tenor no chain sells
    ch = sig.get("chain")
    if ch:
        prem = (f"bid ${ch['bid_x100']}/ask ${ch['ask_x100']}/ct "
                f"@{ch.get('expiry')} exp (chain — verify w/ broker)")
    elif sig.get("premium"):
        prem = f"~${sig['premium_x100']:.0f}/ct (model — verify bid/ask)"
    else:
        prem = "prem n/a"
    move = f" · move {sig['est_move_pct']:.2f}%" if sig.get("est_move_pct") else ""
    line = f"{emoji} <b>{sig['action']}</b> @{sig.get('strike')} · {prem}{move}"
    # cost in dollars, not an abstract percent: the round-trip allowance per
    # contract in spread+slippage a small account actually pays. With the
    # chain present the honest cost display is the REAL spread.
    if ch and ch.get("spread_pct") is not None:
        line += (f" · spread ${ch['ask_x100'] - ch['bid_x100']}/ct"
                 f" ({ch['spread_pct']}%)")
    elif sig.get("premium_x100"):
        line += f" · cost ~${sig['premium_x100'] * sig['cost_pct'] / 100:.0f}/ct"
    # theta burn per contract per trading hour: at 30-min tenor the burn
    # exceeds the premium inside the hour — the number that makes the SKIP
    # legible instead of mysterious
    th = theta_per_hr(sig.get("spot"), sig.get("est_move_pct"),
                      sig.get("minutes_ahead"), str(sig.get("side", "call")).lower())
    if th is not None:
        # the burn rate is the MODEL's 30-min tenor — say so beside a chain
        # contract, which runs to its expiry and decays slower
        line += f" · θ {th:+.0f}$/ct/hr" + (" (30-min model basis)" if ch else "")
    if sig.get("hold_since"):
        line += f" · ✋ hold — same bet open since {sig['hold_since']}"
    # The BID before the EXIT: the trader asks "what number do I bid" before
    # "when do I sell", and the ticket used to answer them in that reverse order
    # — exit on the line under the contract, the bid two lines further down. The
    # two are independent (the exit levels are index points, the bid is a
    # contract price), so nothing here depends on the order they are printed in.
    #
    # the bid instruction — derived from the real spread, no invented knobs:
    # limit at mid, never through the ask, walk up at most half the spread
    if sig.get("bid_line"):
        line += f"\nbid: {_h(sig['bid_line'])}"
    # the "when to sell" answer: take-profit at the 1-sigma level, cut at
    # ~0.4 sigma adverse, out at the target time either way — with the
    # per-contract dollar P&L from spot to each level
    tp, sl = sig.get("exit_target"), sig.get("exit_stop")
    if tp and sl:
        dollars = ""
        spot = sig.get("spot")
        if spot:
            put = sig.get("side") == "PUT"
            tp_d = (spot - tp) if put else (tp - spot)
            sl_d = (spot - sl) if put else (sl - spot)
            dollars = (f" (+${tp_d * 100:.0f}/ct · "
                       f"−${abs(sl_d) * 100:.0f}/ct intrinsic — model)")
        line += (f"\nexit: 🎯 take-profit {tp} · 🛑 cut {sl}"
                 f"{dollars} · ⏱ out at target")
    # the gate's proof line when it PASSED on a real contract: the 1σ gain
    # (ATM delta) that has to cover the chain cost — the same math that
    # SKIPs when it fails, shown so the trader can audit the verdict
    rc = sig.get("real_check")
    if rc and rc.get("passes"):
        line += (f"\ncost ✓: 1σ gain ~${rc['gain_x100']}/ct (delta {rc['delta']})"
                 f" covers ${rc['required_x100']}/ct — {_h(rc['note'])}")
    # THE TWO NUMBERS — the buy ceiling and the sell floor, in $/contract,
    # both derived (no knobs): buy = the chain mid (what the REAL contract
    # costs; the model premium when no chain reached the record); sell = buy
    # + ATM_DELTA × 1σ move — the price at which the move the signal CLAIMS
    # is fully paid. "Best possible" exit is unknowable in advance: anything
    # past this line is extension, and the time stop is what keeps an
    # extension from becoming a round trip.
    buy100 = ch["mid_x100"] if ch else (
        round(sig["premium_x100"]) if sig.get("premium_x100") else None)
    if buy100:
        gain100 = (rc or {}).get("gain_x100")
        if gain100 is None and sig.get("est_move_pct") and sig.get("spot"):
            gain100 = ATM_DELTA * sig["est_move_pct"] / 100.0 * sig["spot"] * 100
        if gain100:
            line += (f"\n🎫 2 numbers: buy ≤ ${buy100}/ct · sell ≥ "
                     f"${round(buy100 + gain100)}/ct — gain = {ATM_DELTA} × 1σ move;"
                     f" plan, not a ceiling")
    # THE IN-BUDGET OVERLAY (user ceiling $1.25/sh = $125/ct): the ATM quote
    # can sit above what a small account budgets per contract, so the ticket
    # names the best strike that FITS — with its OWN gate verdict. An in-
    # budget contract that fails the cost gate is shown, not recommended;
    # the trade ticket remains the ATM one that passed. Trade branch only:
    # a SKIP carries no numbers of any kind.
    bg = sig.get("budget")
    if bg:
        bud = f"≤${BUDGET_UNIT_MAX:.2f}/sh (${BUDGET_UNIT_MAX * 100:.0f}/ct)"
        if bg.get("in_budget"):
            head = (f"\n💵 in-budget {bud}: {bg['side']} {bg['strike']:.0f} · "
                    f"${bg['unit']:.2f}/sh (mid ${bg['mid_x100']}/ct)")
            if bg.get("delta") is not None and bg.get("gain_x100") is not None:
                verdict = (f" ≥ ${bg['required_x100']} ✓ · buy ≤ ${bg['mid_x100']}"
                           f" · sell ≥ ${bg['sell_x100']}" if bg.get("passes")
                           else f" &lt; ${bg['required_x100']} ✗ cost gate —"
                                f" shown, not recommended")
                line += f"{head} · Δ{bg['delta']} · 1σ gain ${bg['gain_x100']}" + verdict
            else:
                line += f"{head} · delta n/a — verify w/ broker"
            if not bg.get("volume"):
                line += " · ⚠ no volume"
        else:
            cheap = (f" (cheapest ${bg['cheapest_x100']}/ct"
                     f" @ {bg['cheapest_strike']:.0f})"
                     if bg.get("cheapest_x100") else "")
            line += (f"\n💵 in-budget {bud}: none on {bg.get('side', '?')} side"
                     f" in slice{cheap} — ATM quote above is the entry")
    # a gate that did not run is not a gate that passed. The macro-event
    # calendar is a hand-maintained table with an end date; a horizon past it
    # is ungated, and the verdict has to say so rather than look clear.
    if sig.get("event_gap"):
        line += f"\nℹ️ {_h(sig['event_gap'])}"
    # A gate that fired and was released is a risk the verdict is carrying, so
    # the trade branch says so too. A waiver the trader cannot see is
    # indistinguishable from a gate that never ran — and on a 30-minute
    # headline-driven index that is the difference between an informed entry
    # and an unknown one.
    for w in (sig.get("waived") or [])[:2]:
        line += f"\nℹ️ gate ~ {_h(w)}"
    # tenor honesty: the model premium prices 30 minutes; the chain contract
    # runs to its expiry. When the two disagree materially, say so BEFORE
    # entry instead of letting the trader discover it in the fill.
    if ch and sig.get("premium_x100"):
        try:
            ratio = ch["mid_x100"] / float(sig["premium_x100"])
        except (TypeError, ValueError, ZeroDivisionError):
            ratio = None
        if ratio and (ratio > 1.5 or ratio < 0.67):
            line += (f"\n⚠️ chain mid ${ch['mid_x100']}/ct = {ratio:.1f}× the model's "
                     f"${sig['premium_x100']:.0f} — model = 30-min tenor; the "
                     f"{ch.get('expiry')} contract runs longer — verify before entry")
    return line


# ---------------------------------------------------------------- paper loop

def _paper_load() -> dict:
    """Read the ledger. A torn or malformed file is QUARANTINED, never
    silently replaced: the old loader returned {"positions": []} on any parse
    error and the next save then wrote that empty ledger over the whole
    history. The paper log is the evidence base that gates real money, so a
    read failure has to be loud and recoverable, not invisible."""
    p = atomicio.read_json_or_default(PAPER_FILE, _EMPTY_LEDGER)
    if not isinstance(p, dict) or not isinstance(p.get("positions"), list):
        atomicio.quarantine(PAPER_FILE, "expected {'positions': [...]}")
        return {"positions": []}
    return p


def _paper_save(state: dict) -> None:
    atomicio.write_json(PAPER_FILE, state)


def _entry_basis(sig: dict) -> tuple[float, str, dict | None]:
    """The per-share cost of the contract you would ACTUALLY buy, and where
    that number came from.

    The model premium prices a 30-minute tenor; no chain sells one. Settling a
    position on the model premium graded a real $207/ct contract against a
    $29 notional and reported a return that had nothing to do with the money
    at risk — the metric the README says gates real money was measuring the
    wrong thing. When the chain is present it is the basis; the model number
    is kept alongside as `model_premium` for the tenor comparison.
    """
    ch = sig.get("chain")
    if ch and ch.get("ask_x100"):
        # You buy at the ask. Booking the mid gave every paper trade half the
        # spread for free.
        return (round(ch["ask_x100"] / 100.0, 4), "chain", ch)
    prem = sig.get("premium") or 0.0
    return (prem, "model", None)


def maybe_open(rec: dict, file_path=None) -> dict | None:
    """Open a paper position for a non-SKIP verdict. Always re-evaluates with
    the symbol's current open position so the hold/flip guards apply at the
    moment of trading (not just at signal time). Idempotent per
    (symbol, target, created_at). Never raises.

    ONLY THE DAILY CALL TRADES. A 30-minute record still gets a verdict — it is
    real information and the session board shows it — but it never opens a
    position. This gate did not exist, so `evaluate` ran on whatever horizon had
    just been analysed, and that was the 30-minute one (the watchlist is set to
    "30m" and auto-refresh fires every slot). Over the 12 verdicts stored, 11
    were coin flips and the ledger sat at 0 open / 4 closed: the thing that was
    trading was the near-unanswerable question, and the daily call the trader
    actually asked for never reached the book at all.

    The duplicate check and the append happen inside ONE locked
    read-modify-write: the app thread and the score_pass subprocess both open
    positions, and checking outside the lock let them both pass the check and
    append the same prediction twice — doubling every downstream P&L.
    """
    try:
        if not _is_day(rec):
            return None
        sig = evaluate(rec, open_pos=_open_position(rec.get("symbol")))
        if (not sig or sig["action"] == "SKIP" or sig.get("hold_since")
                or not (sig.get("chain") or {}).get("ask_x100")):
            return None      # no live ask, no trade — not even on paper
        # Nor on a quote nobody could fill: the market has to be open, and the
        # contract still alive at the target. A forecast run at 16:07 had
        # "bought" an option that expired at 16:00.
        made_at = datetime.fromisoformat(rec["created_at"])
        mins = made_at.hour * 60 + made_at.minute
        if (not config.is_trading_day(made_at.date())
                or not config.MARKET_OPEN_MIN <= mins < config.session_close_min(made_at.date())
                or str(sig["chain"].get("expiry") or "") < str(sig.get("target_et"))[:10]):
            return None
        key = (rec.get("symbol"), sig.get("target_et"), rec.get("created_at"))
        basis, basis_src, ch = _entry_basis(sig)
        # The spread is already paid by buying at the ask, so the only other
        # cost is commission, as a percent of premium. The flat 20% allowance
        # on top would charge the spread twice.
        comm = float(_cfg().get("commission_rt_x100") or 0) / 10000.0
        cost_pct = round(comm / basis * 100.0, 3) if basis else 0.0
        made: list[dict] = []

        def _append(state: dict) -> dict:
            positions = state.setdefault("positions", [])
            for pos in positions:
                if _pos_key(pos) == key:
                    return state          # already open/closed for this prediction
            pos = {
                "symbol": rec.get("symbol"),
                "side": sig["side"],
                "action": sig["action"],
                "strike": sig.get("strike"),
                "spot": sig.get("spot"),
                # premium = the money actually at risk per share (chain when
                # the chain was reachable, else the model tenor estimate)
                "premium": basis,
                "premium_source": basis_src,
                "model_premium": sig.get("premium"),
                "cost_pct": cost_pct,
                "target_et": sig.get("target_et"),
                "created_at": rec.get("created_at"),
                "record": str(file_path) if file_path else None,
                "opened_at": datetime.now(ET).isoformat(timespec="seconds"),
                # exit plan (checked every 30-min pass before the target time):
                "exit_target": sig.get("exit_target"),   # take-profit: 1-sigma level
                "exit_stop": sig.get("exit_stop"),       # cut: ~0.4 sigma adverse
                "sigma_pct": sig.get("est_move_pct"),    # for mark-to-market reprice
                "minutes_ahead": sig.get("minutes_ahead"),
                "status": "open",
            }
            if ch:
                pos["chain"] = {"expiry": ch.get("expiry"),
                                "bid_x100": ch.get("bid_x100"),
                                "ask_x100": ch.get("ask_x100"),
                                "mid_x100": ch.get("mid_x100"),
                                "spread_pct": ch.get("spread_pct")}
            positions.append(pos)
            made.append(pos)
            return state

        atomicio.update_json(PAPER_FILE, _append, _EMPTY_LEDGER)
        return made[0] if made else None
    except Exception:
        return None


def grade_open(now: datetime | None = None) -> list[dict]:
    """Settle every open position whose target has passed. Returns the
    closed positions (empty list when nothing matured). Never raises.

    Two phases, because settling needs a network price per position: phase one
    decides what matured and fetches the actuals with NO lock held (holding
    the ledger lock across Yahoo round-trips would stall maybe_open in the app
    thread for seconds); phase two applies the settlements inside one short
    locked update, re-checking each status so a position the score_pass
    subprocess closed in the meantime is not settled twice.
    """
    now = now or datetime.now(ET)
    from . import scoring

    # phase 1 — decide + fetch, lock-free
    due: list[tuple[dict, float, str | None]] = []
    try:
        for pos in _paper_load().get("positions", []):
            if pos.get("status") != "open" or not pos.get("target_et"):
                continue
            try:
                target = datetime.fromisoformat(pos["target_et"])
            except Exception:
                continue
            if target.tzinfo is None:
                target = target.replace(tzinfo=ET)
            if now < target:
                continue
            actual, method = scoring.actual_price_at(pos["symbol"], target)
            if actual is None:
                continue  # actual not available yet — try next pass
            due.append((pos, actual, method))
    except Exception:
        return []
    if not due:
        return []

    # phase 2 — apply under the lock, re-verifying status. Keyed on the
    # position's identity tuple, not on object identity: the two phases parse
    # the ledger separately, so no object survives from one phase to the next.
    closed: list[dict] = []
    stamp = {_pos_key(p): (a, m) for p, a, m in due}

    def _apply(state: dict) -> dict:
        closed.clear()
        for pos in state.get("positions", []):
            k = _pos_key(pos)
            if k not in stamp or pos.get("status") != "open":
                continue          # already settled by the other process
            actual, method = stamp[k]
            spot, prem = pos.get("spot"), pos.get("premium") or 0.0
            if not spot or not prem:
                # No entry price means there is nothing to grade against. The
                # old code defaulted the move to 0.0 and booked a clean -100%,
                # inventing a loss out of a missing field.
                continue
            move = actual - spot
            hit = (move > 0) if pos["side"] == "CALL" else (move < 0)
            # Held to the target, the contract is worth its intrinsic value:
            # the move on the side we bet, or nothing. abs(move) is only the
            # payoff because `hit` has already discarded the wrong side.
            settle = abs(move) if hit else 0.0
            if pos.get("premium_source") == "chain" and pos.get("strike"):
                # A real contract settles against its STRIKE, not against the
                # index level at entry.
                k_ = float(pos["strike"])
                settle = max(actual - k_ if pos["side"] == "CALL" else k_ - actual, 0.0)
            outlay = prem * (1 + (pos.get("cost_pct") or 0) / 100.0)
            pnl = settle - outlay
            pos.update({
                "status": "closed",
                "actual": actual,
                # an approximate print must never read as a clean settled win
                "actual_method": method,
                "settle": round(settle, 2),
                "pnl": round(pnl, 2),
                # return on capital deployed (premium + friction): a total
                # loss is exactly -100%, a settle that only covers premium
                # is slightly negative (the friction share)
                "ret_pct": round((pnl / outlay) * 100, 1) if outlay else None,
                "closed_at": now.isoformat(timespec="seconds"),
            })
            closed.append(pos)
        return state

    try:
        atomicio.update_json(PAPER_FILE, _apply, _EMPTY_LEDGER)
    except Exception:
        return []
    return closed


def check_exits(now: datetime | None = None) -> list[dict]:
    """Exit management before the target time: take-profit at the 1-sigma
    level, stop at ~0.4 sigma adverse. "Sell or wait?" answered by levels,
    not vibes — TP is the move the signal actually claims, the stop is where
    the thesis (and ~half the premium) is gone.

    Early-exit P&L: mark-to-market via BSM at the current price with the
    entry's annualized sigma and the REMAINING time; friction split c/2 per
    leg (entry spread + exit spread) instead of the hold-to-expiry c-once.
    Refuses stale prints (last-resort approximate prices are never traded).
    Only acts during regular hours. Never raises.

    Two phases for the same reason as grade_open: the price fetch happens
    lock-free, and only the settlement is applied under the lock."""
    now = now or datetime.now(ET)
    try:
        if not config.is_trading_day(now.date()):
            return []
        cm = config.session_close_min(now.date())
        open_t = now.replace(hour=9, minute=30, second=0, microsecond=0)
        close_t = now.replace(hour=cm // 60, minute=cm % 60,
                              second=0, microsecond=0)
        if not (open_t <= now <= close_t):
            return []
    except Exception:
        return []

    from . import scoring

    # phase 1 — evaluate the exit plan and mark to market, lock-free
    hits: list[tuple[dict, str, float, float]] = []   # (pos, reason, price, mark)
    try:
        for pos in _paper_load().get("positions", []):
            if pos.get("status") != "open" or not pos.get("target_et"):
                continue
            try:
                target = datetime.fromisoformat(pos["target_et"])
            except Exception:
                continue
            if target.tzinfo is None:
                target = target.replace(tzinfo=ET)
            if now >= target:
                continue  # matured — grade_open settles it at intrinsic
            tp, sl = pos.get("exit_target"), pos.get("exit_stop")
            if tp is None or sl is None:
                continue  # position opened before the exit layer existed
            price, method = scoring.actual_price_at(pos["symbol"], now)
            if price is None or "approximate" in (method or ""):
                continue  # stale feed — never act on an old print
            call = pos["side"] == "CALL"
            reason = None
            if (price >= tp) if call else (price <= tp):
                reason = "TAKE_PROFIT"
            elif (price <= sl) if call else (price >= sl):
                reason = "STOPPED"
            if not reason:
                continue
            # mark-to-market: same annualized vol as entry, remaining time
            spot0 = pos.get("spot") or price
            sig_pct = pos.get("sigma_pct")
            t0_min = pos.get("minutes_ahead") or 30
            t1_min = max((target - now).total_seconds() / 60.0, 1.0)
            if not (sig_pct and spot0 > 0):
                # Without the entry's sigma there is no defensible mark. The
                # old code left mark at 0.0 and booked a total loss on every
                # position opened before that field existed — a fabricated
                # -100% that dragged avg_ret_pct down with data it did not
                # have. Leave it open; grade_open settles it at the target.
                continue
            mark = 0.0
            try:
                t0 = t0_min / (MINUTES_PER_SESSION * SESSIONS_PER_YEAR)
                t1 = t1_min / (MINUTES_PER_SESSION * SESSIONS_PER_YEAR)
                sigma_annual = (sig_pct / 100.0) / math.sqrt(t0)
                mark = bsm(price, pos.get("strike") or round(spot0), t1,
                           sigma_annual, RISK_FREE_FALLBACK,
                           "call" if call else "put")
            except Exception:
                continue
            hits.append((pos, reason, price, mark))
    except Exception:
        return []
    if not hits:
        return []

    # phase 2 — apply under the lock, re-verifying status
    closed: list[dict] = []
    marks = {_pos_key(p): (r, px, mk) for p, r, px, mk in hits}

    def _apply(state: dict) -> dict:
        closed.clear()
        for pos in state.get("positions", []):
            k = _pos_key(pos)
            if k not in marks or pos.get("status") != "open":
                continue          # already closed by the other process
            reason, price, mark = marks[k]
            prem = pos.get("premium") or 0.0
            if not prem:
                continue
            # c/2 per leg: entry spread + exit spread sum to the same total
            # allowance grade_open charges once at hold-to-expiry.
            c = (pos.get("cost_pct") or 0) / 200.0
            outlay = prem * (1 + c)
            ch_ = pos.get("chain") or {}
            half = ((ch_.get("ask_x100") or 0) - (ch_.get("bid_x100") or 0)) / 200.0
            proceeds = max(mark - half, 0.0) * (1 - c)   # sell at the bid
            pnl = proceeds - outlay
            pos.update({
                "status": "closed",
                "exit_reason": reason,
                "actual": round(price, 2),
                "mark": round(mark, 2),
                "settle": round(proceeds, 2),
                "pnl": round(pnl, 2),
                "ret_pct": round((pnl / outlay) * 100, 1) if outlay else None,
                "closed_at": now.isoformat(timespec="seconds"),
            })
            closed.append(pos)
        return state

    try:
        atomicio.update_json(PAPER_FILE, _apply, _EMPTY_LEDGER)
    except Exception:
        return []
    return closed


def stats() -> dict:
    """Paper-loop scoreboard: the only numbers that matter before real money."""
    try:
        state = _paper_load()
        pos = state.get("positions", [])
        # .get, not [ ]: a position written before the pnl key existed, or by
        # the backfill script, has ret_pct and no pnl. Indexing raised KeyError,
        # the except below turned that into "paper state unreadable", and a
        # perfectly good scoreboard reported itself broken.
        closed = [p for p in pos if p.get("status") == "closed"
                  and p.get("ret_pct") is not None
                  and p.get("pnl") is not None]
        wins = [p for p in closed if p["pnl"] > 0]
        return {
            "open": sum(1 for p in pos if p.get("status") == "open"),
            "closed": len(closed),
            "wins": len(wins),
            "win_rate": round(len(wins) / len(closed), 3) if closed else None,
            "avg_ret_pct": round(sum(p["ret_pct"] for p in closed) / len(closed), 1)
                           if closed else None,
            "total_pnl": round(sum(p["pnl"] for p in closed), 2) if closed else None,
            # dollars for one contract each, after spread and commission
            "total_pnl_usd": round(sum(p["pnl"] for p in closed) * 100, 2) if closed else None,
            "days": len({str(p.get("target_et"))[:10] for p in closed}),
            "min_sample": 30,
            "note": "edge net of costs — real money only after n>=30 with "
                    "avg_ret_pct > 0",
        }
    except Exception:
        return {"open": 0, "closed": 0, "wins": 0, "win_rate": None,
                "avg_ret_pct": None, "total_pnl": None, "min_sample": 30,
                "note": "paper state unreadable"}


def reset_paper() -> None:
    """Wipe the paper log (thresholds changed / starting fresh)."""
    try:
        _paper_save({"positions": []})
    except Exception:
        pass


def latest_signals() -> dict:
    """Latest verdict per symbol from the stored prediction records."""
    out: dict = {}
    try:
        from . import scoring
        latest: dict = {}
        for f in sorted(config.DATA_DIR.glob("*.json")):
            if scoring.is_state_file(f.name):
                continue
            try:
                rec = json.loads(f.read_text())
            except Exception:
                continue
            sym = rec.get("symbol")
            if not sym:
                continue
            if sym not in latest or (rec.get("created_at") or "") > \
                    (latest[sym].get("created_at") or ""):
                latest[sym] = rec
        for sym, rec in latest.items():
            sig = rec.get("options_signal") or evaluate(
                rec, open_pos=_open_position(sym))
            if sig:
                out[sym] = sig
    except Exception:
        pass
    return out


def broker_sync(qty: int = 1) -> dict:
    """Mirror the simulated paper ledger onto the Alpaca PAPER account.

    The simulation stays the source of truth; the broker is the control. Every
    open position that has no broker order yet gets one worked at the entry
    price the simulation used, and every closed position whose order is still
    open gets flattened. Running it twice is a no-op — the stamp on the
    position is what makes it idempotent, and that matters because this is
    driven by a button and a scheduler, not by a single caller.

    Why a mirror and not a driver: the graded record — the calibration stats,
    the win rate that gates real money — is computed from this ledger. If the
    broker decided the entries, the thing being measured would change every
    time a fill was rejected, and "is my signal any good" would become
    "what did the broker's order router do today". Mirroring keeps the
    simulation honest and puts the broker's answer beside it.

    Refuses to run unless broker.place_orders is on. Never raises.
    """
    from . import broker as broker_mod
    out = {"ran": False, "opened": [], "closed": [], "errors": [],
           "reason": None}
    if not broker_mod.place_orders_allowed():
        out["reason"] = ("Alpaca paper order placement is off — set the "
                         "broker switches in .env and on the Settings page")
        return out
    try:
        state = _paper_load()
        positions = state.get("positions", [])
    except Exception as e:
        out["reason"] = f"paper ledger unreadable: {e}"
        return out

    opened: list[tuple] = []      # (key, order payload result)
    closed: list[tuple] = []
    for pos in positions:
        sym = broker_mod.underlying_of(pos.get("symbol") or "")
        side = pos.get("side") or ""
        strike = pos.get("strike")
        expiry = ((pos.get("chain") or {}).get("expiry")
                  or (pos.get("target_et") or "")[:10])
        key = _pos_key(pos)
        if pos.get("status") == "open" and not pos.get("broker_order"):
            if not (sym and side and strike and expiry):
                out["errors"].append(f"{sym} {side} {strike}: no strike or "
                                     f"expiry to resolve a contract from")
                continue
            contract, err = broker_mod.find_contract(sym, side, strike, expiry)
            if err:
                out["errors"].append(f"{sym} {side} {strike} {expiry}: {err}")
                continue
            px = pos.get("premium") or 0.0
            if px <= 0:
                out["errors"].append(f"{sym} {side} {strike}: no entry price")
                continue
            body, err = broker_mod.submit_limit(
                side, sym, strike, expiry, qty, px)
            if err:
                out["errors"].append(f"{sym} {side} {strike} @{px}: {err}")
                continue
            opened.append((key, {
                "id": body.get("id"), "symbol": contract.get("symbol"),
                "side": side, "qty": qty, "limit_price": round(px, 2),
                "status": body.get("status"),
                "submitted_at": datetime.now(ET).isoformat(timespec="seconds"),
            }))
        elif pos.get("status") == "closed" and pos.get("broker_order") \
                and not pos.get("broker_closed"):
            osym = (pos.get("broker_order") or {}).get("symbol")
            body, err = broker_mod.close_position(osym)
            if err:
                out["errors"].append(f"close {osym}: {err}")
                continue
            closed.append((key, {
                "symbol": osym,
                "closed_at": datetime.now(ET).isoformat(timespec="seconds"),
            }))

    if not opened and not closed:
        out["ran"] = True
        out["reason"] = "nothing to do — every open position is placed and " \
                        "every closed one is flattened"
        return out

    entry_stamp = dict(opened)       # position key -> broker order
    exit_stamp = dict(closed)        # position key -> close receipt

    def _apply(state: dict) -> dict:
        for pos in state.get("positions", []):
            k = _pos_key(pos)
            if k in entry_stamp:
                pos["broker_order"] = entry_stamp[k]
            if k in exit_stamp:
                pos["broker_closed"] = exit_stamp[k]
        return state

    try:
        atomicio.update_json(PAPER_FILE, _apply, _EMPTY_LEDGER)
    except Exception as e:
        out["reason"] = f"ledger write-back failed: {e}"
        return out
    out["ran"] = True
    out["opened"] = [v for _, v in opened]
    out["closed"] = [v for _, v in closed]
    return out


def dashboard() -> dict:
    """Payload for GET /api/options."""
    return {
        "settings": _cfg(),
        "stats": stats(),
        "open": [p for p in _paper_load().get("positions", [])
                 if p.get("status") == "open"],
        "latest": latest_signals(),
    }
