"""Replay a day's stored predictions chronologically through the position-
aware verdict engine (hold duplicates, flip guard) AND the exit plan
(TP at 1-sigma / cut at 0.4 sigma / out at target) against the settled 1-min
tape. Read-only: never touches paper_positions.json.

For each signal it shows: the verdict the FIXED engine gives (vs what the
stateless engine said), the exit outcome if a position opened, and the
hold-to-close result recorded by the paper loop.
"""
import glob
import json
import math
import sys
from datetime import datetime

import yfinance as yf

sys.path.insert(0, "src")
from predict import options, signals, stability  # noqa: E402

from predict import scoring  # noqa: E402

ET = signals.ET
SKIP = scoring.STATE_FILES


def held_results():
    try:
        state = json.loads(open("predictions/paper_positions.json").read())
    except Exception:
        return {}
    return {(p.get("symbol"), p.get("created_at")): p
            for p in state.get("positions", []) if p.get("status") == "closed"}


def load_bars(day):
    """1-min tape for `day`.

    period="1d" only ever yields TODAY, so this could not replay any earlier
    day however the caller asked. 5d covers a recent week; older days come
    back empty and main() says so instead of pretending."""
    h = yf.Ticker("^XSP").history(period="5d", interval="1m")
    if h.empty:
        return h
    h.index = h.index.tz_convert(ET)
    return h[h.index.date == day]


def replay_exit(sig, bars, target):
    """Walk the tape from entry; return (reason, at, px, ret%, mfe, mae)."""
    spot, tp, sl = sig["spot"], sig["exit_target"], sig["exit_stop"]
    call = sig["side"] == "CALL"
    t0_min = sig["minutes_ahead"] or 30
    sigma_annual = ((sig["est_move_pct"] or 0) / 100.0) / math.sqrt(
        t0_min / (390 * 252))
    path = bars[bars.index > datetime.fromisoformat(sig["created_at"])
                .replace(tzinfo=ET)]
    mfe = mae = 0.0
    for t, row in path.iterrows():
        px = float(row.Close)
        fav = (px - spot) if call else (spot - px)
        mfe, mae = max(mfe, fav), min(mae, fav)
        hit_tp = (px >= tp) if call else (px <= tp)
        hit_sl = (px <= sl) if call else (px >= sl)
        if hit_tp or hit_sl:
            t1 = max((target - t).total_seconds() / 60.0, 1.0) / (390 * 252)
            mark = options.bsm(px, sig["strike"], t1, sigma_annual,
                               options.RISK_FREE_FALLBACK,
                               "call" if call else "put")
            c = sig["cost_pct"] / 200.0
            outlay = sig["premium"] * (1 + c)
            ret = round((mark * (1 - c) - outlay) / outlay * 100, 1)
            return ("🎯 TP" if hit_tp else "🛑 STOP"), t, px, ret, mfe, mae
    if path.empty:
        # signal created after the last bar of the tape — nothing to walk
        return "⏱ n/a", target, None, None, 0.0, 0.0
    return "⏱ close", path.index[-1], float(path.Close.iloc[-1]), None, mfe, mae


def main():
    day = datetime.now(ET).date()
    for arg in sys.argv[1:]:
        if not arg.startswith("--"):
            day = datetime.fromisoformat(arg).date()
    bars = load_bars(day)
    if bars.empty:
        print("no bars for", day)
        return
    held = held_results()

    recs = []
    for fp in sorted(glob.glob("predictions/*.json")):
        if fp.split("/")[-1] in SKIP:
            continue
        try:
            rec = json.load(open(fp))
        except Exception:
            continue
        if not rec.get("symbol") or (rec.get("created_at") or "")[:10] != str(day):
            continue
        recs.append(rec)
    recs.sort(key=lambda r: r.get("created_at") or "")

    open_sim = None   # most recent simulated open position (guard context)
    prev_by_key = {}  # (symbol, target_et) -> previous record (EWMA chains)
    print(f"chronological replay — {day} "
          f"(stabilized prob + hold + flip guard + exit plan)\n")
    n_open = 0
    for rec in recs:
        created = datetime.fromisoformat(rec["created_at"])
        if created.tzinfo is None:
            created = created.replace(tzinfo=ET)
        # a simulated position stops blocking the guard once it has exited
        if open_sim and open_sim.get("exit_at") and open_sim["exit_at"] <= created:
            open_sim = None
        # stabilize against the chain for THIS question (symbol+target),
        # then decide
        work = json.loads(json.dumps(rec))
        key = (rec.get("symbol"),
               (rec.get("horizon") or {}).get("target_et"))
        stab_block = stability.stabilize_prob(work, prev=prev_by_key.get(key))
        prev_by_key[key] = work
        sig = options.evaluate(work, open_pos=open_sim)
        if not sig:
            continue
        raw_p = (work.get("prediction") or {}).get(
            "prob_up_raw", (rec.get("prediction") or {}).get("prob_up"))
        prob_txt = f"P(up) {raw_p:.2f}"
        if stab_block:
            prob_txt += (f"→{stab_block['stabilized']:.2f}"
                         f"(α{stab_block['alpha']:.2f})")
        base = f"{created:%H:%M} {prob_txt} spot {sig['spot'] or 0:>7.2f}"
        h = held.get((rec["symbol"], rec["created_at"]))
        hold_ret = h.get("ret_pct") if h else None

        if sig["action"] == "SKIP" and any("flip guard" in r for r in sig["reasons"]):
            print(f"{base} | ⛔ FLIP GUARD — {sig['reasons'][-1]}")
            continue
        if sig["action"] == "SKIP":
            print(f"{base} | ⏸ SKIP — {(sig['reasons'] or ['?'])[0][:60]}")
            continue  # coin flip / cost floor / IV / burst: unchanged behaviour
        if sig.get("hold_since"):
            print(f"{base} | ✋ HOLD — same {sig['side']} open since "
                  f"{sig['hold_since']}, no duplicate")
            continue

        # fresh position: replay exits on the tape
        target = datetime.fromisoformat(sig["target_et"])
        reason, at, px, ret, mfe, mae = replay_exit(sig, bars, target)
        n_open += 1
        open_sim = {"side": sig["side"], "created_at": rec["created_at"],
                    "exit_at": at}
        print(f"{base} | {sig['action']:<4} opened | TP {sig['exit_target']} "
              f"stop {sig['exit_stop']} | {reason} @ {at:%H:%M} px {px:.2f} "
              f"| exit {ret if ret is not None else '--':>6}% "
              f"vs hold {hold_ret if hold_ret is not None else '--':>6}% "
              f"| MFE {mfe:+.2f} MAE {mae:+.2f}")

    print(f"\nfixed engine would have opened {n_open} position(s) today "
          f"(stateless engine opened 4, incl. one self-contradicting PUT)")


if __name__ == "__main__":
    main()