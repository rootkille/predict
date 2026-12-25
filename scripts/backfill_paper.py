"""One-off: retroactively evaluate today's stored predictions with the
options verdict engine, tally CALL/PUT/SKIP, backfill non-SKIP paper
positions, grade them at the actual close, and print the batch summary.

This opens and settles real paper positions. It is behind __main__ so that
importing it cannot do that as a side effect.
"""
import glob
import json
import sys

sys.path.insert(0, "src")
from predict import options, scoring, telegram  # noqa: E402


def main() -> None:
    tally = {"CALL": 0, "PUT": 0, "SKIP": 0}
    rows, fired = [], []
    for fp in sorted(glob.glob("predictions/*.json")):
        if scoring.is_state_file(fp.split("/")[-1]):
            continue
        try:
            with open(fp) as f:
                rec = json.load(f)
        except Exception:
            continue
        if not rec.get("symbol"):
            continue
        sig = options.evaluate(rec)
        if not sig:
            continue
        tally[sig["action"]] += 1
        t = (rec.get("created_at") or "")[11:16]
        burst = "B" if (rec.get("news_velocity") or {}).get("burst") else " "
        detail = "; ".join(sig["reasons"])[:52] or f"prem ${sig['premium']}/sh"
        rows.append(f"{t} {rec['symbol']:>4} P(up)={sig['prob_up']:.2f} "
                    f"sig={sig['est_move_pct']}% {burst}| {sig['action']:<4} {detail}")
        if sig["action"] != "SKIP":
            fired.append((fp, rec, sig))

    print("\n".join(rows))
    print("\nTALLY:", tally)

    # --- backfill: open paper positions for today's non-SKIP verdicts
    opened = []
    for fp, rec, sig in fired:
        pos = options.maybe_open(rec, fp)
        if pos:
            opened.append(pos)
    print(f"\nbackfilled {len(opened)} paper positions")

    closed = options.grade_open()  # targets all <= 16:00 today; now is past
    stats = options.stats()
    lines = ["📗 <b>paper backfill</b> — today's signals (pre-EWMA vol vintage)"]
    for c in closed:
        mark = "✅" if (c.get("pnl") or 0) > 0 else "❌"
        lines.append(f"{mark} {c['side']} {c['symbol']} {c.get('ret_pct'):+.1f}% net "
                     f"({c.get('spot')}→{c.get('actual')}, prem {c.get('premium')})")
    lines.append(f"batch: {stats['closed']} closed · W/R {stats['win_rate']} · "
                 f"avg {stats['avg_ret_pct']}% net")
    msg = "\n".join(lines)
    print("\n" + msg.replace("<b>", "").replace("</b>", ""))
    if "--send" in sys.argv:
        print("telegram:", telegram.send(msg))


if __name__ == "__main__":
    main()