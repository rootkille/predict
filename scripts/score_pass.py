"""Standalone scoring pass — safe to run on a schedule (every 30 min).

Scores every prediction whose horizon has passed, appends a summary row to
predictions/accuracy_log.csv, and prints the current calibration stats.
Runs in-process (no HTTP server needed) and never raises: a failed pass is
logged and exits 0 so the scheduler isn't disturbed.
"""
from __future__ import annotations

import csv
import json
import sys
import traceback
from datetime import datetime
from zoneinfo import ZoneInfo

from predict import scoring

ET = ZoneInfo("America/New_York")
LOG = scoring.config.DATA_DIR / "accuracy_log.csv"


def main() -> int:
    now = datetime.now(ET)
    try:
        newly = scoring.score_all()
        stats = scoring.calibration_stats()
    except Exception:
        print(f"[{now:%H:%M:%S}] scoring pass FAILED:\n{traceback.format_exc()}")
        return 0  # don't disturb the scheduler

    row = {
        "timestamp_et": now.isoformat(timespec="seconds"),
        "newly_scored": len(newly),
        "n_scored": stats.get("n", 0),
        "mae_pct": stats.get("mae_pct"),
        "naive_mae_pct": stats.get("naive_mae_pct"),
        "skill_vs_naive": stats.get("skill_vs_naive"),
        "direction_accuracy": stats.get("direction_accuracy"),
        "band85_hit_rate": stats.get("band85_hit_rate"),
        "mean_brier": stats.get("mean_brier"),
    }
    write_header = not LOG.exists()
    with LOG.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)

    # push graded results to Telegram — one reply per call, threaded to its 🎯
    # in the same chat the prediction was posted to
    if newly:
        try:
            from predict import telegram
            for s in newly:
                try:
                    reply_to, chat = telegram.lookup_message_id(s.get("symbol"), s.get("target_et"))
                    telegram.send(telegram.fmt_grade(s, stats), chat_id=chat, reply_to=reply_to)
                except Exception:
                    pass
        except Exception:
            pass

    # paper options loop — first the exit plan (TP/stop before target time),
    # then settle anything whose target has passed. Pushes are deduped
    # cross-process (fills.claim_push): the app's live exit watch settles the
    # same position on its ~2-min cadence — the first claimer pushes, this
    # pass stays silent. Reporter P&L lines ride every settlement.
    try:
        from predict import options as opt, telegram, fills
        early = opt.check_exits()
        pstats = opt.stats()
        for c in early:
            print(f"  {c.get('exit_reason')} paper {c['side']} {c['symbol']} "
                  f"@ {c.get('actual')}: {c.get('ret_pct')}% net "
                  f"(mark {c.get('mark')} vs prem {c.get('premium')})")
            try:
                if fills.claim_push(c, "early"):
                    msg = telegram.fmt_paper_close(c, pstats)
                    rows = fills.user_pnl_rows(c)
                    if rows:
                        msg += "\n" + telegram.fmt_user_rows(rows)
                    telegram.send(msg)
            except Exception:
                pass
        closed = opt.grade_open()
        pstats = opt.stats()
        for c in closed:
            print(f"  📗 paper {c['side']} {c['symbol']}: {c.get('ret_pct')}% net "
                  f"(settle {c.get('settle')} vs prem {c.get('premium')} "
                  f"@ cost {c.get('cost_pct')}%)")
            try:
                if fills.claim_push(c, "mature"):
                    msg = telegram.fmt_paper_close(c, pstats)
                    rows = fills.user_pnl_rows(c)
                    if rows:
                        msg += "\n" + telegram.fmt_user_rows(rows)
                    telegram.send(msg)
            except Exception:
                pass
    except Exception:
        pass

    print(f"[{now:%H:%M:%S} ET] pass done | newly scored: {len(newly)}")
    for s in newly:
        print(f"  ✓ {s['symbol']} {s['horizon']}: predicted vs actual {s['actual']} "
              f"(err {s.get('point_error_pct', '?')}%, naive {s.get('naive_error_pct', '?')}%)")
        for c in s.get("diagnosis", []):
            print(f"      diagnose: [{c['cause']} w={c['weight']}] {c['evidence']}")
            print(f"                action: {c['action']}")
        for k, v in (s.get("self_healing") or {}).items():
            print(f"      heal[{k}]: {v}")

    # self-healing controller summary (per symbol since the watchlist split)
    try:
        from predict import adaptive
        all_ad = adaptive.all_summaries()
        shown = {s: a for s, a in all_ad.items() if a.get("n_updates")}
        if not shown:
            print("  self-healing: neutral (no graded updates yet)")
        for sym, ad in shown.items():
            print(f"  self-healing [{sym}]: band x{ad['band_scale_applied']} "
                  f"| sigma x{ad['sigma_scale_applied']} "
                  f"| prob bias {ad['prob_bias_applied']:+.3f} | updates {ad['n_updates']}"
                  + (" | DRIFT ACTIVE" if ad["drift_active"] else ""))
    except Exception:
        pass
    # α auto-tuner state (global): the stabilizer's learned trust parameter
    try:
        from predict import tuning
        t = tuning.summary()
        if t.get("n"):
            print(f"  α-tuner: base {t['alpha_base']} · n={t['n']} paired · "
                  f"EWMA Δbrier(raw−stab) {t['ewma_delta']:+.4f} · "
                  f"raw {t['avg_brier_raw']} vs stab {t['avg_brier_stab']} · "
                  f"{'SETTLED' if t.get('settled') else 'tuning…'}")
    except Exception:
        pass
    if stats.get("n", 0):
        print(f"  stats: n={stats['n']} MAE={stats.get('mae_pct')}% "
              f"skill_vs_naive={stats.get('skill_vs_naive')} "
              f"dir={stats.get('direction_accuracy')} band85={stats.get('band85_hit_rate')} "
              f"brier={stats.get('mean_brier')}")
        for h in stats.get("correction_hints", []):
            print(f"  hint: {h}")
        tr = stats.get("trend") or {}
        if tr.get("recent"):
            r, p = tr["recent"], tr.get("prior")
            print(f"  trend: last{tr['window']} dir={r.get('dir')} brier={r.get('brier')}"
                  + (f" vs prior{tr['window']} dir={p.get('dir')} brier={p.get('brier')}"
                     f" → {tr.get('direction')}" if p else " (building)"))
    else:
        print("  stats: awaiting first scored predictions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
