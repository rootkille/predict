"""Rebuild the scores and the learned corrections. Forecast files are not touched.

    python scripts/migrate_scores.py            # report only
    python scripts/migrate_scores.py --apply    # back up, then rebuild

Stop the app first when using --apply. Undo: copy the two files back from
predictions/backup_<time>/.
"""
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime

from predict import adaptive, atomicio, config, scoring, tuning


def pooled_old(card: list) -> dict:
    """The record as the old page computed it."""
    e = [x for x in card if "error" not in x
         and "approximate" not in (x.get("actual_method") or "")]
    hit = [x["direction_hit"] for x in e if "direction_hit" in x]
    return {"scored": len(e),
            "direction": round(sum(hit) / len(hit), 3) if hit else None,
            "days": sorted({(x.get("target_et") or "")[:10] for x in e})}


def main() -> int:
    card = scoring.load_scorecard()
    recs = {(r.get("symbol"), (r.get("horizon") or {}).get("target_et"),
             r.get("created_at")): r for _c, _f, r in scoring.iter_records()}
    for e in card:                      # derived copies, needed by the record
        r = recs.get((e.get("symbol"), e.get("target_et"), e.get("created_at")))
        if r:
            e.setdefault("prob_up", (r.get("prediction") or {}).get("prob_up"))
            e.setdefault("trigger", r.get("trigger"))
    closed = [e for e in card if e.get("target_et")
              and not scoring.target_was_open(e["target_et"])]
    print("OLD:", json.dumps(pooled_old(card)))
    print(f"Excluded, market closed at the target: {len(closed)}",
          sorted({e["target_et"][:10] for e in closed}))
    keep = scoring.load_scorecard
    scoring.load_scorecard = lambda: card
    try:
        for sym in sorted({e.get("symbol") for e in card if e.get("symbol")}):
            for row in scoring.horizon_record(sym):
                print("NEW:", sym, json.dumps(row))
    finally:
        scoring.load_scorecard = keep
    if "--apply" not in sys.argv:
        print("Report only. Nothing was changed.")
        return 0

    back = config.DATA_DIR / f"backup_{datetime.now(scoring.ET):%Y%m%d_%H%M%S}"
    back.mkdir()
    for f in (scoring.SCORECARD, adaptive.STATE, tuning.STATE):
        if f.exists():
            shutil.copy2(f, back / f.name)
    atomicio.write_json(scoring.SCORECARD, card)
    # Relearn from zero: each valid outcome once, in time order. Reset epochs
    # are kept, so evidence discarded on purpose stays discarded.
    epochs = {s: adaptive.reset_epoch(s) for s in adaptive.all_summaries()}
    atomicio.write_json(adaptive.STATE, adaptive._empty())
    for s, ep in epochs.items():
        if ep:
            st = adaptive.load_state(s)
            st["reset_epoch"] = ep
            adaptive.save_state(st, s)
    tuning.reset()
    n = 0
    for e in sorted(card, key=lambda x: str(x.get("created_at"))):
        if ("error" in e or "approximate" in (e.get("actual_method") or "")
                or e.get("target_et") and not scoring.target_was_open(e["target_et"])):
            continue
        ep = epochs.get(e.get("symbol"))
        if ep and str(e.get("created_at") or "")[:19] < ep[:19]:
            continue
        r = recs.get((e.get("symbol"), e.get("target_et"), e.get("created_at"))) or {}
        adaptive.update({**e, "_prob_up": e.get("prob_up"), "_pred_sigma_pct":
                         (r.get("snapshot_at_analysis") or {}).get("sigma_pct")})
        tuning.update_from_score(e)
        n += 1
    print(f"Relearned from {n} outcomes. Backup: {back}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
