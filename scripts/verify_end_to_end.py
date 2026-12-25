"""Run one real analysis into a scratch directory and print what came back.

A verification harness, not part of the app. It exists because the honest way
to check that the pipeline produces a complete prediction is to run it — and
running it through the app would post to a real Telegram chat and write a real
record into predictions/, which is the evidence base. So:

  * config.DATA_DIR is repointed at a scratch directory BEFORE any other
    predict module is imported, so the paper ledger, the accuracy log and the
    record all land there;
  * telegram.notify_prediction is stubbed out, so nothing is sent anywhere.

    docker exec predict python /app/scripts/verify_end_to_end.py "^XSP" close
"""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

_scratch = pathlib.Path(tempfile.mkdtemp(prefix="predict-verify-"))

from predict import config          # noqa: E402  (must come before the rest)

config.DATA_DIR = _scratch
# rebind the modules that took DATA_DIR at import time
from predict import options as _options   # noqa: E402

_options.PAPER_FILE = _scratch / "paper_positions.json"

from predict import analyze, telegram, ticket   # noqa: E402

_sent: list = []
telegram.notify_prediction = lambda *a, **k: _sent.append(a)

# notify_prediction is the one send analyze() is *supposed* to make, and the
# stub above swallowed it. But analyze() reaches for other telegram helpers too
# (a fills push, a grade push), and those would go to a real chat. A hard
# tripwire: any of them reaching the wire is a failure, not a count.
_wire: list = []
telegram.send = lambda *a, **k: _wire.append((a, k)) or False


def main() -> int:
    symbol = (sys.argv[1] if len(sys.argv) > 1 else "^XSP").upper()
    horizon = sys.argv[2] if len(sys.argv) > 2 else "close"

    t0 = time.time()
    rec = analyze.analyze(symbol, horizon)
    took = time.time() - t0

    print(f"\n=== {symbol} {horizon} — {took:.0f}s, scratch {_scratch}")
    print(f"prediction push intercepted (expected 1): {len(_sent)}")

    pred = rec.get("prediction") or {}
    feats = rec.get("features") or {}
    hz = rec.get("horizon") or {}
    checks = [
        ("created_at", rec.get("created_at")),
        ("target_et", hz.get("target_et")),
        ("spot", feats.get("spot")),
        ("sigma_pct", feats.get("horizon_sigma_pct")),
        ("point_prediction", pred.get("point_prediction")),
        ("range_85", pred.get("range_85")),
        ("prob_up", pred.get("prob_up")),
        ("direction", pred.get("direction")),
        ("confidence", pred.get("confidence")),
        # The prose is not a "narrative" field. It is one sentence of risk on
        # the prediction, plus the whole LLM report as markdown.
        ("key_risk", pred.get("key_risk")),
        ("report_markdown", f"{len(rec.get('report_markdown') or '')} chars"),
        ("news_burst_class", rec.get("prediction", {}).get("news_burst_class")
         or pred.get("news_burst_class")),
        ("signals", sorted((rec.get("signals") or {}).keys())),
        ("quality_warnings", len(rec.get("quality_warnings") or [])),
        ("validation_flags", rec.get("validation_flags")),
    ]
    missing = []
    for name, val in checks:
        flag = "MISSING" if val in (None, "", [], {}) else "ok"
        if flag == "MISSING":
            missing.append(name)
        print(f"  {flag:8} {name}: {val}")

    if _wire:
        print(f"  !! {len(_wire)} telegram send(s) reached the wire — the stub "
              f"did not cover them")
        missing.append("telegram tripwire")

    sig = rec.get("options_signal")
    print(f"\n  options_signal: "
          f"{'none' if not sig else sig.get('action') + ' ' + str(sig.get('side'))}")
    for r in (sig or {}).get("reasons") or []:
        print(f"    reason: {r}")

    tk = ticket.build(symbol)
    d, b, x = tk.get("direction") or {}, tk.get("bid") or {}, tk.get("exit") or {}
    print(f"  ticket: market={tk.get('market')} tradable={tk.get('tradable')} "
          f"spot={tk.get('spot')} source={tk.get('spot_source')}")
    print(f"    1 direction : {d.get('action')} {d.get('side')} "
          f"(P(up) {d.get('prob_up')})")
    print(f"    2 bid       : {b.get('action')} "
          f"{b.get('strike')} {b.get('expiry')} limit={b.get('limit_x100')}")
    print(f"    3 sell      : {x.get('action')} tp={x.get('take_profit')} "
          f"cut={x.get('cut')} out_by={x.get('out_by')}")
    for r in tk.get("reasons") or []:
        print(f"    reason: {r}")

    print(f"\n  files written to scratch: "
          f"{sorted(p.name for p in _scratch.iterdir())}")
    print(f"  full record: "
          f"{[p.name for p in _scratch.glob('*.json')]}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())