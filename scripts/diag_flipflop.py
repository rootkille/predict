"""Diagnose the 12:14 CALL -> 12:36 PUT -> 12:37 CALL flip-flop: what did
each record actually see (prob, horizon, news state) and what did the LLM say?
"""
import glob
import json
import re

for pref in ("1214", "1236", "1237", "1246"):
    for f in glob.glob(f"predictions/^XSP_20261223_{pref}*.json"):
        r = json.load(open(f))
        p = r.get("prediction") or {}
        h = r.get("horizon") or {}
        nv = r.get("news_velocity") or {}
        rep = r.get("report_markdown") or ""
        print("===", r.get("created_at"), "| target",
              (h.get("target_et") or "")[-14:], "| tmin",
              h.get("trading_minutes_ahead"), "| label:", h.get("label"))
        print("  point", p.get("point_prediction"), p.get("direction"),
              "P(up)", p.get("prob_up"), "| conf", p.get("confidence"))
        print("  news:", nv.get("verdict"), "| burst", nv.get("burst"),
              "| velocity", nv.get("velocity_per_hr"),
              "| headlines", len(nv.get("headlines") or []))
        bits = [l.strip() for l in rep.split("\n")
                if re.search(r"momentum|trend|drift|reversal|breakout|support|"
                             r"resist|headlin|news|grind|rally|slide", l, re.I)]
        for l in bits[:3]:
            print("  LLM:", l[:160])
        f2 = r.get("features") or {}
        print("  feat: spot", f2.get("spot"), "| drift",
              f2.get("expected_drift_pct"), "| rsi-ish",
              {k: v for k, v in f2.items() if "trend" in k or "momentum" in k})