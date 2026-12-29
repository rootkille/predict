"""Check what the app needs on this machine. Saves no forecast, prints no key.

    uv run python scripts/check_local.py
"""
from __future__ import annotations

import sys
import time
from datetime import datetime


def main() -> int:
    from predict import analyze, config, data, llm, quality, settings
    bad = 0

    def report(name, ok, detail, needed=True):
        nonlocal bad
        bad += (not ok) and needed
        print(f"{'OK  ' if ok else 'FAIL' if needed else 'WARN'} {name}: {detail}", flush=True)

    print(f"Checked {datetime.now(quality.ET):%Y-%m-%d %H:%M} ET, Python {sys.version.split()[0]}")
    report("Telegram", True, "on" if settings.tg_enabled() else "off, no calls are made")
    served = False
    try:
        report("Model server", True, f"serving {llm.probe_model()}")
        served = True
    except Exception as e:
        report("Model server", False, f"{type(e).__name__}: {e}")
        try:                       # the key may be fine and only the name wrong
            import json, urllib.request
            q = urllib.request.Request(config.OMLX_BASE_URL.rstrip("/") + "/models",
                                       headers={"Authorization": f"Bearer {config.OMLX_API_KEY}"})
            names = [m["id"] for m in json.loads(urllib.request.urlopen(q, timeout=8).read())["data"]]
            print("     models it offers:", ", ".join(names))
        except Exception:
            pass
    if served:
        brief = ("SYMBOL: TEST\nspot 740.00, horizon sigma 0.15%, 85% band "
                 "738.40 to 741.60, no news.\nProduce the prediction report for: in 30 min")
        t = time.time()
        try:
            p = analyze.parse_prediction(llm.chat(analyze.SYSTEM_PROMPT, brief)) or {}
            ok = p.get("prob_up") is not None and p.get("point_prediction") is not None
            report("Model answer", ok, f"{'readable' if ok else 'NOT readable'}, {time.time() - t:.0f} seconds")
        except Exception as e:
            report("Model answer", False, f"{type(e).__name__}: {e}")
    spot = None
    try:
        spot = (data.fetch_quote("^XSP") or {}).get("last_price")
        report("XSP price", bool(spot), str(spot))
        age = quality.price_age_sec("^XSP")
        report("Newest price", age is not None, f"{age} seconds old (large when the market is closed)", False)
    except Exception as e:
        report("XSP price", False, f"{type(e).__name__}: {e}")
    c = data.fetch_chain_slice("^XSP", spot) if spot else None
    live = [r for r in (c or {}).get("rows", []) if r.get("bid") and r.get("ask")]
    report("Option prices", bool(live), f"{len(live)} quotes, expiry {(c or {}).get('expiry')}", False)
    print("RESULT:", "ready" if not bad else f"{bad} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
