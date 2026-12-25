"""Broker-vs-system chain snapshot — companion to docs/task-broker-chain-check.md.

Prints the system-side ^XSP option quotes (nearest expiry, ATM strike,
call + put bid/ask/last/volume/IV) as a markdown table, ready to compare
against the broker terminal AT THE SAME MOMENT. Run this while looking at
your broker's chain (within +/-5 minutes) and fill the worksheet in.

Never raises: prints whatever it could fetch and exits 0.
"""
from __future__ import annotations

import pathlib
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

ET = ZoneInfo("America/New_York")
SYMBOL = "^XSP"


def _fmt(row, key):
    if not row:
        return "—"
    v = row.get(key)
    return "—" if v is None else v


def _iv(row):
    if not row or row.get("iv") is None:
        return "—"
    return f"{float(row['iv']):.2f}"


def main() -> int:
    now = datetime.now(ET)
    print(f"# ^XSP chain snapshot — {now:%Y-%m-%d %H:%M:%S} ET\n")
    try:
        from predict import data, quality
    except Exception as e:
        print(f"import failed: {e}")
        return 0

    # spot: the bridged live price when the native feed can't be trusted
    # (Yahoo doesn't stream ^XSP intraday), else the native quote
    spot, note = quality.bridged_price(SYMBOL)
    if spot is None:
        try:
            spot = data.fetch_quote(SYMBOL).get("last_price")
            note = "native daily quote"
        except Exception:
            spot = None
    if spot is None:
        print("no spot available — cannot pick strikes")
        return 0
    print(f"spot **{spot}** ({note or 'native'})\n")

    chain = data.fetch_chain_slice(SYMBOL, spot)
    if not chain or not (chain.get("rows") or []):
        print("chain fetch returned NOTHING — that is itself a finding: "
              "the trade ticket would fall back to model-only gates.")
        return 0

    rows = chain["rows"]
    atm = min(rows, key=lambda r: abs(float(r["strike"]) - float(spot)))["strike"]
    print(f"nearest expiry **{chain.get('expiry')}** · source {chain.get('source')}")
    print(f"fetched at {chain.get('fetched_at')} · ATM strike **{atm}**\n")

    c = data.chain_row_for(chain, atm, "call")
    p = data.chain_row_for(chain, atm, "put")

    def spread(r):
        if not r or r.get("bid") is None or r.get("ask") is None:
            return "—"
        sp = float(r["ask"]) - float(r["bid"])
        mid = (float(r["ask"]) + float(r["bid"])) / 2
        return f"${sp:.2f} ({sp / mid * 100:.1f}%)" if mid else f"${sp:.2f}"

    print("| Field            | Broker (fill in) | System (auto) |")
    print("|------------------|------------------|---------------|")
    print(f"| Expiry           |                  | {chain.get('expiry')} |")
    print(f"| Strike (ATM)     |                  | {atm} |")
    print(f"| CALL bid / ask   |                  | {_fmt(c, 'bid')} / {_fmt(c, 'ask')} |")
    print(f"| CALL last        |                  | {_fmt(c, 'last')} |")
    print(f"| CALL volume      |                  | {_fmt(c, 'volume')} |")
    print(f"| CALL IV (%)      |                  | {_iv(c)} |")
    print(f"| CALL spread      |                  | {spread(c)} |")
    print(f"| PUT bid / ask    |                  | {_fmt(p, 'bid')} / {_fmt(p, 'ask')} |")
    print(f"| PUT last         |                  | {_fmt(p, 'last')} |")
    print(f"| PUT volume       |                  | {_fmt(p, 'volume')} |")
    print(f"| PUT IV (%)       |                  | {_iv(p)} |")
    print(f"| PUT spread       |                  | {spread(p)} |")

    # staleness warnings — the exact failure mode the "verify w/ broker"
    # label exists for: a zero print means the feed has no live quote
    stale = [f"{side} {name}" for side, r in (("CALL", c), ("PUT", p))
             for name in ("bid", "ask") if r and not r.get(name)]
    if stale:
        print(f"\n⚠️ zero print(s) on: {', '.join(stale)} — stale-feed signal, "
              "note it in the worksheet")
    print("\nCompare within ±5 minutes of your broker check — options quotes move. "
          "If your broker feed is delayed (e.g. 15 min), note the delay time.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # never disturb the caller
        print(f"snapshot FAILED: {e}")
        sys.exit(0)
