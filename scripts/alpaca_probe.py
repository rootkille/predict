"""Read-only Alpaca PAPER probe — answer the questions before any order moves.

Run this first, with the keys in .env, and before turning on place_orders:

    .venv/bin/python -I scripts/alpaca_probe.py

It answers, in order:
  1. are the credentials wired, and to which host (always the paper host);
  2. does the account exist, what is its equity, and what OPTIONS LEVEL it has
     — a long call or put needs level 2 and a level-0 account rejects every
     order the app can build;
  3. does the broker actually list the XSP contract the app would trade, and is
     it marked tradable;
  4. what the paper positions look like right now.

It places NO orders and cancels NOTHING. It cannot: broker.submit_limit is the
only write path and it is behind a second switch this script never touches.

Never prints a key. Prints the last four characters of the key id and nothing
else, because "is it the right key" is the question and the key is not.
"""
import sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

sys.path.insert(0, "src")
from predict import broker  # noqa: E402

ET = ZoneInfo("America/New_York")
ROOT = "XSP"


def _line(label: str, value: str, bad: bool = False) -> None:
    print(f"  {'✗' if bad else '·'} {label:<28} {value}")


def main() -> int:
    now = datetime.now(ET)
    print(f"\n=== Alpaca PAPER probe — {now:%Y-%m-%d %H:%M %Z} ===\n")
    print(f"host (constant, not configurable): {broker.PAPER_BASE}\n")

    st = broker.status()
    _line("credentials in .env", "yes " + st["key_mask"] if st["credentials"]
          else "NO — set ALPACA_KEY_ID / ALPACA_SECRET_KEY",
          not st["credentials"])
    _line("settings broker.enabled", str(st["enabled"]))
    _line("settings broker.place_orders", str(st["place_orders"])
          + ("  (ARMED — orders will submit)" if st["armed"] else ""))
    if not st["credentials"]:
        print("\nNothing further to check without credentials.\n")
        return 1
    if not st["enabled"]:
        print("\nbroker.enabled is off — read-only calls are refused too. "
              "Turn it on from the Settings page to continue.\n")
        return 1

    # 2) the account
    acct, err = broker.account()
    if err:
        _line("account", err, bad=True)
        print("\nThe key is set but the paper account did not answer. Check it "
              "is a PAPER key — a live key is rejected here by design, because "
              "the host cannot be pointed anywhere else.\n")
        return 1
    lvl = acct.get("options_approved_level")
    _line("account status", str(acct.get("status")))
    _line("equity", f"${float(acct.get('equity') or 0):,.2f}")
    _line("options_approved_level", str(lvl),
          bad=(lvl is None or int(lvl) < 2))
    if lvl is not None and int(lvl) < 2:
        print("    ^ a long call or put needs level 2. At this level every "
              "order the app would place is rejected.\n")
    blocked = acct.get("trading_blocklist")
    if isinstance(blocked, list) and blocked:
        _line("trading_blocklist", ", ".join(map(str, blocked[:6])), bad=True)

    # 3) the contract the app would actually trade
    #    Nearest weekday expiry at least a day out, ATM to the current spot.
    spot = None
    try:
        from predict import data as data_mod
        snap = data_mod.fetch_quote("^XSP") or {}
        spot = snap.get("last_price") or snap.get("previous_close")
    except Exception:
        pass   # a missing spot only costs the strike guess; the rest still runs
    expiry = (now + timedelta(days=1)).date()
    while expiry.weekday() >= 5:
        expiry += timedelta(days=1)
    strike = round(spot) if spot else 0
    print(f"\ncontract lookup — {ROOT} {strike or '?'}C "
          f"{expiry:%Y-%m-%d} (spot {spot})")
    c, err = broker.find_contract(ROOT, "CALL", strike, expiry.isoformat()) \
        if strike else (None, "no spot — cannot pick a strike")
    if err:
        _line("contract", err, bad=True)
    else:
        _line("symbol", c.get("symbol"))
        _line("tradable", str(c.get("tradable")), bad=not c.get("tradable"))
        _line("expiration", str(c.get("expiration_date")))
        _line("strike", str(c.get("strike_price")))
        print(f"    {broker.settle_warning(c)}")

    # 4) what is already there
    pos, err = broker.positions()
    print()
    if err:
        _line("positions", err, bad=True)
    elif not pos:
        _line("positions", "none open")
    else:
        for p in pos:
            _line("position", f"{p.get('symbol')} qty {p.get('qty')} "
                              f"unrealized ${p.get('unrealized_pl')}")

    print("\nread-only probe complete — no orders were placed or cancelled.\n")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)