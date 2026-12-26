"""Alpaca PAPER broker client — the empirical check on the simulation.

The paper loop in options.py estimates an entry with BSM, marks an early exit
with BSM using the entry's sigma, applies a blanket cost_pct for friction, and
assumes an instant fill at mid. Those are four assumptions stacked on top of
each other, and when the graded return comes back wrong there is no way to tell
which layer broke — the simulation or the signal. A real broker fills answer
that, which is the only reason this module exists.

WHAT THIS IS NOT. It is not a strategy. Nothing here decides a side, a strike
or a size; options.evaluate() does, and this module carries the verdict to a
paper account and reads back what happened.

SAFETY — read before changing anything:

  * The host is a module constant and there is deliberately NO way to override
    it. Not an env var, not a setting, not a parameter. A stray live key
    reaching api.alpaca.markets places a REAL order with real money, and the
    failure mode of "I meant paper" must not be reachable by configuration.
  * Keys are read from .env only (ALPACA_KEY_ID / ALPACA_SECRET_KEY) and never
    appear in a return value, a log line, an error string or a settings file.
    _redact() scrubs them from anything that might carry an API error body.
  * Two independent switches must be on before an order leaves the building:
    the credentials in .env, AND broker.enabled in settings. Both default off.
  * Alpaca supplies NO index market data. Quotes, signals and greeks come from
    the existing yfinance path in data.py; this client only places orders and
    reads back account/position state.

Style matches telegram.py: urllib.request rather than a new dependency, and
every public function returns (value, error) and never raises.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request

from . import config

# The one and only host. See the safety note above — this is not configurable
# on purpose.
PAPER_BASE = "https://paper-api.alpaca.markets"

_TIMEOUT = 15


# ------------------------------------------------------------------ credentials
# The .env names live in config.py, which loads .env into the process; this
# module reads them from there so there is exactly one place that spells them.

def key_id() -> str:
    """Reads config.ALPACA_KEY_ID, which .env loads at import. Tests and the
    probe monkeypatch config, not os.environ, so the credential path is one
    hop fewer and the redaction still catches whatever lands in an error."""
    return (config.ALPACA_KEY_ID or "").strip()


def key_secret() -> str:
    return (config.ALPACA_SECRET_KEY or "").strip()


def credentials_present() -> bool:
    return bool(key_id() and key_secret())


def _redact(text: str) -> str:
    """Scrub credentials out of an API error body before it is returned or
    logged. Alpaca echoes the request in some 4xx payloads, and a key id in a
    log line is a key id in a bug report."""
    if not text:
        return text
    for secret in (key_secret(), key_id()):
        if secret and len(secret) >= 6:
            text = text.replace(secret, "…redacted…")
    return text


def enabled() -> bool:
    """Credentials in .env AND the settings switch. Both default off."""
    from . import settings
    try:
        if not settings.load()["broker"]["enabled"]:
            return False
    except Exception:
        return False
    return credentials_present()


def place_orders_allowed() -> bool:
    """The second switch. Read-only calls (account, contracts, positions) are
    allowed under `enabled` alone; SUBMITTING an order needs this as well."""
    from . import settings
    try:
        if not settings.load()["broker"]["place_orders"]:
            return False
    except Exception:
        return False
    return enabled()


def status() -> dict:
    """What the UI shows: is it wired, is it armed, and what would happen.

    Never echoes a key — only whether one is set and its last-4 mask."""
    kid = key_id()
    from . import settings
    try:
        st = settings.load()["broker"]
    except Exception:
        st = {"enabled": False, "place_orders": False}
    return {
        "paper_only": True,
        "base": PAPER_BASE,
        "credentials": bool(kid),
        "key_mask": ("…" + kid[-4:]) if len(kid) > 4 else "",
        "enabled": bool(st["enabled"]),
        "place_orders": bool(st["place_orders"]),
        "armed": enabled() and place_orders_allowed(),
    }


# --------------------------------------------------------------------- transport

def _http(method: str, path: str, payload: dict | None = None,
          query: dict | None = None) -> tuple[object, str | None]:
    """One request to the paper host. Returns (parsed_body, error).

    Tests replace this; nothing else in the module touches the network."""
    if not path.startswith("/"):
        return (None, "internal: bad path")
    url = PAPER_BASE + path
    if query:
        url += "?" + urllib.parse.urlencode(query)
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("APCA-API-KEY-ID", key_id())
    req.add_header("APCA-API-SECRET-KEY", key_secret())
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as r:
            body = r.read().decode("utf-8", "replace")
            return (json.loads(body) if body.strip() else {}), None
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            raw = e.read().decode("utf-8", "replace")
            try:
                j = json.loads(raw)
                detail = j.get("message") or j.get("error") or raw
            except Exception:
                detail = raw
        except Exception:
            pass
        return (None, _redact(f"HTTP {e.code}: {str(detail).strip()[:300]}"))
    except Exception as e:                       # timeout, DNS, TLS
        return (None, _redact(f"{type(e).__name__}: {e}"))


def _get(path: str, query: dict | None = None):
    return _http("GET", path, query=query)


def _post(path: str, payload: dict):
    return _http("POST", path, payload=payload)


def _delete(path: str):
    return _http("DELETE", path)


# ----------------------------------------------------------------------- account

def account() -> tuple[dict | None, str | None]:
    """The paper account: equity, options_approved_level, trading_blocklist.

    options_approved_level is the one that matters — a long call or put needs
    level 2, and a level-0 account rejects every order this module can build.
    """
    if not enabled():
        return (None, "broker disabled (no credentials, or the settings switch is off)")
    return _get("/v2/account")


def positions() -> tuple[list | None, str | None]:
    if not enabled():
        return (None, "broker disabled")
    body, err = _get("/v2/positions")
    return (body, err) if err is None else (None, err)


# --------------------------------------------------------------------- contracts

def underlying_of(symbol: str) -> str:
    """'^XSP' -> 'XSP'. Alpaca keys options off the bare root; the caret is a
    Yahoo convention and appears in no broker's symbol table."""
    return (symbol or "").lstrip("^").upper()


def osymbol(root: str, expiry: str, right: str, strike: float) -> str:
    """Build the OCC option symbol. `expiry` is YYYY-MM-DD or YYYYMMDD.

    Strikes are 8 digits of strike*1000, so 743.0 -> 00743000. Alpaca accepts
    this form on order placement and on contract lookup.
    """
    raw = (expiry or "").strip()
    if "-" in raw:
        parts = raw.split("-")
        if len(parts) != 3 or len(parts[0]) != 4:
            raise ValueError(f"expiry must be YYMMDD or YYYY-MM-DD, got {expiry!r}")
        raw = parts[0][2:] + parts[1] + parts[2]
    if len(raw) == 8 and raw.startswith(("19", "20")):
        raw = raw[2:]                      # YYYYMMDD in, YYMMDD out
    if len(raw) != 6 or not raw.isdigit():
        raise ValueError(f"expiry must be YYMMDD, YYYYMMDD or YYYY-MM-DD, "
                         f"got {expiry!r}")
    # No "$" and no decimal point: OPRA/Alpaca write the strike as plain
    # strike*1000 digits — "AAPL240119C00100000" for a $100 call.
    return (f"{underlying_of(root)}{raw}{right.upper()}"
            f"{int(round(float(strike) * 1000)):08d}")


def find_contract(root: str, side: str, strike: float,
                  expiry: str) -> tuple[dict | None, str | None]:
    """Resolve the app's (root, CALL/PUT, strike, expiry) to a tradable Alpaca
    contract, or say why there isn't one.

    Lookup rather than blind construction: the root, the expiry format and the
    strike rounding are all things a broker disagrees about, and `tradable` is
    the field that says whether an order would fill at all.
    """
    if not enabled():
        return (None, "broker disabled")
    right = "C" if (side or "").upper().startswith("C") else "P"
    want = osymbol(root, expiry, right, strike)
    body, err = _get("/v2/options/contracts/" + urllib.parse.quote(want, safe=""))
    if err is None and isinstance(body, dict) and body.get("symbol"):
        return (body, None)
    # Fall back to a listing scan: it catches the cases where our symbol
    # construction is wrong (root, expiry convention) and tells us what the
    # broker actually lists for this underlying.
    lst, lerr = _get("/v2/options/contracts",
                     {"underlying_symbols": underlying_of(root), "limit": 100})
    if lerr:
        return (None, lerr)
    d = (expiry or "").replace("-", "")
    for c in (lst or []):
        if not isinstance(c, dict):
            continue
        if c.get("right", "").upper() != right:
            continue
        try:
            same_strike = abs(float(c.get("strike_price")) - float(strike)) < 0.01
        except (TypeError, ValueError):
            continue
        if same_strike and d and d in (c.get("expiration_date") or "").replace("-", ""):
            return (c, None)
    return (None, err or f"no {right} {strike} {expiry} contract listed for {underlying_of(root)}")


def settle_warning(contract: dict | None) -> str:
    """The AM/PM question, stated rather than guessed.

    The app forecasts the 16:00 ET CLOSE. Cboe lists both AM-settled and
    PM-settled index expirations, and a contract that settles against the 09:30
    reference grades the position against a number the model never predicted —
    a win or a loss the simulation cannot explain.

    The contracts endpoint carries no settlement field, so there is nothing here
    to read the answer off. Rather than invent one from the root name, this
    says plainly that it is unresolved, and holding to expiry is what it warns
    about. Exiting at the take-profit or stop levels never touches it.
    """
    if not contract:
        return ""
    return ("settlement series unverified — the contracts API does not report "
            "AM vs PM. Exiting at the TP/stop levels avoids it; holding to "
            "expiry grades against whatever reference the series uses, which "
            "may not be the 16:00 close this model predicted")


# ----------------------------------------------------------------------- orders

def submit_limit(side: str, root: str, strike: float, expiry: str,
                 qty: int, limit_price: float) -> tuple[dict | None, str | None]:
    """Work a limit order for one option contract on the paper account.

    Constraints that are Alpaca's, not ours, and will 422 if broken: qty is a
    whole number of contracts; time_in_force is day or gtc only; extended_hours
    must be false or omitted; notional must NOT be set. Refuses to send unless
    broker.place_orders is on — the read path and the write path are switched
    separately on purpose.
    """
    if not place_orders_allowed():
        return (None, "order placement is off (settings: broker.place_orders)")
    try:
        q = int(qty)
        px = round(float(limit_price), 2)
    except (TypeError, ValueError):
        return (None, "qty and limit_price must be numbers")
    if q < 1:
        return (None, "qty must be at least 1 contract")
    if px <= 0:
        return (None, "limit price must be positive")
    try:
        sym = osymbol(root, expiry,
                      "C" if side.upper().startswith("C") else "P", strike)
    except ValueError as e:
        return (None, str(e))
    payload = {
        "symbol": sym,
        "qty": str(q),
        "side": "buy" if side.upper().startswith("C") else "sell",
        "type": "limit",
        "limit_price": f"{px:.2f}",
        "time_in_force": "day",
    }
    body, err = _post("/v2/orders", payload)
    if err:
        return (None, err)
    return (body, None)


def close_position(osym: str) -> tuple[dict | None, str | None]:
    """Flatten a position at market. Alpaca's own close endpoint, so the exit
    is a real close rather than a paired order we have to reconcile."""
    if not place_orders_allowed():
        return (None, "order placement is off (settings: broker.place_orders)")
    if not osym:
        return (None, "no contract symbol")
    body, err = _delete("/v2/positions/" + urllib.parse.quote(osym, safe=""))
    if err:
        return (None, err)
    return (body, None)


def order_state(order_id: str) -> tuple[dict | None, str | None]:
    if not enabled():
        return (None, "broker disabled")
    if not order_id:
        return (None, "no order id")
    return _get("/v2/orders/" + urllib.parse.quote(order_id, safe=""))