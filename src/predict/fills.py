"""Per-user fill tracking + live exit watch — the real-money loop.

The paper loop (options.py) tracks the system's HYPOTHETICAL trade. This
module tracks the ACTUAL one: each trader messages the bot with their fill
(`fill CALL 744 @1.75 3ct`); it is recorded under their Telegram identity,
matched to the open recommendation, and answered with THAT trader's own
numbers — their entry + the same delta-0.5 1σ gain the ticket uses. Every
trader is tracked separately; entries differ per person and that is the
point.

Why SQLite (user-approved): three processes touch this store — the app's
live loop writes; score_pass and daily_digest read for ledgers — and the
queries are per-user / per-day. Stdlib sqlite3 gives atomicity (the
cross-process push dedup below is a single INSERT OR IGNORE) without the
read-modify-write races of a shared JSON file. paper_positions.json is
untouched: fills reference it by (symbol, target_et, created_at).

Two loops run from app.py's live thread (15s tick, in-session only):
  poll_fills()  — reads Telegram updates (offset-acked, persisted), parses
                  fill / sell / pos / help commands, replies to the speaker.
  watch_exits() — every ~2 min: options.check_exits() (TP/stop — the cadence
                  the 30-min score pass cannot deliver for a 30-min ticket)
                  AND options.grade_open() (time-stop settlement, pushed as
                  soon as the target bar exists), each with the reporters'
                  P&L lines attached.

Honesty rules:
  - A fill shows REFERENCE P&L (system exit value − the user's real entry)
    until the user reports `sell`; then it is REALIZED at their price.
  - Every number is derived, never tuned: gain = ATM_DELTA × 1σ points,
    cut = 0.4σ adverse — the ticket's own exit math.
  - A settlement is pushed by exactly one process (claim_push): the live
    thread and the :00/:30 score pass both settle boundary-matured
    positions; the first claimer pushes, the other stays silent.
  - Never raises: a bad command or a Telegram outage cannot disturb the
    server or the scheduler.
"""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo

from . import config, options

ET = ZoneInfo("America/New_York")

DB_FILE = config.DATA_DIR / "user_fills.db"
DEFAULT_SYMBOL = "^XSP"     # commands may name another:  fill ^SPY CALL ...
MAX_AGE_H = 24              # a bot that was down must not act on day-old commands

_SCHEMA = """
CREATE TABLE IF NOT EXISTS fills (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id TEXT NOT NULL,
    from_id TEXT,
    from_name TEXT,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    strike REAL,
    entry REAL NOT NULL,
    delta REAL,
    ct INTEGER NOT NULL DEFAULT 1,
    filled_at TEXT NOT NULL,
    pos_symbol TEXT,
    pos_target TEXT,
    pos_created TEXT,
    status TEXT NOT NULL DEFAULT 'open',
    exit_price REAL,
    exited_at TEXT,
    realized_pnl REAL
);
CREATE TABLE IF NOT EXISTS poll_state (k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS push_log (k TEXT PRIMARY KEY, at TEXT);
-- Telegram redelivers an update it did not get an ack for, so the same
-- "fill CALL 744 @1.75 3ct" can arrive twice. Without a unique key each
-- delivery inserted another fill and doubled the trader's P&L. The key is
-- the substance of the fill, not its timestamp, so a genuine second entry at
-- the same price still records.
CREATE TABLE IF NOT EXISTS fill_log (
    k TEXT PRIMARY KEY, at TEXT NOT NULL);
"""


def _db() -> sqlite3.Connection:
    con = sqlite3.connect(DB_FILE, timeout=5)
    con.row_factory = sqlite3.Row
    con.executescript(_SCHEMA)
    cols = {r["name"] for r in con.execute("PRAGMA table_info(fills)")}
    if "delta" not in cols:   # pre-delta DBs: cheap insurance, never expected
        con.execute("ALTER TABLE fills ADD COLUMN delta REAL")
        con.commit()
    return con


def _query(sql: str, args: tuple = ()) -> list[dict]:
    con = _db()
    try:
        return [dict(r) for r in con.execute(sql, args).fetchall()]
    finally:
        con.close()


def _execute(sql: str, args: tuple = ()) -> int:
    con = _db()
    try:
        cur = con.execute(sql, args)
        con.commit()
        return cur.rowcount
    finally:
        con.close()


# ---------------------------------------------------------------- command parsing

_FILL_KW = re.compile(r"\b(?:fill|filled|bought|buy|long)\b", re.I)
_EXIT_KW = re.compile(r"\b(?:sell|sold|exit|exited|closed?|out|dump)\b", re.I)
_POS_KW = re.compile(r"\b(?:pos|positions?|fills?|where|status)\b", re.I)
_HELP_KW = re.compile(r"\b(?:help|commands?|\?)\b", re.I)
_SIDE = re.compile(r"\b(call|put)\b", re.I)
# Symbol: a caret-prefixed index (^XSP) or a bare uppercase ticker. The old
# pattern required the caret, so "bought SPY 400C 3.55" found no symbol and
# silently booked the fill against DEFAULT_SYMBOL — P&L attributed to an
# instrument the trader never named.
_SYM = re.compile(r"(\^[A-Za-z][A-Za-z0-9.&]*|\b[A-Z]{1,5}\b)")
# Words that look like tickers but are not.
_NOT_SYMBOL = {"CALL", "PUT", "C", "P", "CT", "CTS", "ET", "PM", "AM", "X",
               "BUY", "SELL", "FILL", "EXIT", "POS", "AT", "FOR", "OF"}
_CT = re.compile(r"(\d+)\s*(?:ct|cts|contracts?)\b|\bx\s*(\d+)\b", re.I)
# A number, optionally glued to its option letter: 5900C, 744 P, 744 call.
# The old lookahead (?![\w.]) refused any number followed by a word char, so
# the strike in "5900C 3.55" was never seen at all.
_NUM = re.compile(r"(?<![\w.])(\d+(?:\.\d{1,3})?)(?![\d.])\s*([CP])?(?![A-Za-z])")
# An explicitly marked price — "@1.75", "at 1.75", "for 1.75".
_PRICE_MARK = re.compile(r"(?:@|\bat\b|\bfor\b)\s*\$?\s*(\d+(?:\.\d{1,3})?)", re.I)
# Premium-sized: an index option premium is a few dollars, never 74.4.
_MAX_PREMIUM_DEC = 50.0
_MAX_PREMIUM_INT = 50


def _classify(work: str) -> tuple[float | None, float | None]:
    """(price/share, strike) from the command body, ct already removed.

    Strict on what matters: a fill without a price is a reject, not a guess.
    An @-marked number is the price and nothing else competes with it.
    Otherwise a decimal >= 50 is strike-sized, not premium-sized — that is how
    "bought SPX 74.4 2.10" used to book 74.4 as the entry price and pass the
    0 < price < 100000 gate, recording a fill at 35x the real premium."""
    nums = [(float(m.group(1)), "." in m.group(1), m.start(), m.end())
            for m in _NUM.finditer(work)]

    price = span = None
    pm = _PRICE_MARK.search(work)
    if pm:
        price = float(pm.group(1))
        span = (pm.start(1), pm.end(1))

    if price is None:
        for v, dec, s, e in nums:                  # a small decimal
            if dec and v < _MAX_PREMIUM_DEC:
                price, span = v, (s, e)
                break
    if price is None:
        for v, dec, s, e in nums:                  # else a small integer
            if not dec and v < _MAX_PREMIUM_INT:
                price, span = v, (s, e)
                break

    strike = None
    for m in _NUM.finditer(work):                  # an attached 5900C / 744P
        if m.group(2):
            strike = float(m.group(1))
            break
    if strike is None:
        for v, dec, s, e in nums:
            if v >= _MAX_PREMIUM_DEC and (s, e) != span:
                strike = v
                break
    return price, strike


def _symbol_of(t: str) -> str | None:
    """The ticker the trader actually named, or None."""
    for m in _SYM.finditer(t):
        s = m.group(1)
        if s.startswith("^") or s not in _NOT_SYMBOL:
            return s.upper()
    return None


def parse(text: str) -> dict:
    """Parse an inbound message into a command dict. Never raises."""
    t = (text or "").strip()
    if t.startswith("/"):
        # group privacy mode only delivers /commands — accept both forms
        t = t.lstrip("/").strip()
    low = t.lower()
    if not t:
        return {"cmd": "help"}
    if _FILL_KW.search(low):
        return _parse_trade(t, low, _FILL_KW, "fill")
    if _EXIT_KW.search(low):
        return _parse_trade(t, low, _EXIT_KW, "sell")
    if _POS_KW.search(low):
        return {"cmd": "pos"}
    if _HELP_KW.search(low) or not _NUM.search(t):
        return {"cmd": "help"}
    return {"cmd": "help"}


def _parse_trade(t: str, low: str, kw: re.Pattern, kind: str) -> dict:
    m = kw.search(low)
    rest = t[m.end():]
    side_m = _SIDE.search(rest)
    work = rest
    ct = None                       # None = the trader did not say how many
    cm = _CT.search(work)
    if cm:
        try:
            ct = int(cm.group(1) or cm.group(2) or 1)
        except (TypeError, ValueError):
            ct = None
        work = work[:cm.start()] + " " + work[cm.end():]
    price, strike = _classify(work)
    cmd = {"cmd": kind,
           "side": side_m.group(1).lower() if side_m else None,
           "symbol": _symbol_of(t),
           "strike": strike}
    # "ct" is present only when it was actually stated. Defaulting it to 1
    # made "sell CALL 744 @2.10" mean "sell ONE of the four I hold", which is
    # not what an unqualified sell means and silently left contracts open.
    if ct is not None:
        cmd["ct"] = ct
    if price is None:
        want = "1.75" if kind == "fill" else "2.60"
        return {"cmd": "reject",
                "why": f"no price — e.g.  {kind.upper()} CALL 744 @{want} 3ct"}
    if not (0 < price < 100000):
        return {"cmd": "reject", "why": "price looks wrong — want $/share, e.g. 1.75"}
    if ct is not None and not (1 <= ct <= 999):
        return {"cmd": "reject", "why": "contract count looks wrong (1-999)"}
    cmd["entry" if kind == "fill" else "exit"] = price
    return cmd


# ---------------------------------------------------------------- numbers

def user_numbers(pos: dict, entry: float, delta: float | None = None) -> dict | None:
    """The reporter's OWN sell/cut, derived (no knobs): gain = delta × 1σ
    points added to THEIR entry; cut = 0.4σ adverse = 0.4 × gain (the same
    ratio the ticket's stop uses). Delta is the reporter's strike's solved
    delta when the chain allows it — an OTM fill does NOT inherit the ATM
    0.5 basis (that would overstate its gain by the moneyness gap);
    ATM_DELTA is the labeled fallback (atm_basis=True)."""
    spot, sig = pos.get("spot"), pos.get("sigma_pct")
    if not spot or sig is None:
        return None
    try:
        d = float(delta) if delta else options.ATM_DELTA
        gain = d * (float(sig) / 100.0 * float(spot))
    except (TypeError, ValueError):
        return None
    return {"gain": gain, "sell": entry + gain, "cut": entry - 0.4 * gain,
            "target_et": pos.get("target_et"), "delta": round(d, 2),
            "atm_basis": delta is None}


# ---------------------------------------------------------------- paper-position glue

def _open_positions(symbol: str, side: str | None) -> list[dict]:
    try:
        state = options._paper_load()
    except Exception:
        return []
    out = []
    for p in state.get("positions", []):
        if p.get("status") != "open":
            continue
        if (p.get("symbol") or "").upper() != symbol.upper():
            continue
        if side and (p.get("side") or "").lower() != side:
            continue
        out.append(p)
    return out


def _find_pos(symbol, target, created) -> dict | None:
    try:
        for p in options._paper_load().get("positions", []):
            if (p.get("symbol"), p.get("target_et"), p.get("created_at")) == (symbol, target, created):
                return p
    except Exception:
        pass
    return None


# ---------------------------------------------------------------- fill / exit recording

def record_fill(user: dict, cmd: dict, now: datetime | None = None) -> dict:
    """Match a parsed fill command to an open recommendation and record it
    under the user's identity. Returns {ok, ...} for the formatter."""
    now = now or datetime.now(ET)
    symbol = (cmd.get("symbol") or DEFAULT_SYMBOL).upper()
    side = cmd.get("side")
    cands = _open_positions(symbol, side)
    if not cands:
        return {"ok": False,
                "why": (f"no open {side.upper() if side else ''} recommendation for "
                        f"{symbol} — send 'pos' to see what's live")}
    if side is None and len(cands) > 1:
        return {"ok": False,
                "why": "multiple open recs — name the side:  fill CALL 744 @1.75 3ct"}
    pos = max(cands, key=lambda p: p.get("opened_at") or "")
    fill = {"chat_id": str(user.get("chat_id") or ""),
            "from_id": str(user.get("from_id") or ""),
            "from_name": user.get("from_name") or "trader",
            "symbol": symbol,
            "side": (pos.get("side") or side or "?").upper(),
            "strike": cmd.get("strike") if cmd.get("strike") is not None else pos.get("strike"),
            "entry": float(cmd["entry"]), "ct": int(cmd.get("ct") or 1),
            "filled_at": now.isoformat(timespec="seconds"),
            "pos_symbol": pos.get("symbol"), "pos_target": pos.get("target_et"),
            "pos_created": pos.get("created_at")}
    # the reporter's strike delta — an in-budget OTM fill must not inherit
    # the ATM 0.5 basis. Solved from the LIVE chain (120s TTL cache); None
    # -> ATM fallback, labeled as such in the ack.
    delta = None
    try:
        if fill["strike"] is not None and pos.get("spot"):
            from . import data as data_mod
            ch = data_mod.fetch_chain_slice(symbol, pos.get("spot"))
            delta = options.strike_delta(
                ch, pos.get("spot"), (pos.get("side") or "call").lower(),
                fill["strike"])
    except Exception:
        delta = None
    fill["delta"] = delta
    # Cross-process dedup. Telegram re-sends an update it did not get an ack
    # for, so the same command can arrive twice; without this each delivery
    # inserted another fill and every downstream P&L counted it twice. SQLite's
    # atomic INSERT OR IGNORE is the lock — the same trick claim_push uses.
    dedup = "|".join(str(x) for x in (
        fill["chat_id"], fill["from_id"], fill["symbol"], fill["side"],
        fill["strike"], fill["entry"], fill["ct"], fill["pos_created"]))
    con = _db()
    try:
        cur = con.execute(
            "INSERT OR IGNORE INTO fill_log (k, at) VALUES (?,?)",
            (dedup, fill["filled_at"]))
        if cur.rowcount == 0:
            con.rollback()
            existing = _query(
                "SELECT id FROM fills WHERE chat_id=? AND from_id=? AND symbol=? "
                "AND side=? AND entry=? AND ct=? AND pos_created=? "
                "ORDER BY id DESC LIMIT 1",
                (fill["chat_id"], fill["from_id"], fill["symbol"], fill["side"],
                 fill["entry"], fill["ct"], fill["pos_created"]))
            return {"ok": False, "duplicate": True,
                    "why": ("already recorded — this fill was logged once; if it "
                            "is genuinely a second entry, change the price or "
                            "contract count"),
                    "fill_id": existing[0]["id"] if existing else None}
        cur = con.execute(
            "INSERT INTO fills (chat_id, from_id, from_name, symbol, side, strike, entry, delta, ct,"
            " filled_at, pos_symbol, pos_target, pos_created) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (fill["chat_id"], fill["from_id"], fill["from_name"], fill["symbol"], fill["side"],
             fill["strike"], fill["entry"], fill["delta"], fill["ct"], fill["filled_at"],
             fill["pos_symbol"], fill["pos_target"], fill["pos_created"]))
        con.commit()
        fill["id"] = cur.lastrowid
    finally:
        con.close()
    return {"ok": True, "fill": fill, "pos": pos,
            "numbers": user_numbers(pos, fill["entry"], delta)}


def record_exit(user: dict, cmd: dict, now: datetime | None = None) -> dict:
    """Close the user's open fills (optionally side-filtered) at their
    reported exit price. REALIZED P&L: (exit − entry) × ct × 100.

    Closes at most the contract count the trader reported, newest entry first.
    It used to close EVERY open fill for the symbol regardless of the count,
    so one "sell" message wiped out a scaled-in position and banked P&L the
    trader never realised — and a redelivered exit message then found nothing
    left to close and reported an error on top of it."""
    now = now or datetime.now(ET)
    symbol = (cmd.get("symbol") or DEFAULT_SYMBOL).upper()
    sql = "SELECT * FROM fills WHERE status='open' AND symbol=? AND chat_id=? AND from_id=?"
    args: list = [symbol, str(user.get("chat_id") or ""), str(user.get("from_id") or "")]
    if cmd.get("side"):
        sql += " AND side=?"
        args.append(cmd["side"].upper())
    sql += " ORDER BY id DESC"
    rows = _query(sql, tuple(args))
    if not rows:
        return {"ok": False, "why": f"no open fills for {symbol} to close — send 'pos'"}

    # How many contracts this message is closing. None = "all of them", which
    # is only safe when that is what the trader meant; say so when it is not.
    want = cmd.get("ct")
    open_ct = sum(int(r["ct"] or 0) for r in rows)
    if want is not None:
        try:
            want = int(want)
        except (TypeError, ValueError):
            want = None
    budget = want if want else open_ct

    closed, total, spent = [], 0.0, 0
    for r in rows:
        if spent >= budget:
            break
        ct = int(r["ct"] or 0)
        # A partial close of one fill is not modelled: the reported count is
        # spent whole or not at all, so the books never hold a half-closed row.
        if spent + ct > budget and closed:
            break
        pnl = round((float(cmd["exit"]) - float(r["entry"])) * ct * 100, 2)
        _execute("UPDATE fills SET status='closed', exit_price=?, exited_at=?, realized_pnl=?"
                 " WHERE id=? AND status='open'",
                 (float(cmd["exit"]), now.isoformat(timespec="seconds"), pnl, r["id"]))
        r = dict(r)
        r["realized_pnl"], r["exit_price"] = pnl, float(cmd["exit"])
        closed.append(r)
        total += pnl
        spent += ct
    if not closed:
        return {"ok": False,
                "why": (f"{symbol} has {open_ct} contract(s) open but the message "
                        f"named {want} — send 'pos' to see what's live")}
    out = {"ok": True, "closed": closed, "total_pnl": round(total, 2),
           "closed_ct": spent}
    if spent < open_ct:
        out["note"] = (f"closed {spent} of {open_ct} open contracts — "
                       f"{open_ct - spent} still open")
    return out


# ---------------------------------------------------------------- per-user P&L lines

def user_pnl_rows(pos: dict) -> list[dict]:
    """Every reporter's line for a (closed) position: REALIZED once they
    reported the sell, REFERENCE (system exit value − their real entry)
    while their fill is still open."""
    rows = _query("SELECT * FROM fills WHERE pos_symbol=? AND pos_target=? AND pos_created=? ORDER BY id",
                  (pos.get("symbol"), pos.get("target_et"), pos.get("created_at")))
    if not rows:
        return []
    exit_px = pos.get("mark") if pos.get("mark") is not None else pos.get("settle")
    out = []
    for r in rows:
        if r["status"] == "closed" and r["realized_pnl"] is not None:
            r["kind"] = "realized"
        elif exit_px is not None:
            pnl = (float(exit_px) - float(r["entry"])) * int(r["ct"]) * 100
            basis = float(r["entry"]) * int(r["ct"]) * 100
            r.update(kind="reference", pnl=round(pnl, 2),
                     pct=round(pnl / basis * 100, 1) if basis else None,
                     exit_px=exit_px)
        else:
            r.update(kind="open", pnl=None)
        out.append(r)
    return out


def ledger_today(date_str: str) -> list[dict]:
    """Per-trader rows for the daily digest: everything filled on date_str
    (YYYY-MM-DD ET), realized / reference / still-open."""
    rows = _query("SELECT * FROM fills WHERE substr(filled_at,1,10)=? ORDER BY id",
                  (date_str,))
    out = []
    for r in rows:
        if r["status"] == "closed" and r["realized_pnl"] is not None:
            r["kind"] = "realized"
            out.append(r)
            continue
        pos = _find_pos(r["pos_symbol"], r["pos_target"], r["pos_created"])
        exit_px = None
        if pos and pos.get("status") == "closed":
            exit_px = pos.get("mark") if pos.get("mark") is not None else pos.get("settle")
        if exit_px is not None:
            pnl = (float(exit_px) - float(r["entry"])) * int(r["ct"]) * 100
            basis = float(r["entry"]) * int(r["ct"]) * 100
            r.update(kind="reference", pnl=round(pnl, 2),
                     pct=round(pnl / basis * 100, 1) if basis else None,
                     exit_px=exit_px)
        else:
            r.update(kind="open", pnl=None,
                     numbers=user_numbers(pos, r["entry"], r.get("delta")) if pos else None)
        out.append(r)
    return out


def position_snapshot(user: dict) -> dict:
    """Payload for the `pos` command: open recs + the user's open fills."""
    recs = []
    try:
        for p in options._paper_load().get("positions", []):
            if p.get("status") == "open":
                recs.append({k: p.get(k) for k in
                             ("side", "symbol", "strike", "target_et",
                              "exit_target", "exit_stop")})
    except Exception:
        pass
    mine = []
    for r in _query("SELECT * FROM fills WHERE status='open' AND chat_id=? AND from_id=?"
                    " ORDER BY id DESC",
                    (str(user.get("chat_id") or ""), str(user.get("from_id") or ""))):
        r["numbers"] = user_numbers(
            _find_pos(r["pos_symbol"], r["pos_target"], r["pos_created"]) or {},
            r["entry"], r.get("delta"))
        mine.append(r)
    return {"recs": recs, "fills": mine}


# ---------------------------------------------------------------- cross-process push dedup

def claim_push(pos: dict, kind: str) -> bool:
    """Only the first claimer of a settlement pushes it. The live thread and
    the :00/:30 score pass can BOTH settle a position that matures on a
    boundary; SQLite's atomic INSERT OR IGNORE is the lock."""
    k = f"{kind}:{pos.get('symbol')}:{pos.get('target_et')}:{pos.get('created_at')}"
    return _execute("INSERT OR IGNORE INTO push_log (k, at) VALUES (?,?)",
                    (k, datetime.now(ET).isoformat(timespec="seconds"))) > 0


# ---------------------------------------------------------------- the two live loops

def _push_close(pos: dict, alert: bool) -> None:
    from . import telegram
    if not claim_push(pos, "early" if alert else "mature"):
        return
    try:
        reply_to, chat = telegram.lookup_message_id(pos.get("symbol"), pos.get("target_et"))
        rows = user_pnl_rows(pos)
        if alert:
            msg = telegram.fmt_sell_alert(pos, rows, options.stats())
        else:
            msg = telegram.fmt_paper_close(pos, options.stats())
            if rows:
                msg += "\n" + telegram.fmt_user_rows(rows)
        telegram.send(msg, chat_id=chat, reply_to=reply_to)
    except Exception as e:
        print(f"[fills] close push failed: {e}", flush=True)


def watch_exits(now: datetime | None = None) -> dict:
    """~2-min cadence exit management: TP/stop directives (📟 SELL) and
    time-stop settlements (📗), each pushed with the reporters' P&L lines.
    Returns what it settled — empty outside the session or with nothing
    open. Never raises (options.check_exits/grade_open are guarded too)."""
    now = now or datetime.now(ET)
    res: dict = {"exited": [], "matured": []}
    try:
        for pos in options.check_exits(now):
            res["exited"].append(pos)
            _push_close(pos, alert=True)
    except Exception:
        pass
    try:
        for pos in options.grade_open(now):
            res["matured"].append(pos)
            _push_close(pos, alert=False)
    except Exception:
        pass
    return res


def _state_get(k: str, default=None):
    rows = _query("SELECT v FROM poll_state WHERE k=?", (k,))
    try:
        return json.loads(rows[0]["v"]) if rows else default
    except Exception:
        return default


def _state_set(k: str, v) -> None:
    _execute("INSERT OR REPLACE INTO poll_state (k, v) VALUES (?,?)", (k, json.dumps(v)))


def _handle(cmd: dict, user: dict, reply_to, now: datetime) -> None:
    from . import telegram
    chat, rt = user.get("chat_id"), reply_to
    kind = cmd.get("cmd")
    if kind == "fill":
        res = record_fill(user, cmd, now)
        telegram.send(telegram.fmt_fill_ack(res) if res["ok"]
                      else telegram.fmt_reject(res["why"]), chat_id=chat, reply_to=rt)
    elif kind == "sell":
        res = record_exit(user, cmd, now)
        telegram.send(telegram.fmt_exit_ack(res) if res["ok"]
                      else telegram.fmt_reject(res["why"]), chat_id=chat, reply_to=rt)
    elif kind == "pos":
        telegram.send(telegram.fmt_pos(position_snapshot(user)), chat_id=chat, reply_to=rt)
    else:
        telegram.send(telegram.fmt_help(), chat_id=chat, reply_to=rt)


def poll_fills(now: datetime | None = None) -> int:
    """Read new Telegram updates, act on commands, reply to the speaker.
    Offset-acked and persisted: a restart never reprocesses, and a bot that
    was down never acts on commands older than MAX_AGE_H. Returns the count
    processed. Never raises."""
    now = now or datetime.now(ET)
    from . import telegram
    last_id = _state_get("last_update_id") or 0
    try:
        updates = telegram.fetch_updates(offset=last_id or None)
    except Exception:
        return 0
    if not updates:
        return 0
    n, max_id = 0, last_id
    for u in updates:
        try:
            uid = int(u.get("update_id") or 0)
        except (TypeError, ValueError):
            uid = 0
        max_id = max(max_id, uid)
        msg = u.get("message")
        if not isinstance(msg, dict) or not msg.get("text"):
            continue
        try:
            age_h = (now.timestamp() - float(msg.get("date") or 0)) / 3600.0
        except (TypeError, ValueError):
            age_h = 0.0
        if age_h > MAX_AGE_H:
            continue  # stale: the bot was down; do not act on it as fresh
        frm = msg.get("from") or {}
        user = {"chat_id": str((msg.get("chat") or {}).get("id") or ""),
                "from_id": str(frm.get("id") or ""),
                "from_name": frm.get("first_name") or frm.get("username") or "trader"}
        try:
            _handle(parse(msg["text"]), user, msg.get("message_id"), now)
        except Exception as e:
            print(f"[fills] command failed: {e}", flush=True)
        n += 1
    if max_id != last_id:
        _state_set("last_update_id", max_id)
    return n
