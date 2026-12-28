"""Storage — spec §6's states and §8's log. Spec §8.

Two jobs, and they are one because they must agree:

  * the day's STATE (spec §6): PRE_OPEN -> WAIT -> IN_TRADE -> CLOSED, plus
    WAIT -> NO_TRADE when the entry window closes unfilled. §6 is explicit that
    this is saved to disk: "so a restart cannot create a second trade". A state
    kept only in memory means a container restart at 10:06 enters twice, and
    spec §5's max_trades_per_day is then enforced by a number that reset.
  * the LOG (spec §8): one row per day for the trade, and one row per skip.

Why SQLite and not the JSON the rest of the repo uses: the app's live thread
and the scheduler both touch this, and the read-modify-write on "have I already
traded today" has to be atomic. sqlite3 gives that from a single
INSERT ... WHERE NOT EXISTS without a lock file. fills.py set the precedent for
exactly this reason.

The skip rows are the part that earns its keep. §5 says a skipped trigger is
logged with its reason and does NOT consume the day — so without a log there is
no way to tell a bot that skipped nine times from one that never looked.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime

# NOTE the two dots: `signalbot.config` is the spec's own threshold config, so
# the app's paths come from the parent package.
from .. import config

DB_FILE = config.DATA_DIR / "signalbot.db"

# Spec §6. NO_TRADE and CLOSED are both terminal for the day: nothing re-opens
# a finished day, because the levels are the opening range and it will not
# come back.
PRE_OPEN = "PRE_OPEN"
WAIT = "WAIT"
IN_TRADE = "IN_TRADE"
CLOSED = "CLOSED"
NO_TRADE = "NO_TRADE"
TERMINAL = (CLOSED, NO_TRADE)

# Spec §8, verbatim column order. `id` and `opened_at` are additions: §8 names
# no primary key, and a log with no insertion order cannot be replayed in the
# order things happened.
COLUMNS = ("date", "level_mode", "put_level", "call_level", "side", "strike",
           "trigger_time", "entry_ask", "entry_bid", "exit_time", "exit_bid",
           "exit_ask", "exit_reason", "pnl_usd", "pnl_pct", "skipped_reason")

# §8 names the columns but not their types. Levels, strikes, premiums and the
# two P/L figures are REAL; the rest are TEXT. Declaring the numbers TEXT would
# read back as '737.0', and this table is the one you would aggregate over — a
# log that sums to a TypeError is not a log. Half-filled rows still say NULL
# where a number was never reached.
_REAL_COLS = ("put_level", "call_level", "strike", "entry_ask", "entry_bid",
              "exit_bid", "exit_ask", "pnl_usd", "pnl_pct")
_TEXT_COLS = tuple(c for c in COLUMNS if c not in _REAL_COLS)


def _col_types() -> str:
    return ", ".join(
        f"{c} {'REAL' if c in _REAL_COLS else 'TEXT'}" for c in COLUMNS)


_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    {_col_types()},
    opened_at TEXT
);
-- One row per day. The unique key is what makes a restart safe: the second
-- process to try the same day gets an IntegrityError rather than a second row.
CREATE UNIQUE INDEX IF NOT EXISTS trades_one_per_day ON trades(date);
CREATE TABLE IF NOT EXISTS day_state (
    date TEXT PRIMARY KEY,
    state TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    detail TEXT
);
-- Which of the day's messages have already gone out. The scheduler ticks on a
-- minute and a message fires on a minute, so without this a slow tick spanning
-- two checks — or a restart at 10:01:30 — sends PLAN twice.
--
-- `slot` is what makes UPDATE work: PLAN, SUMMARY and the alerts fire once a
-- day, but UPDATE fires eight times, so keying on (date, kind) alone would send
-- one UPDATE and then refuse the other seven for the rest of the day. The slot
-- is the minute the message belongs to, empty for the once-a-day messages.
CREATE TABLE IF NOT EXISTS sent_log (
    date TEXT NOT NULL,
    kind TEXT NOT NULL,
    slot TEXT NOT NULL DEFAULT '',
    at TEXT NOT NULL,
    PRIMARY KEY (date, kind, slot)
);
CREATE TABLE IF NOT EXISTS skips (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    at TEXT NOT NULL,
    reason TEXT NOT NULL,
    side TEXT,
    price REAL,
    UNIQUE(date, at, reason)
);
"""


def _db() -> sqlite3.Connection:
    DB_FILE.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_FILE, timeout=5)
    con.row_factory = sqlite3.Row
    con.executescript(_SCHEMA)
    return con


class DayExists(Exception):
    """The day already has a row. Raised rather than swallowed: the caller
    asked to open a trade and must not be told it opened."""


def state_for(date: str, con=None) -> dict | None:
    """The day's saved state, or None when nothing has been written yet."""
    own = con is None
    con = con or _db()
    try:
        r = con.execute("SELECT * FROM day_state WHERE date=?", (date,)).fetchone()
        return dict(r) if r else None
    finally:
        if own:
            con.close()


def set_state(date: str, state: str, now, detail: str | None = None) -> None:
    """Write the day's state. Idempotent: the same state twice is not an error,
    because the scheduler may re-check a boundary it already acted on."""
    if state not in (PRE_OPEN, WAIT, IN_TRADE, CLOSED, NO_TRADE):
        raise ValueError(f"unknown state {state!r}")
    con = _db()
    try:
        con.execute(
            "INSERT INTO day_state(date, state, updated_at, detail) VALUES(?,?,?,?) "
            "ON CONFLICT(date) DO UPDATE SET state=excluded.state, "
            "updated_at=excluded.updated_at, detail=excluded.detail",
            (date, state, _iso(now), detail))
        con.commit()
    finally:
        con.close()


def open_day(date: str, cfg, levels: dict, now) -> dict:
    """Create today's row. Raises DayExists if it is already there — which is
    the restart case, and the whole point of the unique index."""
    row = {
        "date": date,
        "level_mode": cfg.level_mode,
        "put_level": levels.get("put"),
        "call_level": levels.get("call"),
        "opened_at": _iso(now),
    }
    con = _db()
    try:
        con.execute(
            "INSERT INTO trades(date, level_mode, put_level, call_level, side, "
            "strike, trigger_time, entry_ask, entry_bid, exit_time, exit_bid, "
            "exit_ask, exit_reason, pnl_usd, pnl_pct, skipped_reason, opened_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,NULL,?)",
            (date, row["level_mode"], row["put_level"], row["call_level"],
             None, None, None, None, None, None, None, None, None, None, None,
             row["opened_at"]))
        con.commit()
        return row
    except sqlite3.IntegrityError as exc:
        raise DayExists(f"{date} already has a trade row") from exc
    finally:
        con.close()


def record_entry(date: str, side: str, strike, trigger_at, ask, bid,
                 now) -> None:
    """Fill in the entry half of today's row. Only legal once, and only from
    WAIT or IN_TRADE — the state is written by the caller in the same tick."""
    con = _db()
    try:
        cur = con.execute(
            "UPDATE trades SET side=?, strike=?, trigger_time=?, entry_ask=?, "
            "entry_bid=? WHERE date=? AND side IS NULL",
            (side, strike, _iso(trigger_at), ask, bid, date))
        if cur.rowcount != 1:
            raise DayExists(f"{date} already has an entry")
        con.commit()
    finally:
        con.close()


def record_exit(date: str, exit_at, bid, ask, reason, pnl_usd, pnl_pct) -> None:
    con = _db()
    try:
        cur = con.execute(
            "UPDATE trades SET exit_time=?, exit_bid=?, exit_ask=?, "
            "exit_reason=?, pnl_usd=?, pnl_pct=? WHERE date=? AND side IS NOT NULL",
            (_iso(exit_at), bid, ask, reason, pnl_usd, pnl_pct, date))
        if cur.rowcount != 1:
            raise ValueError(f"{date}: no entry to close")
        con.commit()
    finally:
        con.close()


def log_skip(date: str, at, reason: str, side=None, price=None) -> None:
    """§5: a skipped trigger is logged with its reason. Unique on
    (date, at, reason) so a scheduler that re-checks the same candle does not
    write the same skip five times."""
    con = _db()
    try:
        con.execute("INSERT OR IGNORE INTO skips(date, at, reason, side, price) "
                    "VALUES(?,?,?,?,?)",
                    (date, _iso(at), reason, side, price))
        con.commit()
    finally:
        con.close()


def was_sent(date: str, kind: str) -> bool:
    """Has this message already gone out today? A PRIMARY KEY on (date, kind)
    means the second claim of the same message loses, which is what stops a tick
    that straddles 10:01:59 and 10:02:00 from sending PLAN twice."""
    con = _db()
    try:
        return con.execute("SELECT 1 FROM sent_log WHERE date=? AND kind=?",
                           (date, kind)).fetchone() is not None
    finally:
        con.close()


def mark_sent(date: str, kind: str, now, slot: str = "") -> bool:
    """Claim the message. Returns True for the caller that won the claim — only
    that caller should send.

    `slot` distinguishes the eight UPDATEs of a day from each other; the
    once-a-day messages leave it empty.
    """
    con = _db()
    try:
        cur = con.execute(
            "INSERT OR IGNORE INTO sent_log(date, kind, slot, at) VALUES(?,?,?,?)",
            (date, kind, slot or "", _iso(now)))
        con.commit()
        return cur.rowcount == 1
    finally:
        con.close()


def skips_for(date: str) -> list[dict]:
    con = _db()
    try:
        return [dict(r) for r in con.execute(
            "SELECT * FROM skips WHERE date=? ORDER BY id", (date,))]
    finally:
        con.close()


def trade_for(date: str) -> dict | None:
    con = _db()
    try:
        r = con.execute("SELECT * FROM trades WHERE date=?", (date,)).fetchone()
        return dict(r) if r else None
    finally:
        con.close()


def traded_today(date: str) -> bool:
    """Has the day's ONE trade been taken? This is what max_trades_per_day is
    measured against, and it is read from disk rather than counted in memory so
    a restart cannot reset it."""
    t = trade_for(date)
    return bool(t and t.get("side"))


def history(days: int = 30) -> list[dict]:
    con = _db()
    try:
        return [dict(r) for r in con.execute(
            "SELECT * FROM trades WHERE exit_reason IS NOT NULL "
            "ORDER BY date DESC LIMIT ?", (int(days),))]
    finally:
        con.close()


def reset_for_tests() -> None:
    """Drop the database. Tests only — production never clears its own history."""
    for suffix in ("", "-wal", "-shm", "-journal"):
        p = DB_FILE.with_name(DB_FILE.name + suffix)
        if p.exists():
            p.unlink()


def _iso(now) -> str:
    return now.isoformat() if isinstance(now, datetime) else str(now)