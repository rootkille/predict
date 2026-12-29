"""Auto-refresh — keeps watchlist predictions flowing without manual clicks.

Two schedulers share this module so they can never double-fire the same
30-min slot:

  * the in-app thread (started by app.py's lifespan) — ticks every 30s
    while the web UI runs
  * scripts/intraday_predict.py via launchd — fires at :00/:30 in-session
    and covers the gaps when the UI is down

A slot is the 30-min boundary grid the session board uses (09:30, 10:00,
…, 15:30). It is "due" when no stored record for that symbol+horizon was
written inside the current slot. Whoever acts first claims the slot with an
atomic lock file (O_CREAT|O_EXCL); the other scheduler sees the claim — or
the record itself — and skips. Manual Analyze clicks bypass all of this:
they always run.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

from . import config

ET = ZoneInfo("America/New_York")
SLOT_MINUTES = 30
LOCK_MAX_AGE_S = 3 * 3600  # a crashed claim only blocks its own slot; prune stale files

# When the session's daily direction call is made. 09:45 rather than 09:30 so
# it is not decided on the opening auction's noise, and early enough that most
# of the session is still ahead of it (375 trading minutes — comfortably over
# features.DAY_TICKET_MINUTES, which is what makes the record a day call).
DEFAULT_DAY_CALL_ET = "09:45"


def day_call_hhmm(at_et: str) -> tuple[int, int]:
    """Parse a "HH:MM" setting into an (hour, minute) pair, falling back to
    DEFAULT_DAY_CALL_ET on anything unusable — including a value that parses but
    is out of range. "99:99" is the case int() does not catch: it would compare
    as "never fire", silently cancelling the only prediction that trades. Both
    the scheduler's due-check and the claim use this, so the schedule and the
    thing that claims the day cannot come to disagree about when the day starts.
    """
    try:
        hh, mm = (int(x) for x in str(at_et).split(":")[:2])
    except (ValueError, AttributeError, TypeError):
        hh, mm = -1, -1
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        hh, mm = (int(x) for x in DEFAULT_DAY_CALL_ET.split(":"))
    return hh, mm


# ---------------------------------------------------------------- session guard

def in_session(now_et: datetime) -> bool:
    """Trading day, market open, half-day-aware close. Pre/post-market and
    holidays: False (the 30-min verdict cadence is an intraday-session thing).
    Uses config.is_trading_day, so MARKET_HOLIDAYS are respected — the old
    script guard only checked weekdays."""
    d = now_et.date()
    if not config.is_trading_day(d):
        return False
    open_t = now_et.replace(hour=9, minute=30, second=0, microsecond=0)
    cm = config.session_close_min(d)
    close_t = now_et.replace(hour=cm // 60, minute=cm % 60,
                             second=0, microsecond=0)
    return open_t <= now_et < close_t


# ---------------------------------------------------------------- slot logic

def slot_start(now_et: datetime) -> datetime:
    """The 30-min boundary the clock is currently inside. The session board's
    slots run 09:30 + 30k, so boundaries land on :00/:30 wall clock."""
    minute = 0 if now_et.minute < SLOT_MINUTES else SLOT_MINUTES
    return now_et.replace(minute=minute, second=0, microsecond=0)


def slot_key(now_et: datetime) -> str:
    return slot_start(now_et).strftime("%Y%m%dT%H%M")


def slot_covered(symbol: str, horizon_input: str, ss_et: datetime) -> bool:
    """True when a record for this symbol+horizon was written inside the
    current slot. File mtime >= slot start is absolute time (no naive/aware
    TZ guessing); the record is then read to confirm the horizon matches —
    a manual 'close' click must NOT cover a '30m' slot."""
    today = ss_et.strftime("%Y%m%d")
    cutoff = ss_et.timestamp()
    for f in sorted(config.DATA_DIR.glob(f"{symbol.upper()}_{today}_*.json")):
        try:
            if f.stat().st_mtime < cutoff:
                continue
            if json.loads(f.read_text()).get("horizon_input") == horizon_input:
                return True
        except Exception:
            continue
    return False


# ---------------------------------------------------------------- slot lock

def _lock_path(symbol: str, key: str):
    # dotfile + .lock extension: never matched by the *.json record globs
    return config.DATA_DIR / f".slotlock_{symbol}_{key}.lock"


def claim_slot(symbol: str, key: str) -> bool:
    """Atomic claim: exactly one of the two schedulers gets True per slot."""
    try:
        fd = os.open(str(_lock_path(symbol, key)),
                     os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False
    except Exception:
        return False


def _prune_locks() -> None:
    now = time.time()
    for f in config.DATA_DIR.glob(".slotlock_*.lock"):
        try:
            if now - f.stat().st_mtime > LOCK_MAX_AGE_S:
                f.unlink()
        except Exception:
            pass


# slots already alerted on: a failing analyze is retried every tick, but the
# Telegram alert fires once per (symbol, slot) — not once per 30s retry
_alerted: set = set()


# ---------------------------------------------------------------- the day call

def day_key(now_et: datetime) -> str:
    """The daily call's identity: one per trading day, not one per slot. The
    key is the DATE, so it cannot collide with a 30-min slot key
    (YYYYMMDDTHHMM) in the same lock namespace."""
    return now_et.strftime("%Y%m%d")


def day_call_due(now_et: datetime, at_et: str = DEFAULT_DAY_CALL_ET) -> bool:
    """Has the session's daily direction call come due?

    `at_et` is wall-clock ET, "HH:MM". Due from that minute onward, all session
    long — the claim lock is what makes it once-a-day, not this window, so a
    server that was down at 09:45 still gets its call at 10:15 rather than
    never. Outside the session (pre-open, after the bell, holiday) never."""
    if not in_session(now_et):
        return False
    return (now_et.hour, now_et.minute) >= day_call_hhmm(at_et)


def run_day_call(now_et: datetime | None = None, source: str = "auto",
                 at_et: str = DEFAULT_DAY_CALL_ET) -> list[str]:
    """Run each enabled symbol's DAILY direction call for this session, once.

    Separate from run_due() on purpose. run_due is the 30-minute tape: it feeds
    the session board and the exit evidence, and its verdicts are informational.
    The daily call is the one that decides the trade — features.is_day_horizon
    plus options.maybe_open mean only this record can open a position — so it
    gets its own cadence and its own lock rather than being whatever horizon
    happened to be configured on the watchlist.

    'close' is the horizon that asks "where does this session end", which is the
    question the trader's pattern starts with. features.parse_horizon already
    rolls a session that is nearly over onto the next one, so a late first-fire
    cannot produce a 14-minute forecast wearing the day ticket's label."""
    now_et = now_et or datetime.now(ET)
    _prune_locks()
    if not day_call_due(now_et, at_et):
        return []
    from . import analyze, telegram, watchlist
    key = day_key(now_et)
    out: list[str] = []
    for entry in watchlist.enabled():
        symbol = entry["symbol"]
        try:
            if not claim_slot(symbol, key):
                continue                      # already made today
            rec = analyze.analyze(symbol, "close", trigger="scheduled")
            p = rec.get("prediction") or {}
            sig = rec.get("options_signal") or {}
            out.append(
                f"[{now_et:%H:%M:%S} ET] {source} DAY CALL {symbol}: "
                f"{p.get('direction')} P(up)={p.get('prob_up')} "
                f"(sigma {(rec.get('features') or {}).get('horizon_sigma_pct')}%) "
                + (f"[{sig.get('action')}]" if sig.get("action") else ""))
        except Exception as e:
            # release the claim so the next tick retries — same reasoning as
            # run_due: a transient LLM or feed failure must not void the day
            try:
                _lock_path(symbol, key).unlink()
            except Exception:
                pass
            out.append(f"[{now_et:%H:%M:%S} ET] {source} DAY CALL {symbol} "
                       f"FAILED: {e}")
            if (symbol, key) not in _alerted:
                _alerted.add((symbol, key))
                try:
                    telegram.send(telegram.fmt_system_alert(
                        f"{symbol} daily direction call failed: {e}"))
                except Exception:
                    pass
    return out


# ---------------------------------------------------------------- slot log
# Why a slot has no forecast: the app was off, or the attempt failed. Without
# this, every gap read "no forecast was made", including hours before the app
# was started.

def _slot_log():
    return config.DATA_DIR / "slot_log.json"


def note_slot(symbol: str, key: str, error: str | None = None) -> None:
    from . import atomicio
    name = f"{symbol.upper()}|{key}"

    def _apply(d):
        d = d if isinstance(d, dict) else {}
        d[name] = error or d.get(name) or ""
        return dict(sorted(d.items(), key=lambda kv: kv[0].split("|")[-1])[-400:])

    try:
        cur = atomicio.read_json_or_default(_slot_log(), {})
        if isinstance(cur, dict) and name in cur and (not error or cur[name] == error):
            return                              # nothing new; skip the write
        atomicio.update_json(_slot_log(), _apply, {})
    except Exception:
        pass


def slot_note(symbol: str, key: str) -> str | None:
    """None = the app was not running; "" = running; else the failure."""
    from . import atomicio
    d = atomicio.read_json_or_default(_slot_log(), {})
    return d.get(f"{symbol.upper()}|{key}") if isinstance(d, dict) else None


# ---------------------------------------------------------------- the tick

def run_due(now_et: datetime | None = None, source: str = "auto") -> list[str]:
    """For every enabled watchlist entry, run the prediction for the current
    slot if it is due. Returns log lines. Never raises: per-symbol failures
    are logged (and alerted on Telegram) like the old intraday script."""
    now_et = now_et or datetime.now(ET)
    # Prune BEFORE the session gate. The lock for a slot is deliberately kept
    # for a few hours so the other scheduler cannot re-run it, but pruning only
    # happened on a tick that got past in_session() — so every lock written
    # after the bell, and every one written on a holiday, stayed on disk until
    # the next session happened to tick.
    _prune_locks()
    if not in_session(now_et):
        return []
    from . import analyze, telegram, watchlist
    ss = slot_start(now_et)
    key = ss.strftime("%Y%m%dT%H%M")
    out: list[str] = []
    for entry in watchlist.enabled():
        symbol = entry["symbol"]
        horizon = entry.get("horizon") or "30m"
        note_slot(symbol, key)
        try:
            if slot_covered(symbol, horizon, ss):
                continue  # the other scheduler (or a manual click) covered it
            if not claim_slot(symbol, key):
                continue  # claimed moments ago by the other scheduler
            rec = analyze.analyze(symbol, horizon, trigger="scheduled")
            p = rec.get("prediction") or {}
            sig = rec.get("options_signal") or {}
            out.append(
                f"[{now_et:%H:%M:%S} ET] {source} {symbol} {horizon}: "
                f"{p.get('point_prediction')} {p.get('direction')} "
                f"P(up)={p.get('prob_up')}"
                + (f" [{sig.get('action')}]" if sig.get("action") else ""))
        except Exception as e:
            # release the claim so the NEXT tick retries: a transient
            # LLM/feed failure must not void a whole 30-min slot. The retry
            # re-evaluates the CURRENT slot, so a failure near a boundary
            # simply starts retrying the new one (a stale target is worse
            # than a late one).
            try:
                _lock_path(symbol, key).unlink()
            except Exception:
                pass
            from . import llm
            note_slot(symbol, key, str(e) if isinstance(e, llm.ModelError)
                      else "the forecast failed (see the log)")
            out.append(f"[{now_et:%H:%M:%S} ET] {source} {symbol} "
                       f"prediction FAILED: {e}")
            if (symbol, key) not in _alerted:
                _alerted.add((symbol, key))
                try:
                    telegram.send(telegram.fmt_system_alert(
                        f"{symbol} intraday prediction failed: {e}"))
                except Exception:
                    pass
    return out
