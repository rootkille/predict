"""The bot as the app runs it: settings in, messages out, one beat per call.

scheduler.Bot returns the messages it wants sent and leaves sending to the
caller, which is what makes "a holiday sends nothing" a test. This file is the
caller: it decides WHOSE bot this is (settings), WHO gets the messages
(Telegram, or nobody when `notify` is off), and what the container log shows.

Everything here is a function of `now` and the settings, so the beat is
testable without a clock, a network or a Telegram token — and the part that
cannot be tested (a real send) is one line behind a switch that defaults off.
"""
from __future__ import annotations

from collections import deque
from datetime import datetime
from zoneinfo import ZoneInfo

from . import config as cfg_mod
from . import store
from .data_provider import Feed
from .scheduler import Bot, ET

# What /api/signalbot shows. In memory on purpose: the durable record of the
# day is the trades table and the sent_log claims, and a second copy of the
# message text on disk would be a second thing to reconcile. A restart clears
# this and the container log keeps the lines.
RECENT = 40
_recent: deque = deque(maxlen=RECENT)


def recent() -> list[dict]:
    return list(_recent)


def _log(line: str) -> None:
    _recent.append({"at": datetime.now(ET).isoformat(timespec="seconds"),
                    "line": line})


def sender_for(chat_id: str | None):
    """A sender that posts to Telegram, or None.

    Returning None rather than raising when there is no chat is the dry run:
    Bot._say then queues the message and returns it instead of sending.
    """
    if not chat_id:
        return None

    def _send(text: str, kind: str) -> bool:
        from .. import telegram
        return bool(telegram.send(text, chat_id=chat_id))

    return _send


def tick(now: datetime | None = None, *, feed=None, sender=None,
         settings: dict | None = None, source: str = "app") -> list[str]:
    """One beat of the day. Returns the log lines worth printing.

    Settings are read on every beat rather than captured at import, because
    `enabled` and `notify` are switches the operator flips from the UI and a
    thread that read them once would need a restart to notice.

    A ConfigError — a threshold edited into something the bot must not run on —
    stops the beat and is reported. It does not stop the thread: the next beat
    reads settings again, so fixing the file is enough to resume.
    """
    now = now or datetime.now(ET)
    from .. import settings as settings_mod
    st = settings if settings is not None else settings_mod.signalbot()

    cfg, switches = cfg_mod.from_settings(st)
    if not switches["enabled"]:
        return []

    if sender is None:
        sender = (sender_for(settings_mod.tg_default_chat())
                  if switches["notify"] else None)

    bot = Bot(cfg, feed or Feed(), sender=sender)
    date = now.date().isoformat()
    lines: list[str] = []

    # PRE_OPEN -> WAIT. Idempotent: it returns at once once the day's row
    # exists, so calling it every beat is how a restart mid-day resumes rather
    # than re-opens. It has to run before tick(), because tick() reads the
    # levels this sets.
    bot.pre_open(now)

    if store.state_for(date) is None:
        return [f"[signalbot] {date}: no trading day"]

    out = bot.tick(now)
    for kind, text in out:
        line = f"[signalbot] {date} {kind}: {text}"
        _log(line)
        lines.append(line)
    return lines


def status(now: datetime | None = None, settings: dict | None = None) -> dict:
    """What /api/signalbot shows: the switches, the resolved config, today's
    state and trade, and the messages this process has sent or queued.

    `now` is a parameter rather than a datetime.now() call for the same reason
    tick()'s is: a status page that reports "today" cannot be tested, and the
    first thing anyone asks it after a restart is what today's levels were.
    """
    from .. import settings as settings_mod
    st = settings if settings is not None else settings_mod.signalbot()
    cfg, switches = cfg_mod.from_settings(st)
    date = (now or datetime.now(ET)).date().isoformat()
    row = store.trade_for(date) or {}
    return {
        "enabled": switches["enabled"],
        "notify": switches["notify"],
        "mode": cfg.mode,
        "paper_only": True,
        "date": date,
        "state": (store.state_for(date) or {}).get("state"),
        "levels": {k: row.get(k) for k in ("put_level", "call_level")},
        "trade": {k: row.get(k) for k in ("side", "strike", "entry_ask",
                                          "entry_bid", "exit_bid", "pnl_usd",
                                          "exit_reason", "skipped_reason")},
        "config": cfg.as_dict(),
        "supplied": cfg.supplied,
        "recent": recent(),
    }