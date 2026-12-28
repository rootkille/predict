"""The messages — spec §7, verbatim.

Five messages: PLAN at 10:01, UPDATE every 30 minutes to 14:00, ENTRY/EXIT
immediately, SUMMARY at 14:05 (also on a day with no trade), and a DATA WARNING
at most once every 15 minutes.

These are pure functions returning strings. Nothing here sends anything — the
sender is app.telegram, and keeping the two apart is what makes §10 test 8
("holiday: no messages") testable without a network: the test asserts on the
text the bot WOULD have sent.

Three rules the templates impose that are easy to lose:

  * UPDATE omits the OPEN TRADE and NEWS lines when they are empty (§7: "Omit
    OPEN TRADE and NEWS when empty"). An empty line is not an omission — it is
    a claim that there is news when there is none.
  * ENTRY has no P/L line; only EXIT does. Printing a P/L on entry would report
    the spread as a loss the moment the position opens.
  * SUMMARY prints on a NO_TRADE day too, with "none" as the trigger, so a quiet
    day is distinguishable from a bot that died.
"""
from __future__ import annotations

from datetime import datetime, timedelta

DISCLAIMER_FULL = "Not financial advice. Options can lose 100%."
DISCLAIMER_SHORT = "Not financial advice."


def _et(now) -> str:
    return now.strftime("%H:%M")


def _d(now) -> str:
    return now.strftime("%Y-%m-%d")


def _num(x, fmt="{:.2f}") -> str:
    return fmt.format(float(x)) if x is not None else "—"


def _signed(x, fmt="{:+.2f}") -> str:
    return fmt.format(float(x)) if x is not None else "—"


# ---------------------------------------------------------------------- PLAN

def plan(now, *, prev_close, expected, put_level, call_level, cfg) -> str:
    """The 10:01 message. Says what will be traded and on what numbers, before
    anything can be traded."""
    lo = (expected or {}).get("low")
    hi = (expected or {}).get("high")
    exp = f"{_num(lo)} - {_num(hi)}" if lo is not None and hi is not None \
        else "unavailable"
    return "\n".join([
        f"XSP DAILY PLAN | {_d(now)}",
        f"{_et(now)} ET | PAPER TRADE",
        "",
        f"PREV CLOSE: {_num(prev_close)}",
        f"EXPECTED RANGE: {exp}",
        f"PUT below: {_num(put_level)}",
        f"CALL above: {_num(call_level)}",
        f"Entry window: {cfg.entry_start} - {cfg.entry_end}",
        f"Stop {cfg.stop_pct:g}% | Target +{cfg.target_pct:g}% | "
        f"Exit {cfg.hard_exit}",
        "",
        DISCLAIMER_FULL,
    ])


# -------------------------------------------------------------------- UPDATE

def update(now, *, price, prev_close, high30, low30, state, bias, put_level,
           call_level, action_line, trade=None, news=None) -> str:
    """The every-30-minutes message. `trade` is the open position or None;
    `news` is a headline or None — both omit their line when absent."""
    change = None
    if price is not None and prev_close:
        change = (float(price) / float(prev_close) - 1.0) * 100.0
    lines = [
        f"XSP UPDATE | {_d(now)} | {_et(now)} ET",
        "PAPER TRADE",
        "",
        f"PRICE: {_num(price)} ({_signed(change)}% vs prior close)",
        f"LAST 30 MIN: High {_num(high30)} / Low {_num(low30)}",
        f"STATUS: {state}",
        f"BIAS: {bias}",
        f"PUT below: {_num(put_level)} | CALL above: {_num(call_level)}",
        f"ACTION: {action_line}",
    ]
    if trade:
        lines.append(
            f"OPEN TRADE: {_num(trade.get('strike'), '{:g}')} {trade.get('side')}, "
            f"entry {_num(trade.get('entry'))}, now {_num(trade.get('bid'))}, "
            f"P/L {_signed(trade.get('pnl_pct'), '{:+.1f}')}%")
    if news:
        lines.append(f"NEWS: {news}")
    lines += ["", DISCLAIMER_SHORT]
    return "\n".join(lines)


# --------------------------------------------------------------- ENTRY / EXIT

def entry_alert(now, *, side, strike, premium, reason) -> str:
    """No P/L line here: the position has not moved yet, so the only number
    available is the spread you just paid."""
    return "\n".join([
        f"XSP PAPER ENTRY | {_et(now)} ET",
        f"{side} {_num(strike, '{:g}')} @ {_num(premium)}",
        f"Reason: {reason}",
    ])


def exit_alert(now, *, side, strike, premium, reason, pnl_usd, pnl_pct) -> str:
    return "\n".join([
        f"XSP PAPER EXIT | {_et(now)} ET",
        f"{side} {_num(strike, '{:g}')} @ {_num(premium)}",
        f"Reason: {reason}",
        f"P/L: {_signed(pnl_usd, '{:+.2f}')} ({_signed(pnl_pct, '{:+.1f}')}%)",
    ])


# ------------------------------------------------------------------- SUMMARY

def summary(now, *, trade, running) -> str:
    """Printed on a NO_TRADE day as well, with `none` as the trigger, so a quiet
    day is not indistinguishable from a bot that never ran."""
    side = (trade or {}).get("side") or "none"
    if trade and trade.get("entry_ask") is not None:
        line = (f"Entry/Exit: {_num(trade['entry_ask'])} -> "
                f"{_num(trade.get('exit_bid'))} ({trade.get('exit_reason')})")
        pl = (f"P/L: ${_signed(trade.get('pnl_usd'), '{:+.2f}')} "
              f"({_signed(trade.get('pnl_pct'), '{:+.1f}')}%)")
    else:
        line = "Entry/Exit: — (no trade)"
        pl = "P/L: $0.00 (+0.0%)"
    # `or {}` covers None; the inner `or 0` covers a key present but null, which
    # is what a half-written ledger gives back and would otherwise print "$—"
    runs = running or {}
    return "\n".join([
        f"XSP RESULT | {_d(now)}",
        f"Trigger: {side}",
        line,
        pl,
        f"Running: {runs.get('trades') or 0} trades, "
        f"{runs.get('wins') or 0} wins, "
        f"total ${_signed(runs.get('total_pnl') or 0, '{:+.2f}')}",
    ])


# -------------------------------------------------------------- DATA WARNING

def data_warning(now, *, what, last_ok=None, last_sent=None,
                 cooldown_min: int = 15):
    """§7: at most once per 15 minutes. Returns the text, or None when still
    inside the cooldown.

    The throttle is measured from `last_sent` — the last WARNING — and NOT from
    `last_ok`. Those are different instants and conflating them loses the most
    important message: data good until 10:30 and broken from 10:31 would put the
    first warning five minutes inside a cooldown keyed on 10:30, so the trader
    hears nothing about the feed dying. `last_ok` is only the detail line.
    """
    if last_sent is not None and \
            now - last_sent < timedelta(minutes=int(cooldown_min)):
        return None
    if last_ok is not None:
        ago = int((now - last_ok).total_seconds() // 60)
        detail = f"last good data {ago} min ago"
    else:
        detail = "no good data yet"
    return "\n".join([
        f"XSP DATA WARNING | {_d(now)} | {_et(now)} ET",
        f"{what} — {detail}",
        "No entry will be taken on stale data.",
        DISCLAIMER_SHORT,
    ])


# ---------------------------------------------------------------- timetable

def update_times(now, cfg) -> list[datetime]:
    """Every 30 minutes from entry-relevant 10:30 through hard_exit, per §7's
    "every 30 min, 10:30 to 14:00". Pure, so the scheduler and the tests agree
    on what the timetable is rather than each keeping its own."""
    sh, sm = (int(x) for x in cfg.get("update_from", "10:30").split(":"))
    eh, em = (int(x) for x in cfg.hard_exit.split(":"))
    step = max(1, int(cfg.get("update_every_min", 30)))
    day = now.replace(hour=sh, minute=sm, second=0, microsecond=0)
    end = now.replace(hour=eh, minute=em, second=0, microsecond=0)
    out = []
    while day <= end:
        out.append(day)
        day += timedelta(minutes=step)
    return out


def next_update(after: datetime, cfg) -> datetime | None:
    """The next slot strictly after `after`, or None past 14:00."""
    for t in update_times(after, cfg):
        if t > after:
            return t
    return None


def is_plan_time(now, cfg) -> bool:
    return now.strftime("%H:%M") == str(cfg.get("plan_at", "10:01"))


def is_summary_time(now, cfg) -> bool:
    return now.strftime("%H:%M") == str(cfg.get("summary_at", "14:05"))


def in_update_window(now, cfg) -> bool:
    sh, sm = (int(x) for x in cfg.get("update_from", "10:30").split(":"))
    eh, em = (int(x) for x in cfg.hard_exit.split(":"))
    t = now.hour * 60 + now.minute
    return sh * 60 + sm <= t <= eh * 60 + em