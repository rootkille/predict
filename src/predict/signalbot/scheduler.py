"""The day, driven — spec §6's states and §7's timetable.

Spec §9 suggests APScheduler. This does not add it, for a reason rather than a
preference: the repo already runs a slot scheduler with file locks and a
persisted state file, and a second scheduler in the same container is two things
to keep in step during market hours. What §7 actually asks for is a timetable,
and a timetable is a question — "is 10:31 a UPDATE slot?" — not a framework. So
the timetable lives in messages.py as pure functions and this file is the state
machine that acts on the answer.

`Bot.tick(now)` is the whole day in one call. It is deliberately synchronous and
side-effect-light: it reads through a DataProvider, decides through rules, writes
through store, and RETURNS the messages it wants sent. Sending is the caller's
job, which is what makes §10 test 8 ("holiday: no messages") a test rather than
a hope — the test asserts tick() returned [].

Nothing here catches an exception from the provider and turns it into a trade.
A feed that failed returns None, rules refuses, and the day continues in WAIT
with a DATA WARNING. The failure mode that matters is entering on no data, and
every path here runs into that.
"""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from . import levels as lv
from . import messages as msg
from . import paper, rules, store

ET = ZoneInfo("America/New_York")


class Bot:
    """One trading day. Holds no market data of its own — every price comes
    through the provider the caller injected, so a test can drive a whole day
    from recorded candles."""

    def __init__(self, cfg, feed, sender=None):
        self.cfg = cfg
        self.feed = feed
        # sender is called with (text, kind). Default None means the messages
        # are returned rather than sent, which is the testable default.
        self.sender = sender
        self._last_warning: datetime | None = None

    # -------------------------------------------------------------- plumbing

    def _say(self, out: list, text: str, kind: str) -> None:
        """Queue a message. Sent immediately when a sender is wired, queued
        otherwise — either way the caller can see what was said."""
        out.append((kind, text))
        if self.sender is not None:
            try:
                self.sender(text, kind)
            except Exception:
                # A Telegram outage must not stop the bot from trading its own
                # paper book, and must not stop it from LOGGING that it tried.
                pass

    def _warn(self, out: list, what: str, now) -> None:
        text = msg.data_warning(now, what=what, last_ok=None,
                                last_sent=self._last_warning,
                                cooldown_min=int(self.cfg.get(
                                    "warn_cooldown_min", 15)))
        if text:
            self._last_warning = now
            self._say(out, text, "DATA_WARNING")

    # ------------------------------------------------------------------- day

    def pre_open(self, now) -> list:
        """PRE_OPEN -> WAIT. Sets the day's levels once, from the opening range
        or from config, and opens the log row.

        Returns nothing to send: §7 puts the PLAN at 10:01, not at the open.
        """
        out: list = []
        date = now.date().isoformat()
        if not self.feed.is_trading_day(now):
            return out                     # §10 test 8: nothing at all
        if store.trade_for(date) is not None:
            return out                     # the day is already open
        or_range = lv.opening_range(
            self.feed.range_bars(str(self.cfg.get("opening_start", "09:30")),
                                 int(self.cfg.get("opening_range_minutes", 30))),
            start=str(self.cfg.get("opening_start", "09:30")),
            minutes=int(self.cfg.get("opening_range_minutes", 30)))
        resolved = lv.resolve(self.cfg, or_range)
        try:
            store.open_day(date, self.cfg, resolved, now)
        except store.DayExists:
            return out
        store.set_state(date, store.WAIT, now, resolved.get("source"))
        return out

    def plan(self, now) -> list:
        """The 10:01 PLAN. Sent once, claimed in the database before it is
        built: two processes ticking at 10:01 would otherwise both send it, and
        the claim has to be taken before the work or the work is done twice."""
        out: list = []
        date = _as_et(now).date().isoformat()
        row = store.trade_for(date)
        if row is None:
            return out
        if not store.mark_sent(date, "PLAN", now):
            return out
        quote = self.feed.quote() or {}
        exp = lv.expected_range(quote.get("last"), self.feed.vix1d()[0])
        self._say(out, msg.plan(_as_et(now), prev_close=self.feed.prev_close(),
                                expected=exp, put_level=row["put_level"],
                                call_level=row["call_level"], cfg=self.cfg),
                  "PLAN")
        return out

    # ------------------------------------------------------------------ tick

    def tick(self, now) -> list:
        """Everything that happens at this instant.

        The state read decides what this tick is allowed to do, and it is the
        read that makes a restart safe (§10 test 7): a process that comes back
        to a day already in IN_TRADE resumes the position instead of opening a
        second one.

        Note what does NOT do that work. Managing the position and trying an
        entry are written as two separate blocks, which reads like an ordering
        rule — "close before you add" — but it is not one. IN_TRADE and WAIT are
        different states, so the two blocks can never both run in a tick, and
        reordering them changes nothing. The mutual exclusion lives in the state,
        not in the sequence, and a test that tried to prove the ordering would be
        proving a mutation that cannot change behaviour.
        """
        out: list = []
        date = now.date().isoformat()

        if not self.feed.is_trading_day(now):
            return out                              # §10 test 8

        st = store.state_for(date)
        state = st["state"] if st else store.WAIT
        row = store.trade_for(date) or {}

        if state == store.IN_TRADE and row.get("side"):
            # an open position: the ladder is the only thing this tick does
            out += self._manage(now, date, row)
            row = store.trade_for(date) or {}
        elif state == store.WAIT and rules.in_entry_window(now, self.cfg):
            out += self._try_entry(now, date, row)

        # the window closed with no trade: the day is over (§6 WAIT -> NO_TRADE)
        state = st["state"] if (st := store.state_for(date)) else store.WAIT
        if state == store.WAIT and not row.get("side") \
                and self._past_entry_end(now):
            store.set_state(date, store.NO_TRADE, now, "entry window closed")

        # 4) the timetable
        if msg.is_plan_time(now, self.cfg):
            out += self.plan(now)
        elif msg.in_update_window(now, self.cfg) and _on_update_slot(now):
            out += self._update(now, date, row, state)
        if msg.is_summary_time(now, self.cfg):
            out += self._summary(now, date)
        return out

    def _past_entry_end(self, now) -> bool:
        return now.strftime("%H:%M") > self.cfg.entry_end

    # ----------------------------------------------------------------- entry

    def _try_entry(self, now, date, row) -> list:
        out: list = []
        if store.traded_today(date):
            return out
        resolved = lv.resolve(self.cfg, self._opening_range())
        quote = self.feed.quote()
        bars = self.feed.candles(5)
        now_et = _as_et(now)
        if quote is None:
            self._warn(out, "the quote feed did not answer", now)
            return out

        # §2: a quote older than the cap means NO ENTRY and a DATA WARNING. The
        # age is checked here rather than left to entry_gate because the gate's
        # job is to produce a skip reason, and a skip reason alone would leave
        # the trader with a silent line in a log instead of a message.
        age = rules.quote_age_sec(_local_ts(quote, now_et), now_et)
        if age is None or age > self.cfg.quote_max_age_sec:
            what = ("the quote carries no timestamp" if age is None else
                    f"the quote is {age:.0f}s old")
            self._warn(out, what, now)
            store.log_skip(date, now_et, f"stale quote: {what}", None,
                           quote.get("last"))
            return out

        # The confirmation reads INDEX closes. The money caps read the OPTION's
        # bid/ask, because the premium is what is bought — see rules.
        # confirm_side's docstring for why those are not one call.
        side, why = rules.confirm_side(self.cfg, bars=bars, levels=resolved,
                                       now=now_et)
        if side is None:
            # §5: a skip is logged with its reason and does not consume the day
            store.log_skip(date, now_et, why, None, quote.get("last"))
            return out

        level = resolved["put"] if side == "PUT" else resolved["call"]
        strike = rules.strike_nearest(quote.get("last"), self.feed.strikes(side))
        opt = self.feed.option_quote(strike, side) if strike else None
        if not opt:
            store.log_skip(date, now_et,
                           f"no 0DTE quote for a {side} at {strike}",
                           side, quote.get("last"))
            return out
        gate = rules.entry_gate(self.cfg, price=quote.get("last"), quote=opt,
                                level=level, side=side, trades_today=0,
                                now=now_et)
        if not gate.ok:
            store.log_skip(date, now_et, gate.reason, side, quote.get("last"))
            return out

        try:
            buy = paper.buy_quote(opt, self.cfg.contracts)
        except paper.NoFill as exc:
            store.log_skip(date, now_et, str(exc), side, quote.get("last"))
            return out
        try:
            store.record_entry(date, side, opt["strike"], now_et,
                               buy["fill"], buy["mark"], now_et)
        except store.DayExists:
            # Another process took the day between the check and the write.
            # Losing this race is the correct outcome, not an error.
            return out
        store.set_state(date, store.IN_TRADE, now_et,
                        f"{side} {opt['strike']} @ {buy['fill']}")
        self._say(out, msg.entry_alert(now_et, side=side, strike=opt["strike"],
                                       premium=buy["fill"], reason=why),
                  "ENTRY")
        return out

    def _opening_range(self) -> dict:
        return lv.opening_range(
            self.feed.range_bars(str(self.cfg.get("opening_start", "09:30")),
                                 int(self.cfg.get("opening_range_minutes",
                                                  30))),
            start=str(self.cfg.get("opening_start", "09:30")),
            minutes=int(self.cfg.get("opening_range_minutes", 30)))

    # ----------------------------------------------------------------- exit

    def _manage(self, now, date, row) -> list:
        """Check the exit ladder on every tick while a position is open. §2 asks
        for the option quote every minute for exactly this: the stop is a premium
        stop, and the index cannot tell you where the premium is."""
        out: list = []
        now_et = _as_et(now)
        side = row["side"]
        opt = self.feed.option_quote(row["strike"], side)
        if not opt or opt.get("bid") is None:
            self._warn(out, "the option quote did not answer", now)
            return out
        quote = self.feed.quote() or {}
        pos = {"side": side, "entry": float(row["entry_ask"]),
               "level": float(row["put_level"] if side == "PUT"
                            else row["call_level"]),
               "contracts": int(self.cfg.contracts)}
        last_close = _last_close(self.feed.candles(5))
        decision = rules.exit_decision(self.cfg, position=pos,
                                       bid=opt["bid"], last_close=last_close,
                                       price=quote.get("last"), now=now_et)
        if decision is None:
            return out
        settled = paper.settle(pos, opt)
        try:
            store.record_exit(date, now_et, settled["exit"], opt.get("ask"),
                              decision.reason, settled["pnl_usd"],
                              settled["pnl_pct"])
        except ValueError:
            return out
        store.set_state(date, store.CLOSED, now_et, decision.reason)
        self._say(out, msg.exit_alert(now_et, side=side,
                                      strike=row["strike"],
                                      premium=settled["exit"],
                                      reason=decision.reason,
                                      pnl_usd=settled["pnl_usd"],
                                      pnl_pct=settled["pnl_pct"]), "EXIT")
        return out

    # ------------------------------------------------------ update, summary

    def _update(self, now, date, row, state) -> list:
        """The every-30-minutes message. Claimed before it is built, so two
        ticks inside the same slot send one UPDATE."""
        out: list = []
        now_et = _as_et(now)
        # The slot is the minute, so the eight UPDATEs of the day are eight
        # claims rather than one message and seven refusals.
        if not store.mark_sent(date, "UPDATE", now_et,
                               slot=now_et.strftime("%H:%M")):
            return out
        quote = self.feed.quote()
        if quote is None:
            self._warn(out, "the quote feed did not answer", now)
            return out
        every = int(self.cfg.get("update_every_min", 30))
        hi, lo = self.feed.high_low_since(every)
        trade = None
        if state == store.IN_TRADE and row.get("side"):
            opt = self.feed.option_quote(row["strike"], row["side"]) or {}
            entry = float(row["entry_ask"])
            ct = int(self.cfg.contracts)
            pnl = paper.mark({"entry": entry, "contracts": ct}, opt)
            trade = {"strike": row["strike"], "side": row["side"],
                     "entry": entry, "bid": opt.get("bid"),
                     # The P/L percentage is on the PREMIUM, which is what the
                     # -30%/+40% ladder is measured in — not on the index.
                     "pnl_pct": round(pnl / (entry * 100.0 * ct) * 100.0, 1)
                     if pnl is not None and entry else None}
        resolved = lv.resolve(self.cfg, self._opening_range())
        prev_close = self.feed.prev_close()
        bias = lv.bias(quote.get("last"), prev_close, resolved.get("mid"))
        self._say(out, msg.update(now_et, price=quote.get("last"),
                                 prev_close=prev_close, high30=hi, low30=lo,
                                 state=state, bias=bias,
                                 put_level=resolved.get("put"),
                                 call_level=resolved.get("call"),
                                 action_line=_action_line(state, row, self.cfg),
                                 trade=trade,
                                 news=(self.feed.headlines(1) or [None])[0]),
                  "UPDATE")
        return out

    def _summary(self, now, date) -> list:
        out: list = []
        now_et = _as_et(now)
        if not store.mark_sent(date, "SUMMARY", now_et):
            return out
        self._say(out, msg.summary(now_et, trade=store.trade_for(date),
                                  running=running_totals()), "SUMMARY")
        return out


# ------------------------------------------------------------------ helpers

def running_totals() -> dict:
    """The SUMMARY's "Running: N trades, W wins, total $X" over the log."""
    hist = store.history(400)
    total = sum(float(h["pnl_usd"] or 0) for h in hist)
    wins = sum(1 for h in hist if float(h["pnl_usd"] or 0) > 0)
    return {"trades": len(hist), "wins": wins, "total_pnl": round(total, 2)}


def _on_update_slot(now, cfg=None) -> bool:
    """True on the minute of an update slot.

    The tick is driven by a minute clock, so matching the minute is what keeps
    one UPDATE per slot rather than one per minute. `mark_sent` is the real
    guard — this only avoids building a message that would be thrown away.

    There is deliberately no check on `now.second`: with a minute-granular tick
    it can never be false, and a condition that cannot fire is a condition that
    reads as a safeguard while doing nothing."""
    every = int((cfg or {}).get("update_every_min", 30) if cfg else 30)
    return bool(every) and now.minute % every == 0


def _action_line(state, row, cfg) -> str:
    """What the bot is doing, in one line. This is the line a trader reads first,
    so it says the thing rather than the state name."""
    if state == store.IN_TRADE and row.get("side"):
        return (f"holding {row['side']} {row['strike']}, "
                f"stop {cfg.stop_pct:g}% / target +{cfg.target_pct:g}%, "
                f"flat by {cfg.hard_exit}")
    if state == store.NO_TRADE:
        return "no trade today — the entry window closed"
    return f"waiting for {cfg.confirm_candles} closes past a level " \
           f"({cfg.entry_start}-{cfg.entry_end})"


def _last_close(bars) -> float | None:
    return bars[-1][4] if bars else None


def _as_et(now) -> datetime:
    """Every rule and message compares clock times, so the clock has to be in
    the market's zone. A naive or foreign-zone `now` would put a 10:05 Toronto
    tick outside a 10:00-11:30 New York window by an hour."""
    if now.tzinfo is None:
        return now.replace(tzinfo=ET)
    return now.astimezone(ET)


def _local_ts(quote: dict, now) -> dict:
    """Give the quote a timezone-aware timestamp in the market's zone.

    The provider stamps UTC; rules.quote_age_sec subtracts `now` from it, and
    subtracting an aware UTC stamp from an aware ET stamp is fine — but a NAIVE
    stamp would raise, and a raise inside the entry path would be read as "no
    decision" rather than as the crash it is. Normalising here keeps the gate
    comparing like with like."""
    q = dict(quote or {})
    ts = q.get("ts")
    if isinstance(ts, str):
        from datetime import datetime as _dt
        try:
            q["ts"] = _dt.fromisoformat(ts).astimezone(ET)
        except ValueError:
            q["ts"] = None
    elif ts is not None and ts.tzinfo is None:
        q["ts"] = ts.replace(tzinfo=ET)
    return q