"""Telegram push notifications — best-effort by design.

Every send is wrapped so a Telegram outage can never break analysis,
scoring, or the scheduler. Configure via .env (see config.py).
Messages are compact and data-centric: numbers first, no prose.

Message types:
  🎯 fmt_prediction      — every new prediction (with "why" + running record)
  ✅ fmt_grade           — each graded call, reply-threaded to its 🎯 message
  🌅 fmt_morning_brief   — pre-market directions + LLM recommendation
  🌇 fmt_close_summary   — end-of-day summary with today's graded calls
  ⚠️ fmt_system_alert    — throttled operational alerts
  📟 fmt_sell_alert      — live exit watch: SELL directive (2-min cadence)
  ✅ fmt_fill_ack        — fill recorded + the trader's own sell/cut numbers
  ⚠️ fmt_reject          — command not recorded, with the fix
  📊 fmt_pos / fmt_help  — fill-command answers (pos / help)
  👥 fmt_user_rows       — per-reporter P&L lines on settlement pushes
  👥 fmt_user_ledger     — daily digest: today's fills, realized/reference
"""
from __future__ import annotations

import json
import re
import threading
import urllib.request
from datetime import datetime

from . import config, settings
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")


def _post(method: str, payload: dict):
    # The switch lives HERE, at the only function that opens a socket. It used
    # to be checked in _send_ret alone, so "off" still polled getUpdates every
    # 15 seconds for fill commands and resolved chat names from Settings.
    if not settings.tg_enabled():
        return None
    token = settings.tg_token()
    if not token:
        return None
    url = f"https://api.telegram.org/bot{token}/{method}"
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read())
    except Exception:
        return None


def send(text: str, chat_id: str | None = None, reply_to: int | None = None) -> bool:
    """Blocking send. Returns True on success. Never raises."""
    return _send_ret(text, chat_id, reply_to) is not None


def _send_ret(text: str, chat_id: str | None = None, reply_to: int | None = None):
    """Returns the sent message_id, or None on failure. Never raises."""
    try:
        if not settings.tg_enabled():
            return None
        chat_id = chat_id or settings.tg_default_chat()
        if not chat_id:
            return None
        payload = {
            "chat_id": chat_id, "text": text,
            "parse_mode": "HTML", "disable_web_page_preview": True,
        }
        if reply_to:
            payload["reply_to_message_id"] = int(reply_to)
        r = _post("sendMessage", payload)
        if r and r.get("ok"):
            return r["result"]["message_id"]
        return None
    except Exception:
        return None


def send_async(text: str, chat_id: str | None = None, reply_to: int | None = None) -> None:
    """Fire-and-forget from request handlers so the UI never waits on Telegram."""
    threading.Thread(target=_send_ret, args=(text, chat_id, reply_to), daemon=True).start()


def _esc(s) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _mark(b) -> str:
    return "✓" if b else "✗"


def _countdown(target_iso: str) -> str:
    try:
        tgt = datetime.fromisoformat(target_iso)
        delta = (tgt - datetime.now(ET)).total_seconds()
        if delta <= 0:
            return ""
        h, m = int(delta // 3600), int(delta % 3600 // 60)
        return f"(in {h}h {m:02d}m)" if h else f"(in {m}m)"
    except Exception:
        return ""


def _pct(v) -> str:
    """A rate as a percentage. calibration_stats returns direction_accuracy and
    band85_hit_rate as 0–1 fractions while every other figure in these messages
    is a percent, so "dir 0.222" sat beside "skill -45%" reading like two
    different kinds of number."""
    try:
        return f"{float(v) * 100:.0f}%"
    except (TypeError, ValueError):
        return "?"


def _record_line(stats: dict) -> str:
    n = stats.get("n") or 0
    if not n:
        return ""
    skill = stats.get("skill_vs_naive")
    mae = stats.get("mae_pct")
    parts = [f"n={n}"]
    if mae is not None:
        parts.append(f"MAE {mae}%")
    if skill is not None:
        parts.append(f"skill {skill*100:+.0f}% vs naive")
    return "record: " + " · ".join(parts)


def _is_below_naive(stats: dict) -> bool:
    """Is the model currently worse than "predict today's close again"?

    This is the one calibration number that changes what the trader should do
    with everything above it, and it was the last line of every message. n>=3
    because below that the estimate is noise and shouting about it is worse
    than silence."""
    try:
        if (stats.get("n") or 0) < 3:
            return False
        return float(stats.get("skill_vs_naive")) < 0
    except (TypeError, ValueError):
        return False


def _naive_warning(stats: dict) -> str:
    s = stats or {}
    # Both figures live inside ONE parenthesis. The clause used to be appended
    # after the ")" that closed the skill figure, which rendered as
    # "(skill -2%), direction 56%)." — a stray close-bracket after a clause the
    # reader has already been told is inside the bracket.
    inner = f"skill {float(s.get('skill_vs_naive'))*100:+.0f}%"
    if s.get("direction_accuracy") is not None:
        inner += f", direction {_pct(s.get('direction_accuracy'))}"
    # One line, imperative. This sat as two sentences ("over n=35 this model's
    # point forecast is worse than simply repeating the last close ... weigh the
    # verdicts below accordingly") directly under the action line, which is
    # where a reader stops reading — so it cost the message its second line to
    # say "discount what follows" without ever saying what to do about it.
    return (f"⚠️ <b>below naive</b> — loses to \"repeat the last close\" "
            f"({inner}, n={s.get('n')}). Discount the ticket below.")


# one icon per self-healing controller, so the 🧠 block scans top-down:
# 📏 band scale · 📐 sigma scale · 🎲 prob bias
_HEAL_ICON = {"band": "📏", "sigma": "📐", "prob": "🎲"}


# ---------------------------------------------------------------- message builders

def fmt_prediction_failed(rec: dict) -> str:
    """The ⚠ message for an analysis that produced no prediction.

    The prose half of the LLM report usually survives even when its JSON block
    does not, so the trader is told the read exists and where it is — rather
    than being shown a hollow 🎯 and left to guess."""
    hz = rec.get("horizon") or {}
    f = rec.get("features") or {}
    flags = [x for x in (rec.get("validation_flags") or []) if x]
    why = flags[0] if flags else "the model returned no usable prediction"
    lines = [
        f"⚠️ <b>{_esc(rec.get('symbol') or '?')} · {_esc(hz.get('label') or '?')}"
        f" — NO PREDICTION</b>",
        _esc(why),
    ]
    spot = f.get("spot")
    if spot is not None:
        lines.append(f"spot was {_esc(spot)}; nothing was forecast, scored or "
                     f"traded from this run")
    if (rec.get("report_markdown") or "").strip():
        lines.append("the model's written read is in the dashboard and the "
                     "record — it is not graded and is not a trade")
    return "\n".join(lines)


def _action_line(rec: dict, action: str | None) -> str:
    """The first line of the message: what to DO, before anything to read.

    The trader's question is "should I trade this read?", and until 2026-12-28
    the answer sat on line three under the symbol/clock header and a
    calibration warning — and on a SKIP the words "NO TRADE" appeared a third
    time inside the ticket. One line, imperative, no figures: the figures that
    justify it are underneath, and a first line that has to be qualified is not
    an answer."""
    sym = _esc(rec.get("symbol"))
    if action == "SKIP":
        return "⏸ <b>DO NOTHING</b> — no trade on this read"
    if action in ("CALL", "PUT"):
        # no strike here: the ticket's first line names the contract a line
        # below, and a strike on both reads as two different recommendations
        glyph = "📈" if action == "CALL" else "📉"
        return f"{glyph} <b>TRADE {action} {sym}</b>"
    return f"❓ <b>NO VERDICT</b> — {sym}, direction only, no options trade"


def fmt_prediction(rec: dict, stats: dict | None = None) -> str:
    # A record whose prediction failed to parse is not a prediction. Left to
    # run the normal path it rendered as "→ —", "point None", and a 1σ corridor
    # of ±0.0 pts — a message that looks like a verdict and carries none, and
    # on 2026-12-25 12:28 ET it went to the chat exactly like that (record
    # ^XSP_20261225_122817, message 53). Say what happened instead.
    if not rec.get("prediction"):
        return fmt_prediction_failed(rec)

    p = rec.get("prediction") or {}
    snap = rec.get("snapshot_at_analysis") or {}
    f = rec.get("features") or {}
    hz = rec.get("horizon") or {}
    nv = rec.get("news_velocity") or {}
    target = (hz.get("target_et") or "")[11:16]
    arrow = {"up": "↑", "down": "↓"}.get(p.get("direction"), "→")
    cd = _countdown(hz.get("target_et") or "")

    # the verdict, ONCE: stored on the record, or derived. Every line that
    # depends on the verdict (coin-flip qualifier, tradeable tag) reads this
    # one source — the message cannot contradict its own answer.
    sig = rec.get("options_signal")
    if sig is None:
        try:
            from . import options as options_mod
            sig = options_mod.evaluate(
                rec, open_pos=options_mod._open_position(rec.get("symbol")))
        except Exception:
            sig = None
    action = (sig or {}).get("action")
    coin = any("coin flip" in (r or "") for r in ((sig or {}).get("reasons") or []))
    if not coin and p.get("prob_up") is not None:
        try:
            coin = abs(float(p.get("prob_up")) - 0.5) <= 0.05
        except (TypeError, ValueError):
            coin = False

    prob_txt = ""
    if p.get("prob_up") is not None:
        prob_txt = f" · P(up) <b>{int(float(p.get('prob_up'))*100)}%</b>"
        conf = (p.get("confidence") or "").lower()
        if conf:
            prob_txt += f" <i>({conf[:3]})</i>"
        raw_p = p.get("prob_up_raw")  # show the sampled value when smoothed
        if raw_p is not None and abs(float(raw_p) - float(p.get("prob_up"))) > 1e-9:
            prob_txt += f" <i>(raw {int(float(raw_p)*100)}%)</i>"
    dirn = (p.get("direction") or "").upper()
    # header says the clock ONCE: close labels already name it ("today's
    # close (13:00 ET)"), intraday labels don't and get the target appended;
    # an "in N min" label plus a countdown reads as noise, so skip the cd
    label = hz.get("label", "")
    head = f"🎯 <b>{_esc(rec.get('symbol'))} · {_esc(label)}</b>"
    if target and target not in label:
        head += f" → {target} ET"
    if cd and not label.startswith("in "):
        head += f" {cd}"
    # THE TICKET FIRST: direction → bid → exit is the trader's order of
    # questions; the analyst context (raw read, point, corridor, vol, bands)
    # follows it. A SKIP line carries the gates + the price of overriding —
    # never a "lean SIDE" to override WITH.
    if stats is None:
        from . import scoring
        try:
            stats = scoring.calibration_stats()
        except Exception:
            stats = {}
    # THE ACTION FIRST. Everything under it earns its place by helping the
    # trader act on that one line; nothing under it is there to be read.
    lines = [_action_line(rec, action), head]
    # The calibration warning stays ABOVE the ticket — being read before the
    # numbers it discounts is its entire job — but it is one line now instead of
    # two sentences, and it used to be the last line of the message.
    below_naive = _is_below_naive(stats or {})
    if below_naive:
        lines.append(_naive_warning(stats or {}))
    # Question 1 — which way. Before the ticket, because the ticket's side is
    # only readable against the probability that produced it.
    lines.append(f"{arrow} <b>{dirn or '—'}</b>" + prob_txt
                 + (" <i>(coin flip — no directional edge)</i>" if coin else ""))
    # On the DAY analysis the ticket IS the message's headline: direction →
    # bid → exit, before any of the analyst context. On an intraday slot it
    # is not — a 30-minute call is a timing aid, not a trade plan, and
    # printing a full ticket under every slot would train the trader to
    # ignore it.
    if _is_day_horizon(rec):
        try:
            from . import ticket as ticket_mod
            lines.append(fmt_ticket(ticket_mod.build(rec.get("symbol") or "")))
        except Exception:
            pass  # the ticket is an addition; the prediction still goes out
    # Questions 2 and 3 — what to bid and when to sell — are the ticket. On a
    # SKIP the action line above already said "do nothing", so the ticket's own
    # "NO TRADE · SKIP" header would repeat it a line later; the gates and the
    # price of overriding are the part worth printing.
    try:
        from . import options as options_mod
        v = options_mod.verdict_line(rec, with_header=(action != "SKIP"))
        if v:
            lines.append(v)
    except Exception:
        pass
    spot = snap.get("spot")
    day_chg = f.get("change_pct_from_prev_close")
    sig_pct = snap.get("sigma_pct")
    point_line = f"point <b>{p.get('point_prediction')}</b> · spot {spot}"
    if day_chg is not None:
        point_line += f" ({day_chg:+.2f}% day)"
    lines.append(point_line)
    # the tradeable number: 1-sigma expected-move corridor in points.
    # The tag follows the VERDICT: a corridor is a bound, not advice — printing
    # "tradeable" above a SKIP contradicts the message's own answer.
    if spot is not None and sig_pct is not None:
        try:
            pts = float(spot) * float(sig_pct) / 100.0
            tag = " ← tradeable" if action in ("CALL", "PUT") else ""
            lines.append(f"1σ <b>[{float(spot) - pts:.1f}, {float(spot) + pts:.1f}]</b>"
                         f" ±{pts:.1f} pts{tag}")
        except (TypeError, ValueError):
            pass
    # ---- CUT, 2026-12-28: the annualized-vol read, the 85%/max bands, the
    # session board and the record line. Each was defensible alone and the stack
    # of them was not: the trader's paste of the 13:56 run carried fifteen lines
    # between "what should I do" and the answer, and not one of those four
    # changes the action on any of them. They are still computed — the vol read
    # feeds the post-hoc grade, the bands are validated on the way in, the board
    # is on the dashboard — they are just not pushed at a phone.
    #
    # what STAYS is only what the ticket cannot be read without: the point
    # forecast and the 1σ corridor above, because every exit level the ticket
    # quotes is stated in points against that corridor.
    flags = rec.get("validation_flags") or []
    tail = "validator clean" if not flags else f"validator: {len(flags)} fix{'es' if len(flags) > 1 else ''}"

    # one-line "why" — but only when no gate was printed. On a SKIP the gates
    # ARE the why, and the news burst they name was appearing twice in one
    # message ("gate ~ news burst 11/60min · 10 sources", then again under why:).
    if action != "SKIP":
        why_bits = []
        # the same dedupe on the trade branch: a WAIVED news gate is printed by
        # the ticket, and the 12:01 run named the same burst in both places
        gated = " ".join(str(x) for x in
                         ((sig or {}).get("reasons") or [])
                         + ((sig or {}).get("waived") or []))
        verdict = (nv.get("verdict") or "").split("—")[0].strip()
        if verdict and "news" not in gated.lower():
            why_bits.append(_esc(verdict[:60]))
        fa = (rec.get("signals") or {}).get("futures_anchor")
        if fa:
            m = re.search(r"([+-][\d.]+)%", fa)
            if m:
                why_bits.append(f"futures {m.group(1)}%")
        why_bits.append(tail)
        lines.append("why: " + " · ".join(why_bits))
    elif tail != "validator clean":
        # a SKIP still owes the reader the one thing its gates do not carry:
        # that the record the verdict was read off had to be repaired.
        lines.append(f"<i>{_esc(tail)}</i>")

    # The record line repeats the calibration warning's skill figure verbatim,
    # so it prints only when there is no warning above it to repeat.
    if not below_naive:
        rl = _record_line(stats or {})
        if rl:
            lines.append(_esc(rl))
    return "\n".join(lines)


def _is_day_horizon(rec: dict) -> bool:
    """Does this record describe the DAY rather than a 30-minute slot — and
    is it about TODAY?

    The "is it the day" half is features.is_day_horizon, the one test; this
    used to carry its own copy of it and had already drifted from the ticket's.
    The only thing left here is the created-date half, which is specific to
    this caller: an evening "tomorrow's close" run aims at the same bell on a
    different date and is not TODAY's ticket, even though it is a day call."""
    from . import features as features_mod
    if not features_mod.is_day_horizon(rec):
        return False
    try:
        created = datetime.fromisoformat(rec.get("created_at") or "")
    except (TypeError, ValueError):
        return False
    tgt = (rec.get("horizon") or {}).get("target_et")
    try:
        t = datetime.fromisoformat(str(tgt))
    except (TypeError, ValueError):
        return False
    return created.date() == (t.date() if t.tzinfo else t.replace(tzinfo=ET).date())


def fmt_ticket(t: dict) -> str:
    """The DAY ticket as its own Telegram message: direction, the number to
    bid, when to sell — the three questions in the order they are asked.

    Every figure is escaped and every missing figure is a word, never a
    placeholder: in a trading alert an empty field reads as a zero."""
    from . import ticket as ticket_mod

    d = t.get("direction") or {}
    b = t.get("bid") or {}
    x = t.get("exit") or {}
    side = d.get("side")
    glyph = {"CALL": "📈", "PUT": "📉"}.get(side or "", "⏸")
    tradable = bool(t.get("tradable"))

    prob = (f"P(up) <b>{d['prob_up']:.0%}</b>" if d.get("prob_up") is not None
            else "P(up) <i>unknown</i>")
    head = (f"{glyph} <b>DAY TICKET · {_esc(t.get('symbol'))}</b> — "
            f"<b>{_esc(side or 'NO DIRECTION')}</b> · {prob}")
    if d.get("source"):
        head += f" <i>({ _esc(d['source'])})</i>"
    lines = [head]

    # 1 — why this side
    slots = d.get("slots") or {}
    why = []
    if slots.get("done"):
        why.append(f"{slots['done']} slot{'s' if slots['done'] != 1 else ''} "
                   f"done ({slots.get('up', 0)}↑/{slots.get('down', 0)}↓)")
    if d.get("expected_move_pct") is not None:
        why.append(f"1σ {d['expected_move_pct']:.2f}%")
    if d.get("vix1d") is not None:
        why.append(f"VIX1D {d['vix1d']:.0f}%")
    if why:
        lines.append("　<i>" + " · ".join(_esc(w) for w in why) + "</i>")
    for r in (d.get("reasons") or [])[:2]:
        lines.append("　⚠️ " + _esc(r))

    # 2 — the number to bid
    if b.get("action") == "quote":
        lines.append(
            f"💵 <b>BID</b> work a limit at <b>${b['limit_x100'] / 100:.2f}</b>"
            f" (${b['limit_x100']} per contract) — mid ${b['mid_x100'] / 100:.2f}, spread {b.get('spread_pct')}% "
            f"<i>(never above ${b['never_above_x100'] / 100:.2f})</i>")
        lines.append(f"　{_esc(b.get('expiry'))} <b>{_esc(b.get('strike'))}"
                     f"{(side or 'C')[0]}</b> · quoted {_esc(_hhmm(b.get('quoted_at')))}")
    else:
        lines.append("💵 <b>BID</b> " +
                     _esc((b.get("reasons") or ["no quote"])[0]))

    # 3 — when to sell
    if x.get("action") == "plan" and x.get("limit_x100") is not None:
        out_by = _esc(x["out_by"])
        if x.get("out_by_date") and x["out_by_date"] != ticket_mod.now_day(t):
            out_by += f" {_esc(x['out_by_date'][5:])}"
        lines.append(
            f"🔔 <b>SELL</b> at <b>${x['tp_value_x100'] / 100:.2f}</b> when "
            f"spot ≥ {_esc(x['take_profit'])} · <b>CUT</b> at "
            f"${x['cut_value_x100'] / 100:.2f} when spot ≤ {_esc(x['cut'])} · "
            f"OUT BY {out_by}")
        lines.append(
            f"　win <b>${x['profit_x100']}</b> / lose "
            f"${x['loss_x100']} per contract ({_esc(x['reward_risk'])}:1) · "
            f"breakeven {_esc(x['breakeven_move'])} pts")
        lines.append(
            f"　<i>worst case −${x['max_loss_x100']} per contract "
            f"(the ask + commission) — "
            f"not risk free</i>")
    elif x.get("action") == "plan":
        lines.append(f"🔔 <b>EXIT</b> at {_esc(x['take_profit'])} · cut "
                     f"{_esc(x['cut'])} · out by {_esc(x['out_by'])} "
                     f"<i>(no contract quote — index points only)</i>")
    else:
        lines.append("🔔 <b>EXIT</b> " +
                     _esc((x.get("reasons") or ["no plan"])[0]))

    if not tradable:
        lines.append("🚫 <b>NOT TRADEABLE</b> — " +
                     _esc("; ".join(t.get("reasons") or [])[:220]))
    return "\n".join(lines)


def _hhmm(iso) -> str:
    """'2026-12-23T18:00:00+00:00' → '13:00 ET'. Empty string on anything
    else — a stale quote's timestamp is worth less than no timestamp."""
    try:
        from datetime import datetime as _dt
        d = _dt.fromisoformat(str(iso))
        if d.tzinfo is not None:
            d = d.astimezone(ET).replace(tzinfo=None)
        return d.strftime("%H:%M ET")
    except Exception:
        return ""


def notify_prediction(record: dict, file_path) -> None:
    """Send the 🎯 message and write its message_id + chat back into the
    record so grading can reply-thread to it in the same chat later.

    NON-daemon thread on purpose: short-lived script runners (the intraday
    predictor) exit right after analyze() returns, and daemon threads get
    killed mid-send — the prediction stored but the message never went out.
    A non-daemon thread lets the process finish delivery before exiting."""
    def _run():
        try:
            from . import atomicio, watchlist
            symbol = record.get("symbol", "")
            chat = watchlist.chat_for(symbol)
            msg_id = _send_ret(fmt_prediction(record), chat_id=chat)
            if msg_id:
                # This used to be open()/read() + open(w)/write() from a
                # background thread, racing _store() and the 30-min scoring
                # pass over the same file — the exact truncation atomicio was
                # introduced to prevent (f9a8e49). update_json holds the lock
                # across the read-modify-write, so the message id lands or the
                # record is untouched; it never lands half-written.
                def _stamp(rec):
                    if not isinstance(rec, dict):
                        return rec
                    rec["telegram_message_id"] = msg_id
                    if chat:
                        rec["telegram_chat_id"] = str(chat)
                    return rec

                atomicio.update_json(file_path, _stamp, {})
        except Exception:
            pass
    threading.Thread(target=_run, daemon=False).start()


def lookup_message_id(symbol: str, target_et: str) -> tuple[int | None, str | None]:
    """Find the stored record for (symbol, target_et).

    Returns (telegram_message_id, telegram_chat_id) — either may be None."""
    from . import scoring
    try:
        for fp in sorted(config.DATA_DIR.glob("*.json"), reverse=True):
            if scoring.is_state_file(fp.name):
                continue
            try:
                rec = json.loads(fp.read_text())
            except Exception:
                continue
            if (isinstance(rec, dict) and rec.get("symbol") == symbol
                    and (rec.get("horizon") or {}).get("target_et") == target_et):
                mid = rec.get("telegram_message_id")
                cid = rec.get("telegram_chat_id")
                return (int(mid) if mid else None), (str(cid) if cid else None)
    except Exception:
        pass
    return None, None


def fmt_grade(s: dict, stats: dict | None = None) -> str:
    mark = "✓" if s.get("in_85") else "✗"
    dmark = _mark(s.get("direction_hit")) if s.get("direction_hit") is not None else ""
    # explain a deadband miss: "dir ✗" on a 0.003% move means the tape was
    # flat, not that the sign was wrong — say so beside the mark
    if dmark == "✗" and s.get("actual_dir") == "flat":
        dmark += " (flat tape)"
    err = s.get("point_error_pct")
    target = (s.get("target_et") or "")[11:16]
    # The headline glyph has to answer the question the trader is actually
    # asking — "was I right?" — and "was I right" is two questions here: did
    # the close land in the band, and did the side agree with the tape. A bare
    # ✅ keyed off in_85 alone marked a call ✅ while the very next line said
    # the direction was wrong and the lean as a trade lost $210/ct. The band is
    # the easier of the two to hit on a 0.1%-move day, so ✅ meant little.
    band_ok = bool(s.get("in_85"))
    dir_ok = s.get("direction_hit")
    if dir_ok is None:
        glyph = "📊"                      # graded, direction not adjudicated
    elif band_ok and dir_ok:
        glyph = "✅"
    elif band_ok or dir_ok:
        glyph = "◐"                       # split: one of the two
    else:
        glyph = "❌"
    head = f"{glyph} <b>GRADED {_esc(s.get('symbol'))}"
    if s.get("horizon"):
        head += f" · {_esc(s.get('horizon'))}"
    # fmt_prediction guards this with `target not in label`; the grade head
    # never got the guard and printed "today's close (13:00 ET) → 13:00 ET".
    if target and target not in (s.get("horizon") or ""):
        head += f" → {target} ET"
    lines = [head + "</b>"]
    # the predicted point is recoverable from the entry: actual + point_error
    if s.get("point_error") is not None and s.get("actual"):
        lines.append(f"pred <b>{s['actual'] + s['point_error']:.2f}</b> → actual"
                     f" <b>{s['actual']}</b>"
                     + (f" ({err:+.3f}%)" if err is not None else ""))
    bits = [f"band {mark}"] + ([f"dir {dmark}"] if dmark else [])
    lines.append(" · ".join(bits))
    if s.get("lean_pnl_usd") is not None:
        # the counterfactual a trader reads: the lean taken as a trade, net of
        # round-trip cost, under the endpoint exit rule (TP/SL/time stop)
        lines.append(f"📗 lean {s.get('lean_side')} as trade: <b>{s['lean_pnl_usd']:+.0f}$/ct</b>"
                     f" net · exit: {s.get('lean_exit')}")
    diag = ", ".join(c["cause"] for c in (s.get("diagnosis") or []))
    if diag:
        lines.append(f"why: <i>{_esc(diag)}</i>")
    heals = s.get("self_healing") or {}
    known = [k for k in ("band", "sigma", "prob") if heals.get(k)]
    extra = [k for k in heals if k not in ("band", "sigma", "prob", "drift")]
    if known or extra:
        # one controller update per line — the field screenshot showed three
        # glued by "; " into an unreadable paragraph
        lines.append("🧠 <i>self-healing:</i>")
        for k in known:
            txt = str(heals[k]).replace(" -> ", " → ")
            lines.append(f"  {_HEAL_ICON[k]} {_esc(txt)}")
        for k in extra:
            lines.append("  · " + _esc(str(heals[k]).replace(" -> ", " → ")))
    drift = (s.get("self_healing") or {}).get("drift")
    if drift and "REGIME" in str(drift):
        lines.append(f"⚠️ <b>{_esc(drift)}</b>")
    rl = _record_line(stats or {})
    if rl:
        lines.append(_esc(rl))
    return "\n".join(lines)


def fmt_morning_brief(q: dict, sig_bits: list, rec_json: dict | None,
                      headlines: list, stats: dict | None = None) -> str:
    """q: dict with symbol/prev_close/es_note/vix. rec_json: LLM recommendation."""
    lines = [f"🌅 <b>Morning brief · {_esc(q.get('date'))}</b> — {_esc(q.get('symbol'))}"]
    lines.append(_esc(q.get("context_line")))
    if rec_json:
        arrow = {"up": "↑", "down": "↓"}.get(rec_json.get("direction"), "→")
        conf = rec_json.get("confidence_pct")
        # step 1 of the day, honestly labelled: a pre-market lean is a lean —
        # it becomes a trade only when a slot's gates clear it below
        lines.append(f"pre-market lean: <b>{arrow} {_esc(str(rec_json.get('direction','')).upper())}</b>"
                     + (f" ({conf}%)" if conf else "")
                     + " — a read, not a trade signal")
        if rec_json.get("thesis"):
            lines.append(f"thesis: {_esc(str(rec_json['thesis'])[:90])}")
        rng = rec_json.get("close_range")
        if isinstance(rng, list) and len(rng) == 2:
            # The one LLM-derived field in this block that was not escaped.
            # Messages go out in HTML parse mode: an unescaped "<" is a
            # parse error that drops the whole push, not just the field.
            lines.append(f"close range est: {_esc(str(rng[0]))} – {_esc(str(rng[1]))}")
        cats = rec_json.get("catalysts") or []
        if cats:
            lines.append("catalysts: " + " · ".join(_esc(str(c)[:45]) for c in cats[:3]))
        # the contract between tool and trader: what would make today tradeable
        lines.append("gates for a trade: P(up) ≥60%/≤40% · move ≥ cost floor · "
                     "no burst/event · real-chain cost clears — else NO TRADE")
    # Named, because unnamed they landed as bare lines between the gates and
    # the headlines and read as part of the pre-market lean block.
    if sig_bits:
        lines.append("market signals:")
        for bit in sig_bits:
            lines.append("  · " + _esc(bit))
    if headlines:
        lines.append("headlines:")
        for h in headlines[:4]:
            lines.append("  • " + _esc(str(h)[:80]))
    rl = _record_line(stats or {})
    if rl:
        lines.append(_esc(rl))
    return "\n".join(lines)


def fmt_close_summary(quote_bits: list, today_scored: list, stats: dict,
                      heal: dict, paper: dict | None = None) -> str:
    lines = ["🌇 <b>Close summary</b>"]
    for b in quote_bits:
        lines.append(_esc(b))
    if today_scored:
        lines.append(f"today's calls: {len(today_scored)} graded")
        for s in today_scored:
            mark = "✓" if s.get("in_85") else "✗"
            err = s.get("point_error_pct")
            dmark = _mark(s.get("direction_hit")) if s.get("direction_hit") is not None else ""
            if dmark == "✗" and s.get("actual_dir") == "flat":
                dmark += " (flat)"
            lines.append(
                f"{'✓' if s.get('in_85') else '✗'} {_esc(s.get('symbol'))} {_esc(s.get('horizon'))}: "
                f"{s.get('actual')}" + (f" ({err:+.3f}%)" if err is not None else "")
                + f" band {mark}" + (f" dir {dmark}" if dmark else ""))
            diag = ", ".join(c["cause"] for c in (s.get("diagnosis") or []))
            if diag:
                lines.append(f"    <i>{_esc(diag[:70])}</i>")
    # the override ledger: what today's verdicts would have NETTED if taken
    # anyway, scored under the same endpoint rule as the live grades. This is
    # the discipline report — the only P&L number that matters on a no-trade
    # day, and it is honest in BOTH directions: a net the ledger would have
    # won says so, instead of hiding behind "no edge".
    over = [s for s in today_scored if s.get("lean_pnl_usd") is not None]
    if over:
        net = sum(int(s["lean_pnl_usd"]) for s in over)
        lines.append("overriding today's verdicts (scored):")
        for s in over:
            t = (s.get("target_et") or "")[11:16]
            lines.append(f"  {t or '?'} lean {s.get('lean_side')} → "
                         f"{int(s['lean_pnl_usd']):+d}$/ct ({s.get('lean_exit')})")
        # The lines above are each one contract on one call. The net is the
        # sum across the day's calls — different horizons, different strikes,
        # never held at the same time — so calling it "$/ct" claims a per-
        # contract result that no single trade produced.
        if len(over) > 1:
            lines.append(f"  summed across {len(over)} calls "
                         f"<i>(not one position)</i>")
        if net < 0:
            lines.append(f"net {net:+d}$ — skipping won by ${-net} per contract "
                         f"of each call")
        elif net > 0:
            lines.append(f"net {net:+d}$ — overriding would have won today")
        else:
            lines.append("net $0 — the tape paid neither side")
    if paper and paper.get("closed"):
        wr = paper.get("win_rate")
        lines.append(
            f"📗 paper loop: {paper['closed']} closed · "
            + (f"win {wr*100:.0f}% · " if wr is not None else "")
            + f"total {paper.get('total_pnl')} · n≥{paper.get('min_sample', 30)} before real money")
    if stats.get("n"):
        skill = stats.get("skill_vs_naive")
        # every rate as a percentage: "dir 0.222" beside "skill -45%" read as
        # two different kinds of number
        lines.append("record: n=" + str(stats["n"])
                     + (f" · MAE {stats.get('mae_pct')}%" if stats.get("mae_pct") is not None else "")
                     + (f" · skill {skill*100:+.0f}%" if skill is not None else "")
                     + f" · dir {_pct(stats.get('direction_accuracy'))}"
                     + f" · 85% {_pct(stats.get('band85_hit_rate'))}"
                     + (f" · Brier {stats.get('mean_brier')}" if stats.get("mean_brier") is not None else ""))
    if heal.get("drift_active"):
        lines.append("⚠️ regime drift detected — bands widened until it clears")
    return "\n".join(lines)


def fmt_system_alert(text: str) -> str:
    return f"⚠️ <b>predict</b>\n{_esc(text)}"


def fmt_paper_close(pos: dict, stats: dict | None = None) -> str:
    """📗 paper-position settlement line (score_pass pushes it on grade).
    Handles early exits (TAKE_PROFIT / STOPPED) as well as target maturity."""
    side = pos.get("side", "?")
    emoji = "📈" if side == "CALL" else "📉"
    ret = pos.get("ret_pct")
    mark = "✅" if (pos.get("pnl") or 0) > 0 else "❌"
    reason = pos.get("exit_reason")
    tag = {"TAKE_PROFIT": "🎯 TP", "STOPPED": "🛑 STOP"}.get(reason, "📗")
    # A percentage is not a result. "+62.0% net" on a $1.65 premium is $1.02 a
    # share and "-100.0% net" is the whole premium gone; the trader sizes in
    # dollars, and `pnl` (dollars per share, outlay = premium + friction) was
    # already on the position and simply never printed.
    pnl = pos.get("pnl")
    money = f" · <b>{pnl:+.2f}$/sh</b>" if pnl is not None else ""
    line = (f"{emoji} paper <b>{_esc(side)} {_esc(pos.get('symbol'))}</b> "
            f"{tag} {mark} {ret:+.1f}% net" + money if ret is not None else
            f"{emoji} paper {_esc(side)} {_esc(pos.get('symbol'))} {tag}")
    if reason:
        line += (f"\n{_esc(str(pos.get('spot')))} → {_esc(str(pos.get('actual')))} "
                 f"· mark {_esc(str(pos.get('mark')))} vs prem "
                 f"{_esc(str(pos.get('premium')))} · cost {pos.get('cost_pct')}%")
    else:
        line += (f"\n{_esc(str(pos.get('spot')))} → {_esc(str(pos.get('actual')))} "
                 f"vs prem {_esc(str(pos.get('premium')))}"
                 f" · cost {pos.get('cost_pct')}%")
    if stats:
        line += (f"\nclosed {stats.get('closed')} · W/R {stats.get('win_rate')} "
                 f"· avg {stats.get('avg_ret_pct')}% · n≥{stats.get('min_sample')} "
                 f"before real money")
    return line


# ---------------------------------------------------------------- chat naming

CHAT_CACHE_FILE = config._ROOT / "telegram_chats.json"


def _cache_load() -> dict:
    try:
        c = json.loads(CHAT_CACHE_FILE.read_text())
        return c if isinstance(c, dict) else {}
    except Exception:
        return {}


def _cache_save(cache: dict) -> None:
    try:
        CHAT_CACHE_FILE.write_text(json.dumps(cache, indent=2))
    except Exception:
        pass


def get_chat_info(chat_id, refresh: bool = False) -> dict | None:
    """Resolve a chat id to {chat_id, title, type} via getChat (cached to
    telegram_chats.json). Never raises; None if unresolvable (bad id or the
    bot is not in that chat)."""
    chat_id = str(chat_id or "").strip()
    if not chat_id:
        return None
    cache = _cache_load()
    if not refresh and chat_id in cache:
        return {"chat_id": chat_id, **cache[chat_id]}
    r = _post("getChat", {"chat_id": chat_id})
    if r and r.get("ok"):
        res = r["result"]
        info = {"title": res.get("title") or res.get("first_name") or "",
                "type": res.get("type", "")}
        cache[chat_id] = info
        _cache_save(cache)
        return {"chat_id": chat_id, **info}
    return None


def discover_chats() -> list[dict]:
    """Chats the bot can address: cached ids + recent getUpdates
    conversations, each resolved to a name. Powers the Settings chat picker."""
    ids = list(_cache_load().keys())
    try:
        r = _post("getUpdates", {"limit": 100})
        for u in (r or {}).get("result", []):
            for key in ("message", "channel_post", "my_chat_member"):
                cid = ((u.get(key) or {}).get("chat") or {}).get("id")
                if cid is not None and str(cid) not in ids:
                    ids.append(str(cid))
    except Exception:
        pass
    out = []
    for cid in ids:
        info = get_chat_info(cid)
        if info:
            out.append(info)
    return out


# ---------------------------------------------------------------- fill commands
# The trader-facing side of the bot: fills are recorded under the sender's
# Telegram identity (fills.py owns the store and the loops); every formatter
# here is None-safe — a missing field degrades to "?", never an exception.

def _st(v) -> str:
    """Strike/level as a short string; '?' when absent."""
    try:
        return f"{float(v):g}"
    except (TypeError, ValueError):
        return "?"


def _money(v, signed: bool = False) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "?"
    return f"{v:+.2f}" if signed else f"{v:.2f}"


def fetch_updates(offset: int | None = None, limit: int = 100) -> list[dict]:
    """Recent updates WITHOUT acking the offset — fills.poll_fills owns the
    ack (its poll_state table survives restarts, so a restart never
    reprocesses and discover_chats' offset-free call stays harmless).
    timeout=0: short poll on the live loop's 15s tick. Never raises."""
    try:
        payload: dict = {"limit": limit, "timeout": 0}
        if offset:
            payload["offset"] = int(offset)
        r = _post("getUpdates", payload)
        return (r or {}).get("result") or []
    except Exception:
        return []


def fmt_help() -> str:
    return (
        "📟 <b>fill commands</b> — your fills are tracked under your name\n"
        "· <code>fill CALL 744 @1.75 3ct</code> — record an entry, get YOUR sell/cut\n"
        "· <code>sell CALL @2.60</code> — close your open fills at your price (realized)\n"
        "· <code>pos</code> — open recs + your open fills\n"
        "· <code>help</code> — this list\n"
        "symbol optional (^XSP default) · price wants decimals or &lt;50 · ct defaults to 1\n"
        "in groups: reply to one of my messages, or send /fill /sell /pos"
    )


def fmt_reject(why: str) -> str:
    return f"⚠️ not recorded — {_esc(why)}\n{fmt_help()}"


def fmt_fill_ack(res: dict) -> str:
    """✅ entry recorded + the reporter's OWN exit numbers: their entry ±
    delta×1σ gain, where delta is their strike's solved delta when the chain
    allows it and ATM 0.5 as the LABELED fallback (an OTM fill must not be
    quoted the ATM basis — it would overstate the gain)."""
    f = res.get("fill") or {}
    n = res.get("numbers")
    lines = [f"✅ <b>fill recorded</b> · {_esc(f.get('from_name') or 'trader')}"
             f" · {_esc(f.get('side') or '?')} {_st(f.get('strike'))}"
             f" @${_money(f.get('entry'))}/sh ×{f.get('ct') or 1}ct"]
    if n:
        basis = ("ATM Δ0.5 basis" if n.get("atm_basis")
                 else f"Δ{n.get('delta')} (your strike)")
        lines.append(f"🎫 your numbers: sell ≥ ${_money(n.get('sell'))}/sh · "
                     f"cut ≤ ${_money(n.get('cut'))}/sh — gain = {basis} × 1σ move")
    pos = res.get("pos") or {}
    tgt = (pos.get("target_et") or "")[11:16]
    if tgt:
        lines.append(f"rec plan: out {tgt} ET · TP {_st(pos.get('exit_target'))}"
                     f" · cut {_st(pos.get('exit_stop'))} (spot levels)")
    return "\n".join(lines)


def fmt_exit_ack(res: dict) -> str:
    """✅ sells recorded — REALIZED P&L at the reporter's own prices."""
    closed = res.get("closed") or []
    lines = [f"✅ <b>sell recorded</b> — {len(closed)} fill(s) closed"]
    for r in closed[:6]:
        pnl = r.get("realized_pnl")
        mark = "✅" if (pnl or 0) >= 0 else "❌"
        lines.append(f"· {_esc(r.get('side') or '?')} {_st(r.get('strike'))}"
                     f" @${_money(r.get('entry'))} → ${_money(r.get('exit_price'))}"
                     f" ×{r.get('ct') or 1}ct · {mark} {_money(pnl, signed=True)}$")
    lines.append(f"<b>realized total: {_money(res.get('total_pnl'), signed=True)}$</b>")
    return "\n".join(lines)


def fmt_pos(snap: dict) -> str:
    """📊 pos answer: open recs + this reporter's open fills with their live
    sell/cut levels."""
    lines = ["📊 <b>positions</b>"]
    recs = snap.get("recs") or []
    if recs:
        lines.append("open recs:")
        for r in recs[:5]:
            tgt = (r.get("target_et") or "")[11:16]
            lines.append(f"· {_esc(r.get('side') or '?')}"
                         f" {_esc(r.get('symbol') or '?')} {_st(r.get('strike'))}"
                         f" → out {tgt or '?'} ET · TP {_st(r.get('exit_target'))}"
                         f" · cut {_st(r.get('exit_stop'))}")
    else:
        lines.append("no open recs — the next :00/:30 slot brings the next verdict")
    mine = snap.get("fills") or []
    if mine:
        lines.append("your open fills:")
        for f in mine[:8]:
            line = (f"· {_esc(f.get('side') or '?')} {_st(f.get('strike'))}"
                    f" @${_money(f.get('entry'))}/sh ×{f.get('ct') or 1}ct")
            n = f.get("numbers")
            if n:
                line += (f" · sell ≥ ${_money(n.get('sell'))}"
                         f" · cut ≤ ${_money(n.get('cut'))}")
            lines.append(line)
    else:
        lines.append("your open fills: none — "
                     "<code>fill CALL 744 @1.75 3ct</code> to record one")
    return "\n".join(lines)


def fmt_user_rows(rows: list[dict] | None) -> str:
    """👥 reporter P&L lines for a settlement: REALIZED once they reported
    the sell, REFERENCE (system exit value − their real entry) while open,
    open while the position is still live. '' when nobody reported."""
    if not rows:
        return ""
    out = ["👥 reporters:"]
    for r in rows[:8]:
        name = _esc(r.get("from_name") or "trader")
        base = (f"· {name} {_esc(r.get('side') or '?')} {_st(r.get('strike'))}"
                f" @${_money(r.get('entry'))}")
        if r.get("kind") == "realized":
            out.append(f"{base} → ${_money(r.get('exit_price'))}"
                       f" ×{r.get('ct') or 1}ct ·"
                       f" <b>{_money(r.get('realized_pnl'), signed=True)}$</b> realized")
        elif r.get("kind") == "reference":
            out.append(f"{base} ×{r.get('ct') or 1}ct ·"
                       f" {_money(r.get('pnl'), signed=True)}$ ref"
                       f" @${_money(r.get('exit_px'))} — report your sell to realize")
        else:
            out.append(f"{base} ×{r.get('ct') or 1}ct · open")
    return "\n".join(out)


def fmt_sell_alert(pos: dict, rows: list[dict] | None = None,
                   stats: dict | None = None) -> str:
    """📟 SELL directive — the live exit watch's 2-min-cadence answer to
    'will you tell me when to sell': TP/stop touched BEFORE the 30-min pass
    could see it. The spot level is entry-independent (the signal is about
    the underlying); the reporters' lines carry each trader's OWN P&L."""
    reason = pos.get("exit_reason")
    tag = ("🎯 TAKE-PROFIT reached" if reason == "TAKE_PROFIT" else "🛑 STOP hit")
    line = (f"📟 <b>SELL {_esc(pos.get('side') or '?')}"
            f" {_esc(pos.get('symbol') or '?')}</b> — {tag}\n"
            f"spot {_esc(str(pos.get('spot')))} → {_esc(str(pos.get('actual')))}"
            f" · mark {_esc(str(pos.get('mark')))} vs prem"
            f" {_esc(str(pos.get('premium')))}")
    ret = pos.get("ret_pct")
    if ret is not None:
        line += f" · {ret:+.1f}% net (paper basis)"
    if rows:
        line += "\n" + fmt_user_rows(rows)
    return line


def fmt_user_ledger(rows: list[dict] | None) -> str:
    """👥 the daily digest's trader ledger: everything filled today,
    realized / reference / still open. '' when nobody traded — the digest
    then carries no ledger line at all."""
    if not rows:
        return ""
    out = ["👥 <b>traders today</b>"]
    for r in rows[:10]:
        name = _esc(r.get("from_name") or "trader")
        base = (f"· {name} {_esc(r.get('side') or '?')} {_st(r.get('strike'))}"
                f" @${_money(r.get('entry'))} ×{r.get('ct') or 1}ct")
        if r.get("kind") == "realized":
            out.append(f"{base} ·"
                       f" <b>{_money(r.get('realized_pnl'), signed=True)}$</b> realized")
        elif r.get("kind") == "reference":
            out.append(f"{base} · {_money(r.get('pnl'), signed=True)}$ ref"
                       f" @${_money(r.get('exit_px'))}")
        else:
            n = r.get("numbers")
            tail = ""
            if n:
                tail = (f" · open — sell ≥ ${_money(n.get('sell'))}"
                        f" · cut ≤ ${_money(n.get('cut'))}")
            out.append(f"{base} · open{tail}")
    return "\n".join(out)