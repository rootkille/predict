"""FastAPI web UI for the predict tool."""
from __future__ import annotations

import hmac
import json
import os
import pathlib

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict

from . import analyze as analyze_mod
from . import config
from . import data as data_mod
from . import features as features_mod
from . import quality as quality_mod
from . import watchlist as watchlist_mod

INDEX = pathlib.Path(__file__).parent / "static" / "index.html"


def _autorefresh_loop() -> None:
    """Background tick: runs the watchlist's current 30-min slot when due,
    so predictions keep flowing without the UI being clicked. Shares the
    atomic slot lock with the launchd-driven intraday_predict.py — the two
    schedulers can never double-fire (see autorefresh.py)."""
    import time as _time
    from . import autorefresh
    print("[autorefresh] thread started — watchlist slots will self-generate",
          flush=True)
    while True:
        _time.sleep(30)
        try:
            for line in autorefresh.run_due(source="app"):
                print(line, flush=True)
        except Exception as e:
            print(f"[autorefresh] tick failed: {e}", flush=True)


# ---- batch-job scheduler (the container's replacement for the host launchd
# job + OpenCode automations). The intraday predictions self-schedule via the
# autorefresh thread above; these four are calendar batch jobs. Each script
# is standalone and carries its own holiday guard + same-day dedup, so a
# restart or a double-spawn can never double-post.
_BATCH_JOBS = {
    "score":  "scripts/score_pass.py",     # grade due predictions, every :00/:30
    "sync":   "scripts/broker_sync.py",    # mirror ledger -> Alpaca paper, lags score
    "day":    "scripts/day_call.py",       # the session's daily direction call
    "digest": "scripts/daily_digest.py",   # close summary, 16:15 ET Mon-Fri
    "brief":  "scripts/morning_brief.py",  # pre-market brief, 09:00 ET Mon-Fri
    "late":   "scripts/late_day.py",       # paper-only 15:30 signal, 15:31 ET
    "lategrade": "scripts/late_day.py",    # settle it, 16:20 ET
}


def _fired_key(v) -> str | None:
    """A last-fired marker as a comparable string.

    Accepts the datetime/date objects this function used to keep in memory AND
    the strings the persisted state file holds, because a marker that only
    matches the type it was written in is not a marker: after a restart every
    comparison was string != date, which is always true, so every job re-fired
    and the 09:00 brief went to Telegram twice.

    strftime rather than isoformat: the offset moves across a DST boundary, and
    a marker that changes meaning when the clocks do would re-fire a job."""
    from datetime import date as _date, datetime as _datetime
    if v is None:
        return None
    if isinstance(v, _datetime):
        return v.strftime("%Y-%m-%dT%H:%M:%S")
    if isinstance(v, _date):
        return v.strftime("%Y-%m-%d")
    return str(v)


def scheduler_due(now_et, last: dict, running: dict | None = None,
                  day_call_et: str = "09:45") -> list[tuple[str, object]]:
    """Which batch jobs are due at `now_et`, given last-fired markers.

    Pure (no I/O, no clock reads beyond the argument) so the schedule is
    unit-testable. `running` is the scheduler's in-flight job map, passed in
    only so `sync` can wait for `score` to exit; it defaults to empty so the
    schedule stays testable without one.

    Returns [(job, fired_key), ...]:
      score  — every 30-min slot (:00/:30), 24/7; idempotent, grades only
               what is due, so an off-hours run is a cheap no-op
      sync   — after score has run AND exited for the current slot. Mirroring
               a ledger score is still writing would copy a half-graded book,
               so this waits on both the fired-marker and the process exit;
               either condition alone is wrong (the marker fires sync
               mid-pass, the exit says nothing about whether this slot's
               score ever ran). Being a pass behind score is the point: sync
               reports what the simulation decided, never the reverse.
      day    — the session's DAILY direction call, once per calendar day from
               `day_call_et`. This is the prediction that trades: options.
               maybe_open only opens on a record features.is_day_horizon
               accepts, and until this job existed nothing produced one on a
               schedule, so the book was being driven by the 30-minute tape.
               The window is not the guard — autorefresh.run_day_call claims
               the day with a lock and checks in_session(), so a missed
               09:45 still fires later the same session.
      digest — 16:15 ET Mon-Fri, at most once per calendar day
      brief  — 09:00 ET Mon-Fri, at most once per calendar day
      late   — 15:31 to 15:40 ET Mon-Fri: the paper-only 15:30 signal
      lategrade — 16:20 ET Mon-Fri: settle it at the official close
    """
    due: list[tuple[str, object]] = []
    slot = now_et.replace(minute=0 if now_et.minute < 30 else 30,
                          second=0, microsecond=0)
    slot_key = _fired_key(slot)
    if _fired_key(last.get("score")) != slot_key:
        due.append(("score", slot))
    if (_fired_key(last.get("score")) == slot_key
            and "score" not in (running or {})
            and _fired_key(last.get("sync")) != slot_key):
        due.append(("sync", slot))
    if now_et.weekday() < 5:  # Mon-Fri; holidays handled by the scripts' guard
        from . import autorefresh as _ar
        if (now_et.hour, now_et.minute) >= _ar.day_call_hhmm(day_call_et) \
                and _fired_key(last.get("day")) != _fired_key(now_et.date()):
            due.append(("day", now_et.date()))
        if (now_et >= now_et.replace(hour=16, minute=15, second=0, microsecond=0)
                and _fired_key(last.get("digest")) != _fired_key(now_et.date())):
            due.append(("digest", now_et.date()))
        if (now_et >= now_et.replace(hour=9, minute=0, second=0, microsecond=0)
                and _fired_key(last.get("brief")) != _fired_key(now_et.date())):
            due.append(("brief", now_et.date()))
        # the 15:30 paper signal: a late start is a missed day, not a late call
        from . import lateday as _ld
        minute = now_et.hour * 60 + now_et.minute
        today = _fired_key(now_et.date())
        if _ld.WINDOW[0] <= minute < _ld.WINDOW[1] and _fired_key(last.get("late")) != today:
            due.append(("late", now_et.date()))
        if minute >= _ld.GRADE_FROM and _fired_key(last.get("lategrade")) != today:
            due.append(("lategrade", now_et.date()))
    return due


def _scheduler_loop() -> None:
    """Tick every 30s and spawn each due batch job as an isolated subprocess
    (a job crash never takes the server down). Output appends to the job's log
    file under the project root, which is the bind-mounted repo — so logs and
    state stay on the host filesystem like everything else."""
    import subprocess
    import sys
    import time
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from . import atomicio, config
    ET = ZoneInfo("America/New_York")
    root = config.DATA_DIR.parent
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    from . import autorefresh as autorefresh_mod
    print("[scheduler] batch-job thread started — day call "
          f"{autorefresh_mod.DEFAULT_DAY_CALL_ET} · score :00/:30 · "
          "sync after score · digest 16:15 · brief 09:00 (ET)", flush=True)
    # "Which slot has this job already run" used to live in a dict that died
    # with the process. A restart at 09:05 re-ran the 09:00 morning brief and
    # pushed it to Telegram a second time; the digest did the same at 16:20.
    # Persisted, a restart resumes the day instead of replaying it.
    state_file = logs / "scheduler_state.json"
    last: dict = atomicio.read_json_or_default(state_file, {}) or {}
    if not isinstance(last, dict):
        last = {}
    running: dict = {}
    while True:
        time.sleep(30)
        try:
            now = datetime.now(ET)
            # reap: a job that exited non-zero is a job that silently did
            # nothing, and until now the only record of that was in a log
            # nobody reads until the numbers stop arriving.
            for job in list(running):
                rc = running[job].poll()
                if rc is None:
                    continue
                del running[job]
                if rc != 0:
                    print(f"[scheduler] {job} exited {rc} — see the job log",
                          flush=True)
            for job, key in scheduler_due(now, last, running,
                                          autorefresh_mod.DEFAULT_DAY_CALL_ET):
                last[job] = _fired_key(key)     # store the comparable form
                atomicio.write_json(state_file, last)
                script = _BATCH_JOBS[job]
                logfile = (config.DATA_DIR / "scoring_pass.log" if job == "score"
                           else logs / f"{job}.log")
                try:
                    with open(logfile, "a") as lf:
                        running[job] = subprocess.Popen(
                            [sys.executable, script],
                            stdout=lf, stderr=lf, cwd=str(root))
                    print(f"[scheduler] spawned {job} ({now:%H:%M:%S} ET)",
                          flush=True)
                except Exception as e:
                    print(f"[scheduler] spawn {job} failed: {e}", flush=True)
        except Exception as e:
            print(f"[scheduler] tick failed: {e}", flush=True)


def _live_loop() -> None:
    """Live session loop (15s tick, in-session only): poll Telegram fill
    commands every tick; run the exit watch — TP/stop directives + settlement
    pushes with per-reporter P&L — every ~2 min. The 30-min score pass cannot
    deliver mid-trade exits for a 30-min ticket; this can. Every fills.py
    call is guarded and never raises, and settlement pushes are deduped
    cross-process (fills.claim_push), so a boundary double-fire with the
    :00/:30 score pass pushes exactly once."""
    import time as _time
    from datetime import datetime as _dt
    from . import config as config_mod
    from . import fills as fills_mod
    print("[live] fill-poll + exit-watch thread started — session window from "
          "the trading calendar (holidays and half-days included)", flush=True)
    tick = 0
    while True:
        _time.sleep(15)
        try:
            now = _dt.now(fills_mod.ET)
            # Was a hardcoded 9:25–16:30 "weekdays" check. That slept through
            # every holiday, and on a 13:00 half-day it stayed awake for three
            # and a half hours after the bell while never settling the day.
            win = config_mod.session_window_min(now.date())
            if win is None:
                continue
            minutes = now.hour * 60 + now.minute
            if not (win[0] <= minutes <= win[1]):
                continue  # pre-open ready … post-close settle
            fills_mod.poll_fills(now)
            tick += 1
            if tick % 8 == 0:          # ~2 min: exit-watch cadence
                fills_mod.watch_exits(now)
        except Exception as e:
            print(f"[live] tick failed: {e}", flush=True)


def _signalbot_loop() -> None:
    """The XSP paper-trade signal bot's day (spec §6/§7), on the same 30s beat
    as everything else in this container.

    It is a separate timetable from the batch jobs above and does not share
    their locks, because it does not need them: the bot's own claim table
    (signalbot.store.sent_log) is what stops PLAN going out twice, and a
    30-second beat inside one minute is answered by that claim rather than by
    a file lock.

    Three things this thread is deliberately unable to do:

      * Place a real order. signalbot.config.MODES is ("paper",) and the spec
        forbids anything else in v1.
      * Talk to Telegram unless settings.signalbot.notify is on. With it off
        every message is built, logged and readable at /api/signalbot, and
        nothing is sent — which is what a first day of a new engine should get.
      * Trade on a day it cannot read. A feed that fails returns None, rules
        refuses, and the day continues with a DATA WARNING.
    """
    import time as _time
    # Read the switches at startup rather than printing a fixed line. "Off until
    # you turn it on" is wrong the moment they are on, and a log that says the
    # bot is idle while it is trading is worse than no log: the next person to
    # read this container's output will believe it.
    try:
        from . import settings as _st
        _sb = _st.signalbot()
        print(f"[signalbot] thread started — enabled={_sb['enabled']} "
              f"notify={_sb['notify']}", flush=True)
    except Exception as e:
        print(f"[signalbot] thread started — switches unreadable: {e}",
              flush=True)
    while True:
        _time.sleep(30)
        try:
            from .signalbot import run as signalbot_run
            for line in signalbot_run.tick(source="app"):
                print(line, flush=True)
        except Exception as e:
            print(f"[signalbot] tick failed: {e}", flush=True)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    import threading
    _warn_on_open_bind()
    threading.Thread(target=_autorefresh_loop, name="autorefresh",
                     daemon=True).start()
    threading.Thread(target=_scheduler_loop, name="scheduler",
                     daemon=True).start()
    threading.Thread(target=_live_loop, name="live-fills",
                     daemon=True).start()
    threading.Thread(target=_signalbot_loop, name="signalbot",
                     daemon=True).start()
    yield


# --------------------------------------------------------------- API auth

_LOOPBACK = {"127.0.0.1", "::1", "localhost", "testclient"}


def _warn_on_open_bind() -> None:
    """Say out loud, every boot, that the port is open and the API is unlocked.

    The destructive routes — calibration reset, settings patch, options reset —
    have no other protection than the network they sit behind, and the bind was
    widened to 0.0.0.0 on purpose so the UI is reachable from the LAN. A
    one-line note in the container log is the cheapest place to make that a
    fact the operator has actually seen."""
    from . import settings as settings_mod
    host = os.environ.get("PREDICT_HOST", "0.0.0.0")
    if host in ("127.0.0.1", "localhost"):
        return
    if settings_mod.api_token():
        print(f"[auth] bound to {host} — /api/ requires X-Predict-Token "
              f"from non-loopback clients", flush=True)
    else:
        print(f"[auth] WARNING bound to {host} with NO API token — anything "
              f"that can reach port 8777 can reset calibration, rewrite "
              f"settings and trigger analyses. Set PREDICT_TOKEN in .env, or "
              f"PREDICT_HOST=127.0.0.1.", flush=True)


app = FastAPI(title="predict", lifespan=_lifespan)


@app.middleware("http")
async def _require_token(request: Request, call_next):
    """Gate /api/ on a shared secret. Not the HTML shell.

    A browser that cannot load the page has no way to be given the token, so
    the page itself stays open — it is an empty shell with no data in it.
    Everything behind /api/ is the app's state, including the routes that
    delete it."""
    path = request.url.path
    if not path.startswith("/api/"):
        return await call_next(request)
    from . import settings as settings_mod
    want = settings_mod.api_token()
    if not want:
        return await call_next(request)          # unlocked — boot warned about it
    client = request.client.host if request.client else ""
    if client in _LOOPBACK:
        return await call_next(request)
    got = request.headers.get("x-predict-token", "") or ""
    if not got:
        authz = request.headers.get("authorization", "") or ""
        if authz[:7].lower() == "bearer ":
            got = authz[7:].strip()
    # compare_digest on str raises on non-ASCII, which a client can send
    # deliberately; bytes compare does not.
    if got and hmac.compare_digest(got.encode("utf-8", "surrogateescape"),
                                   want.encode("utf-8")):
        return await call_next(request)
    return JSONResponse({"error": "unauthorized — send X-Predict-Token"},
                        status_code=401)


class AnalyzeRequest(BaseModel):
    symbol: str
    horizon: str = "close"
    mode: str = "live"   # "live" (sampled + conditional re-reads) | "audit" (greedy, reproducible)


class WatchlistRequest(BaseModel):
    symbol: str = ""   # required for POST add; ignored on PATCH (path wins)
    horizon: str | None = None
    enabled: bool | None = None
    telegram_chat_id: str | None = None


class SettingsPatch(BaseModel):
    """Any settings section, filtered downstream by settings.WRITABLE.

    This used to name the sections it accepted, which made it a second copy of
    settings.WRITABLE — and the two drifted: `server` and `broker` were missing
    here while present in WRITABLE, so the API-token field and both Alpaca
    switches posted a 200 and were silently discarded. The UI showed checkboxes
    that did nothing, and a trader who set an API token there would have
    believed the API was locked when it was not.

    extra="allow" ends the duplication instead of re-syncing the list: the
    whitelist lives in exactly one place, settings.WRITABLE, which also
    type-checks every key. Unknown sections and keys still reach save() and are
    dropped there, so nothing gains access by being sent."""

    model_config = ConfigDict(extra="allow")


class TelegramTestRequest(BaseModel):
    chat_id: str = ""


class CalibrationResetRequest(BaseModel):
    symbol: str = ""            # "" or "*" = every symbol
    archive_scorecard: bool = False


@app.get("/api/watchlist")
def api_watchlist_list():
    return watchlist_mod.load()


@app.post("/api/watchlist")
def api_watchlist_add(req: WatchlistRequest):
    symbol = req.symbol.strip().upper()
    if not symbol:
        return JSONResponse({"error": "symbol required"}, status_code=400)
    items = watchlist_mod.add(symbol, req.horizon, req.telegram_chat_id or "")
    if req.enabled is not None:
        items = watchlist_mod.set_enabled(symbol, req.enabled)
    return items


@app.patch("/api/watchlist/{symbol}")
def api_watchlist_update(symbol: str, req: WatchlistRequest):
    """Partial edit (Settings page): horizon / enabled / telegram_chat_id."""
    return watchlist_mod.update(symbol, horizon=req.horizon, enabled=req.enabled,
                                telegram_chat_id=req.telegram_chat_id)


@app.delete("/api/watchlist/{symbol}")
def api_watchlist_remove(symbol: str):
    return watchlist_mod.remove(symbol)


@app.get("/", response_class=HTMLResponse)
def index():
    return INDEX.read_text()


def _fail(route: str, e: BaseException) -> JSONResponse:
    """500 without the traceback.

    These routes are bound to 0.0.0.0, so echoing str(e) put local file paths,
    SQL fragments and upstream response bodies in front of anyone who could
    reach the port. The detail still goes to the console, keyed by route."""
    print(f"[api] {route} failed: {type(e).__name__}: {e}", flush=True)
    return JSONResponse({"error": f"{route} failed ({type(e).__name__})"},
                        status_code=500)


@app.post("/api/analyze")
def api_analyze(req: AnalyzeRequest):
    symbol = req.symbol.strip().upper()
    if not symbol:
        return JSONResponse({"error": "symbol required"}, status_code=400)
    horizon = (req.horizon or "close").strip() or "close"
    try:
        # validated BEFORE the run: an unparseable horizon used to fall through
        # to "close in 1 d", so a typo produced a confident prediction for a
        # different question. Now it is a 400 the caller can see.
        features_mod.parse_horizon(horizon)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    try:
        record = analyze_mod.analyze(symbol, horizon,
                                     mode=(req.mode or "live").strip().lower())
        return record
    except Exception as e:
        from . import llm
        if isinstance(e, llm.ModelError):
            return JSONResponse({"error": str(e)}, status_code=503)
        return _fail("/api/analyze", e)


@app.get("/api/history")
def api_history(symbol: str | None = None, limit: int = 20):
    from . import scoring
    out = []
    for _created, f, r in scoring.iter_records(symbol):
        out.append({
            "file": f.name,
            "symbol": r.get("symbol"),
            "horizon": r.get("horizon_input"),
            "target_et": (r.get("horizon") or {}).get("target_et"),
            "created_at": r.get("created_at"),
            "spot": (r.get("snapshot_at_analysis") or {}).get("spot"),
            "prediction": r.get("prediction"),
        })
        if len(out) >= limit:
            break
    return out


@app.get("/api/health")
def health(probe: bool = True):
    """Is the thing that does the thinking actually reachable, right now?

    This used to call llm.detect_model(), which returns the CONFIGURED model
    name from cache without opening a socket whenever OMLX_MODEL is set — so
    the endpoint answered "ok" through a total oMLX outage, and the analysis
    that followed failed 45 seconds later with a different error. A health
    check that cannot fail is not a health check.

    The probe is a real request with a short timeout. It is not cached: the
    whole point is the current state, and it costs one GET to /models.
    """
    from . import atomicio, llm
    out: dict = {"configured_model": llm.config.OMLX_MODEL or None,
                 "base_url": llm.config.OMLX_BASE_URL}
    if not probe:
        out["status"] = "unknown"
        out["probe"] = "skipped"
        return out
    try:
        model = llm.probe_model(timeout=8)
        out.update(status="ok", omlx_model=model, probe="reachable")
    except Exception as e:
        # 503 so a monitoring poll sees it; the body says WHY, because "the
        # model is down" and "the model name is wrong" need different fixes.
        out.update(status="degraded", probe="unreachable",
                   error=f"{type(e).__name__}: {e}"[:300])
        return JSONResponse(out, status_code=503)

    # Listed is not the same as able to answer
    last = llm.LAST_CHAT
    if last["ok"] is False:
        out.update(status="degraded", probe="chat failed",
                   error=f"The last forecast failed at {last['at']}: {last['error']}")
        return JSONResponse(out, status_code=503)

    # Quarantined files are data the app threw away because it could not read
    # it. Nothing else in the UI showed this, so a corrupt settings.json or a
    # truncated record left the app running quietly on defaults.
    corrupted = atomicio.corruption_report()
    if corrupted:
        out["corrupted_files"] = corrupted[-10:]
        out["status"] = "degraded" if out["status"] == "ok" else out["status"]
    return out


@app.get("/api/replay")
def api_replay(symbol: str | None = None, fingerprint: str | None = None,
               limit: int = 50):
    """Deterministic verdict replay (the audit half of "verify me").

    Re-derives the options verdict from a stored record's inputs through the
    CURRENT gates — no LLM call, fully repeatable. `match: true` proves the
    verdict was a faithful function of its inputs; `match: false` surfaces
    pipeline drift (a new event gate / U-factor would trade this old tape
    differently) instead of hiding it. Locate a record by snapshot
    fingerprint, or by the newest record for a symbol."""
    from . import replay as replay_mod, scoring
    # Same two bugs as /api/history had: the file list was sliced before the
    # symbol filter, and "newest" meant "sorts last alphabetically".
    for n, (_created, f, r) in enumerate(scoring.iter_records(symbol)):
        if n >= limit:
            break
        if fingerprint and r.get("snapshot_hash") != fingerprint:
            continue
        result = replay_mod.replay_verdict(r)
        result.update({"file": f.name, "created_at": r.get("created_at"),
                       "symbol": r.get("symbol")})
        return result
    return JSONResponse({"error": "no matching record", "symbol": symbol,
                         "fingerprint": fingerprint}, status_code=404)


@app.post("/api/score")
def api_score():
    """Score all predictions whose horizon has passed."""
    try:
        results = analyze_mod.scoring.score_all()
        return {"scored": results, "stats": analyze_mod.scoring.calibration_stats()}
    except Exception as e:
        return _fail("/api/score", e)


@app.get("/api/calibration")
def api_calibration():
    """Rolling accuracy stats + correction hints."""
    try:
        return analyze_mod.scoring.calibration_stats()
    except Exception as e:
        return _fail("/api/calibration", e)


@app.get("/api/quality")
def api_quality(symbol: str):
    """Data-quality report for a symbol (feed lag, bridging)."""
    try:
        return analyze_mod.quality.full_quality_report(symbol.strip().upper())
    except Exception as e:
        return _fail("/api/quality", e)


@app.get("/api/selfhealing")
def api_selfhealing(symbol: str | None = None):
    """Self-healing controller state: learned scales, drift status, audit log,
    plus the global prob-stabilizer α-tuner. Per-symbol when ?symbol= is
    given (watchlist-aware); the tuner is global by design."""
    try:
        from . import adaptive, tuning
        out = adaptive.summary(symbol)
        try:
            out["tuning"] = tuning.summary()
        except Exception:
            pass
        return out
    except Exception as e:
        return _fail("/api/selfhealing", e)


@app.get("/api/selfhealing/all")
def api_selfhealing_all():
    """Every symbol's controller bucket (Settings page calibration table)."""
    try:
        from . import adaptive
        return adaptive.all_summaries()
    except Exception as e:
        return _fail("/api/selfhealing/all", e)


# ---------------------------------------------------------------- settings page

@app.get("/api/settings")
def api_settings_get():
    """Current settings (token masked — never echoed back)."""
    from . import settings as settings_mod
    return settings_mod.public_view()


@app.patch("/api/settings")
def api_settings_patch(req: SettingsPatch):
    """Apply a whitelisted partial patch; unknown keys ignored."""
    from . import settings as settings_mod
    try:
        settings_mod.save(req.model_dump(exclude_none=True))
        return settings_mod.public_view()
    except Exception as e:
        return _fail("/api/settings", e)


@app.post("/api/settings/telegram/test")
def api_telegram_test(req: TelegramTestRequest):
    """Send a probe message (default chat unless chat_id given)."""
    from . import settings as settings_mod, telegram
    if not settings_mod.tg_enabled():
        return JSONResponse({"error": "Telegram is turned off"
                             + (" on this machine (TELEGRAM_ENABLED=false)"
                                if settings_mod.tg_locked_off() else "")},
                            status_code=409)
    chat = (req.chat_id or "").strip() or settings_mod.tg_default_chat()
    if not chat:
        return JSONResponse({"error": "no default chat configured — set one first"},
                            status_code=400)
    ok = telegram.send("✅ predict — settings test OK", chat_id=chat)
    return {"sent": ok, "chat_id": chat}


@app.get("/api/settings/telegram/chats")
def api_telegram_chats():
    """Chats the bot can address, resolved to names (Settings chat picker)."""
    from . import telegram
    try:
        return {"chats": telegram.discover_chats()}
    except Exception as e:
        return _fail("/api/settings/telegram/chats", e)


@app.get("/api/settings/telegram/resolve")
def api_telegram_resolve(chat_id: str):
    """Resolve one chat id to its name (cached)."""
    from . import telegram
    info = telegram.get_chat_info(chat_id)
    return info if info else JSONResponse({"error": "unresolved"}, status_code=404)


@app.post("/api/settings/calibration/reset")
def api_calibration_reset(req: CalibrationResetRequest):
    """Reset the self-healing controller to neutral priors.
    symbol=''/'*' resets every symbol; archive_scorecard also moves the
    graded history + accuracy log into predictions/archive/ (recoverable)."""
    from . import adaptive, scoring, tuning, settings as _s  # noqa: F401
    try:
        if (req.symbol or "").strip() in ("", "*"):
            syms = list(adaptive.all_summaries().keys()) or [adaptive.DEFAULT_SYMBOL]
            for s in syms:
                adaptive.reset(s)
            tuning.reset()  # global α-tuner back to its neutral prior too
            reset_what = "all"
        else:
            adaptive.reset(req.symbol)
            reset_what = req.symbol.strip().upper()
        archived = []
        if req.archive_scorecard:
            import shutil
            from datetime import datetime
            from zoneinfo import ZoneInfo
            adir = config.DATA_DIR / "archive"
            adir.mkdir(exist_ok=True)
            stamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%d_%H%M%S")
            for f in (scoring.SCORECARD, config.DATA_DIR / "accuracy_log.csv"):
                if f.exists():
                    dest = adir / f"{f.stem}_{stamp}{f.suffix}"
                    shutil.move(str(f), str(dest))
                    archived.append(str(dest.name))
        return {"reset": reset_what, "archived": archived}
    except Exception as e:
        return _fail("/api/settings/calibration/reset", e)


def _lan_ips() -> list[str]:
    import socket
    ips = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip not in ips and not ip.startswith("127."):
                ips.append(ip)
    except Exception:
        pass
    return ips


@app.get("/api/ticket")
def api_ticket(symbol: str):
    """The DAY ticket: direction (CALL/PUT/SKIP) → the number to bid → when
    to sell, in dollars per contract, from the live chain. This is the top
    of the page; the 30-minute slots below it are timing aids, not the plan.

    Never 500s on a missing chain or a missing day record — it downgrades to
    an explicit 'cannot trade this' with the reason, because a ticket that
    invents a price is worse than no ticket."""
    symbol = symbol.strip().upper()
    if not symbol:
        raise HTTPException(status_code=400, detail="symbol is required")
    try:
        from . import ticket as ticket_mod
        return ticket_mod.build(symbol)
    except Exception as e:
        return _fail("GET /api/ticket", e)


@app.get("/api/card")
def api_card(symbol: str = "^XSP", view: str = "day"):
    """The beginner card: one verdict for one timeframe."""
    try:
        from . import card
        return card.build(symbol.strip().upper(), view)
    except Exception as e:
        return _fail("GET /api/card", e)


@app.get("/api/record")
def api_record(symbol: str | None = None):
    """Accuracy per horizon, never pooled."""
    from . import scoring
    return {"rows": scoring.horizon_record(symbol.strip().upper() if symbol else None)}


@app.get("/api/analysis")
def api_analysis(symbol: str):
    """What the market is charging, and whether the app can claim an edge on
    it. Read-only by construction: no Telegram, no broker, no writes.

    This is the panel that answers *should*, which the ticket deliberately
    does not. It composes the ticket rather than re-fetching the chain, and it
    always reports edge_proven=False — the two data investigations behind it
    both came back negative, and a panel that could upgrade itself would be
    claiming an edge it has not measured."""
    symbol = symbol.strip().upper()
    if not symbol:
        raise HTTPException(status_code=400, detail="symbol is required")
    try:
        from . import analysis as analysis_mod
        return analysis_mod.build(symbol)
    except Exception as e:
        return _fail("GET /api/analysis", e)


@app.get("/api/options")
def api_options():
    """Options layer dashboard: settings, paper stats, open positions,
    latest per-symbol verdict."""
    from . import options
    return options.dashboard()


@app.post("/api/options/reset")
def api_options_reset():
    """Wipe the paper-position log (e.g. after retuning thresholds)."""
    from . import options
    options.reset_paper()
    return {"reset": True}


def _last_scheduler_slot(job: str) -> str | None:
    """The slot a batch job last fired on, as the scheduler persisted it, or
    None if it has never run. A missing or unreadable state file is "never
    ran", not an error: the scheduler writes it lazily on the first fire."""
    from . import atomicio, config
    st = atomicio.read_json_or_default(
        config.DATA_DIR.parent / "logs" / "scheduler_state.json", {})
    if not isinstance(st, dict):
        return None
    v = st.get(job)
    return v if isinstance(v, str) else None


@app.get("/api/broker")
def api_broker():
    """Alpaca PAPER wiring status and, when the switch is on, the live paper
    account. Read-only: this endpoint never submits an order, whatever the
    settings say — the write path is a separate switch and a separate call.

    Never returns a key, only its last four."""
    from . import broker
    out = broker.status()
    # When the scheduled mirror last ran, so the Settings page can answer "is
    # it actually doing anything" without anyone opening a log. The scheduler
    # persists its own fired-markers, so this is a read, not a new write path
    # from a subprocess.
    out["auto_sync"] = _last_scheduler_slot("sync")
    if out["enabled"]:
        acct, err = broker.account()
        out["account"] = None if err else {
            "status": acct.get("status"),
            "equity": acct.get("equity"),
            "options_approved_level": acct.get("options_approved_level"),
            "trading_blocklist": acct.get("trading_blocklist"),
        }
        if err:
            out["account_error"] = err
    return out


@app.post("/api/broker/sync")
def api_broker_sync(qty: int = 1):
    """Mirror the simulated paper ledger onto the Alpaca PAPER account: work a
    limit for every open position that has none, flatten every closed one whose
    order is still out. Idempotent, and refused outright unless order placement
    is switched on — a POST that silently did nothing would look like a sync
    that ran."""
    from . import options
    return options.broker_sync(qty=qty)


@app.get("/api/signalbot")
def api_signalbot():
    """The signal bot's state: switches, resolved thresholds, today's levels,
    today's trade, and the messages this process has produced.

    Read-only. It never ticks the bot — the bot runs on its own thread — and
    it never sends: whether a message reaches Telegram is decided by
    settings.signalbot.notify inside the thread, not by anything here."""
    from .signalbot import run
    return run.status()


@app.get("/api/system")
def api_system():
    """Read-only system facts shown on the Settings page."""
    import os
    from . import settings as settings_mod
    info = {
        "host": os.environ.get("PREDICT_HOST", "0.0.0.0"),
        "port": 8777,
        "urls": ["http://localhost:8777"] +
                [f"http://{ip}:8777" for ip in _lan_ips()],
        "omlx_base_url": config.OMLX_BASE_URL,
        "omlx_model": None,
        "data_dir": str(config.DATA_DIR),
        "settings_file": str(settings_mod.SETTINGS_FILE),
        "watchlist_file": str(watchlist_mod.WATCHLIST_FILE),
        "watchlist_count": len(watchlist_mod.load()),
        "telegram": {
            "enabled": settings_mod.tg_enabled(),
            "locked_off": settings_mod.tg_locked_off(),
            "token_set": bool(settings_mod.tg_token()),
            "default_chat": settings_mod.tg_default_chat(),
            "dm_chat": settings_mod.tg_dm_chat(),
        },
    }
    try:
        from . import llm
        info["omlx_model"] = llm.detect_model()
    except Exception as e:
        info["omlx_error"] = str(e)
    try:
        from . import scoring
        info["scored_count"] = len(scoring.load_scorecard())
    except Exception:
        info["scored_count"] = None
    return info


@app.get("/api/accuracy")
def api_accuracy(limit: int = 50):
    """Running accuracy history (from the scheduled scoring passes)."""
    import csv
    log = analyze_mod.config.DATA_DIR / "accuracy_log.csv"
    if not log.exists():
        return {"rows": []}
    try:
        with log.open() as f:
            rows = list(csv.DictReader(f))
        return {"rows": rows[-limit:]}
    except Exception as e:
        return _fail("/api/accuracy", e)


def _infer_market_state(now_et):
    """yfinance fast_info often lacks market_state — fall back to the session
    calendar (half-days + holidays included), not a fixed 9:30-16:00 rule: a
    fixed rule calls 13:05 on a half-day 'REGULAR' and an open market holiday
    a trading day."""
    try:
        from . import session as session_mod
        st = session_mod.market_status(now_et).get("state")
        return {"open": "REGULAR", "pre": "PRE"}.get(st, "CLOSED")
    except Exception:
        # Degraded path only — but a fallback that calls a market holiday a
        # trading day is worse than no fallback, because it looks authoritative.
        from . import config as config_mod
        if not config_mod.is_trading_day(now_et.date()):
            return "CLOSED"
        m = now_et.hour * 60 + now_et.minute
        if config_mod.MARKET_OPEN_MIN <= m < config_mod.session_close_min(now_et.date()):
            return "REGULAR"
        if 4 * 60 <= m < config_mod.MARKET_OPEN_MIN:
            return "PRE"
        if config_mod.session_close_min(now_et.date()) <= m < 20 * 60:
            return "POST"
        return "CLOSED"


@app.get("/api/live")
def api_live(symbol: str):
    """Lightweight real-time snapshot for UI polling (no news, no options, no LLM)."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    symbol = symbol.strip().upper()
    et = ZoneInfo("America/New_York")
    now = datetime.now(et)
    out = {"symbol": symbol, "server_now": now.isoformat(timespec="seconds")}
    try:
        from . import session as session_mod
        out["market_status"] = session_mod.market_status(now)
    except Exception:
        pass
    try:
        q = data_mod.fetch_quote(symbol)
        out.update({
            "price": q.get("last_price"),
            "previous_close": q.get("previous_close"),
            "day_high": q.get("day_high"),
            "day_low": q.get("day_low"),
            "market_state": q.get("market_state") or _infer_market_state(now),
            "change_pct": (round((q["last_price"] / q["previous_close"] - 1) * 100, 3)
                           if q.get("last_price") and q.get("previous_close") else None),
        })
    except Exception as e:
        out["error"] = str(e)
    try:
        h = quality_mod.minute_bars(symbol, period="1d")
        if h is not None and not h.empty:
            last = h.index[-1]
            out["feed_last_bar"] = last.strftime("%H:%M")
            out["feed_lag_min"] = round((now - last).total_seconds() / 60.0, 1)
            out["feed_price"] = round(float(h.Close.iloc[-1]), 2)
    except Exception:
        pass
    # bridge: for symbols Yahoo doesn't stream intraday (indices) the native
    # feed lags by minutes — the header would show that stale print as "the
    # price" while the analysis pipeline anchors on the bridged spot. Expose
    # both (native kept for honesty); the UI shows the bridged one when the
    # feed is stale and labels it with the real bridge note.
    try:
        bp, note = quality_mod.bridged_price(symbol)
        if bp is not None:
            out["bridged_price"] = bp
            out["bridge_note"] = note
    except Exception:
        pass
    return out


def _latest_record(symbol: str):
    from . import scoring
    for f in sorted(config.DATA_DIR.glob("*.json"), reverse=True):
        if scoring.is_state_file(f.name):
            continue
        try:
            r = json.loads(f.read_text())
        except Exception:
            continue
        if isinstance(r, dict) and r.get("symbol") == symbol:
            return r
    return None


@app.get("/api/latest")
def api_latest(symbol: str):
    """Full latest prediction record for a symbol (report included) — boot payload."""
    symbol = symbol.strip().upper()
    rec = _latest_record(symbol)
    return rec if rec else {"symbol": symbol, "prediction": None}


@app.get("/api/session")
def api_session(symbol: str):
    """Session board: the trading day as a slot map — per-slot priced
    corridors (U-shaped sigma ladder), session levels, live 30-min verdicts
    dropped into their slot, and the intraday ✓/✗ scoreboard."""
    symbol = symbol.strip().upper()
    try:
        from . import session as session_mod
        return session_mod.board(symbol)
    except Exception as e:
        return JSONResponse({"symbol": symbol, "error": "lookup failed"}, status_code=500)


@app.get("/api/tracking")
def api_tracking(symbol: str):
    """Latest prediction for a symbol + its score (once graded) — powers the
    live tracking panel so the UI shows progress, not a cold snapshot."""
    symbol = symbol.strip().upper()
    rec = _latest_record(symbol)
    if rec is None:
        return {"symbol": symbol, "prediction": None}
    hz = rec.get("horizon") or {}
    target_s = hz.get("target_et")
    score = None
    try:
        for e in analyze_mod.scoring.load_scorecard():
            if e.get("symbol") != symbol or e.get("target_et") != target_s:
                continue
            # exact record match first: several records can share one target
            # (a manual re-run of a clamped close, for instance) — the panel
            # must grade the record the hero shows, not just the first entry
            # carrying that target. Legacy entries without created_at remain
            # a fallback.
            if e.get("created_at"):
                if e["created_at"] == rec.get("created_at"):
                    score = e
                    break
            elif score is None:
                score = e
    except Exception:
        pass
    snap = rec.get("snapshot_at_analysis") or {}
    # sigma + total horizon length let the UI express the live drift against
    # the target in remaining-time σ ("is +2 pts still realistic?") instead of
    # only against the full-period band
    horizon_minutes = None
    try:
        from datetime import datetime
        from zoneinfo import ZoneInfo
        created = datetime.fromisoformat(rec.get("created_at") or "")
        target = datetime.fromisoformat(target_s or "")
        if created.tzinfo is None:  # stored naive — it's ET wall clock
            created = created.replace(tzinfo=ZoneInfo("America/New_York"))
        horizon_minutes = round((target - created).total_seconds() / 60.0, 1)
    except Exception:
        pass
    return {
        "symbol": symbol,
        "created_at": rec.get("created_at"),
        "target_et": target_s,
        "horizon_label": hz.get("label"),
        "spot_at_analysis": snap.get("spot"),
        "previous_close": snap.get("previous_close"),
        "sigma_pct": snap.get("sigma_pct"),
        "horizon_minutes": horizon_minutes,
        "prediction": rec.get("prediction"),
        "score": score,
        # The bet already on the table, with the levels it exits at. The
        # countdown on this card runs to target_et — the horizon end — which is
        # NOT the same clock as the ticket's "out by" (that one is the session
        # close). A trader watching the hero panel needs the exit levels, and
        # they are stored on the position already, so this costs no network call.
        "position": _open_position_brief(symbol),
    }


def _open_position_brief(symbol: str) -> dict | None:
    """The open paper position for symbol, reduced to what the tracking card
    can show. None-safe: the tracking panel must render with no position."""
    try:
        from . import options as options_mod
        pos = options_mod.open_position(symbol)
    except Exception:
        return None
    if not pos:
        return None
    return {
        "side": pos.get("side"),
        "strike": pos.get("strike"),
        "premium": pos.get("premium"),
        "opened_at": pos.get("opened_at") or pos.get("created_at"),
        "exit_target": pos.get("exit_target"),
        "exit_stop": pos.get("exit_stop"),
        "target_et": pos.get("target_et"),
        "sigma_pct": pos.get("sigma_pct"),
    }


def main():
    import uvicorn
    # 0.0.0.0 so other machines on the LAN can reach the UI (was 127.0.0.1)
    import os
    host = os.environ.get("PREDICT_HOST", "0.0.0.0")
    # PREDICT_LISTEN_PORT is for running without Docker (run.sh sets it). In the
    # container the app stays on 8777 and compose maps PREDICT_PORT to it.
    uvicorn.run(app, host=host,
                port=int(os.environ.get("PREDICT_LISTEN_PORT", "8777")))


if __name__ == "__main__":
    main()
