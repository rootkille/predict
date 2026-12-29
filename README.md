# predict — symbol-input market prediction tool

Short-horizon price prediction for any symbol, using live market data +
headline news, analyzed by a **local LLM (oMLX)**. Built for calibration
analysis — not financial advice.

## Run

```bash
./run.sh
# open http://127.0.0.1:8777
```

Or manually:

```bash
uv run python -m predict.app
```

## Settings for one machine

Copy `env.example` to `.env`. It sets the port, the container name and whether
this machine may use Telegram. `TELEGRAM_ENABLED=false` stops every Telegram
call and cannot be undone from the Settings page.

Never run two copies against the same `predictions/` folder.

## Daily routine: learn from new data without fooling yourself

| When | What happens | Who |
|---|---|---|
| Every 30 min | Finished forecasts are graded once | automatic |
| After the close | Learned corrections move at most 5%, and only after 50 graded forecasts for that timeframe | automatic |
| Friday | Read "Accuracy by timeframe" and the paper results. Change nothing if the label says "Not proven" | you |
| Monthly | Test ONE change on older days, then on newer days it has not seen. Keep it only if it wins on both | you |

"Not proven" stays until 100 direction calls over 20 trading days, with the low
end of the interval above 50% and a smaller error than "price does not change".
If that never happens, drop the direction call and keep the range.

To see the corrected history: `uv run python scripts/migrate_scores.py`
(report only). Add `--apply` with the app stopped to save it; a backup is made.

## Moving to a new environment

The app needs nothing downloaded in advance. Its measured price ranges are in
`src/predict/ranges_table.json`, which ships with the code: commit it. Without
that file the main card shows no time-based ranges.

What git does **not** carry, so copy it by hand if you want to keep it:

| What | Where | If it is missing |
|---|---|---|
| Keys and machine settings | `.env` | copy `env.example` and fill it in |
| Page settings | `settings.json` | defaults are used |
| Forecast history and grades | `predictions/` | the track record starts from zero |

The history behind the tests is optional and is downloaded, not stored in git:

```bash
uv run python scripts/fetch_research_data.py          # needs the Alpaca keys in .env
uv run python scripts/fetch_research_data.py --check  # what is already here
```

It fills `research_data/` and can be stopped and run again. Then:

| Script | Question |
|---|---|
| `backtest_ranges.py --save` | refits the price ranges (uses Yahoo, not this download) |
| `backtest_hybrid.py` | can a blend of models call direction? run with `uv run --with scikit-learn` |
| `backtest_strategies.py` | do common option strategies pay on real prices? |
| `backtest_fed_ranges.py --save` | refits how much Fed days widen the ranges |
| `train_optionflow.py --save` | refits the option part of the paper signal, every quarter, after `backtest_hybrid.py`. Run with `uv run --with scikit-learn` |
| `train_lateday.py --save` | refits the 3:30 PM paper signal, about once a year. Run with `uv run --with scikit-learn` |

The 3:30 PM paper signal also needs `src/predict/lateday_model.json` and
`src/predict/optionflow_model.json` (ship with
the code, commit it) and the Alpaca keys in `.env`. Its record is
`predictions/lateday.json`. It never places an order.


## Container (OrbStack) — the live runtime

Cutover completed 2026-12-24: the container is now the ONLY runtime and the
ONLY scheduler. Nothing predict-related runs on the host anymore (host server
process stopped, launchd plist `com.predict.intraday` booted out + deleted,
all four OpenCode shell automations deleted). The image is just the
environment (Python 3.12 + locked deps + tzdata); the project directory is
bind-mounted at `/app`, so code and state (`predictions/`, scorecard,
`settings.json`, `.env`) stay on the host filesystem where backups reach them.

```bash
docker compose up -d            # start (LAN URL unchanged: :8777)
docker compose logs -f predict  # server + scheduler threads
docker compose restart predict  # after CODE changes (no rebuild needed)
docker compose down             # stop
```

All scheduling lives inside the container:

| Job | When (ET) | Mechanism |
|---|---|---|
| Intraday predictions | :00/:30, 09:30–15:30, trading days | in-app autorefresh thread |
| Scoring pass | every :00/:30, 24/7 | in-app scheduler thread |
| Close digest | 16:15 Mon–Fri | in-app scheduler thread |
| Morning brief | 09:00 Mon–Fri | in-app scheduler thread |

Each batch script carries its own trading-day guard and same-day dedup
marker (`.digest_sent_*`, `.brief_sent_*`), so a restart or late catch-up
can never double-post. oMLX stays on the host, reached via
`host.docker.internal:18000`.

Rollback: `docker compose down`, then `./run.sh` on the host and re-create
the launchd plist + OpenCode automations (all were lock-protected, so
re-enabling them alongside a fresh container start is safe — dedup holds).

Notes:

- `restart: unless-stopped` — a crashed server is back in seconds, and the
  container survives user logout (a user LaunchAgent does not). Enable
  OrbStack's *Start at Login* for reboot resilience.
- Dependency changes (`pyproject.toml` / `uv.lock`) need `docker compose
  build`; code changes only need a restart.

## Usage

- Enter a symbol (`^XSP`, `SPY`, `NVDA`, `^VIX`, …) and a horizon, then **Analyze**.
- Horizon formats: `close` (today 16:00 ET), a clock time like `12:30` or
  `12:30pm`, `tomorrow close`, `1d` / `2d` / `1w` / `1mo`.
- Every prediction is stored as JSON under `predictions/` for later scoring.

## Pipeline

1. **Data** (`data.py`) — yfinance quote + 1mo history, VIX/VIX1D/VVIX/TNX
   proxies, ATM options IV (stocks), Google News RSS headlines (symbol +
   market-wide). All sources fail gracefully and independently.
2. **Features** (`features.py`) — deterministic vol math: horizon sigma from
   the best available vol anchor (ATM IV for stocks, VIX1D/VIX for indices),
   scaled by trading minutes to the horizon; 1σ/2σ bands; trend flags.
   The LLM is forbidden from recomputing these — it must anchor on them.
3. **Context** (`analyze.py`) — briefing assembled: snapshot table, anchors,
   up to 20 deduped headlines.
4. **LLM** (`llm.py`) — oMLX OpenAI-compatible API (port 18000, key `omlx`,
   model auto-detected). System prompt encodes the methodology: event/catalyst
   mapping → vol-anchored ranges → scenario probabilities → max range →
   falsification conditions. Output includes a machine-scorable JSON block.
5. **Storage** — every run saved to `predictions/SYMBOL_timestamp.json`.

## Gated trade ticket (`options.py`)

Every prediction carries a CALL / PUT / SKIP verdict. The verdict is a GATE,
not advice-by-default:

- **Gates** — P(up) outside the coin-flip band (≥ call_min / ≤ put_max),
  1σ move ≥ cost floor, VIX1D cap, no live news burst, no scheduled event in
  the horizon, and — when the live chain is reachable — the 1σ move must
  cover the REAL contract's cost: chain mid × round-trip allowance at ATM
  delta 0.5. The model premium prices a 30-min tenor that no chain sells;
  the nearest tradable XSP contract runs days, so the dollars are priced off
  the actual bid/ask (`data.fetch_chain_slice`, 120s TTL cache, labelled
  "chain — verify w/ broker" everywhere until proven against the broker).
- **On SKIP** the message names every failed gate (`gate ✗ …`, one per line)
  and prices the override (`overriding the SKIP: $X/ct at risk`) — it never
  suggests a "lean SIDE" to override with. The scored counterfactual
  (`scoring.py` lean P&L, same model-premium basis) appears in the grade and
  the 16:15 digest ledger, so the pre-entry price and the post-hoc grade are
  one number.
- **On CALL/PUT** the record carries the full ticket: real bid/ask at the
  strike, a limit instruction derived from the real spread (limit at mid,
  never through the ask, walk ≤ half-spread then pass), the exit plan in
  $/contract (TP = 1σ level, SL = 0.4σ adverse, time stop at target), and
  the at-risk dollars for 1–5 contracts. A tenor-divergence warning fires
  when the chain mid and the model premium disagree materially.
- **News bursts** disclose their composition: count/window, distinct sources,
  and the LLM's own reading (`news_burst_class`: informational vs
  low_information — columns/op-eds count toward the raw trigger). The gate
  still holds on an unverified burst; the reason just stops lying about it.

## Fill tracking + live exit watch (`fills.py`)

The paper loop (`options.py`) tracks the system's hypothetical trade. This
module tracks the traders' ACTUAL ones — per person, under their Telegram
identity:

- **Commands** (message the bot, or `/fill` … in groups): `fill CALL 744
  @1.75 3ct` records an entry and answers with THAT trader's sell/cut
  (their entry ± their strike's solved delta × 1σ move — an OTM fill never
  inherits the ATM 0.5 basis); `sell CALL @2.60` closes at their price
  (REALIZED P&L); `pos` lists open recs + their open fills; `help` the list.
- **Store**: SQLite (`predictions/user_fills.db`, stdlib only) — three
  processes touch it (the app's live loop writes; score_pass / daily_digest
  read), and cross-process push dedup is one atomic `INSERT OR IGNORE`
  (`claim_push`). `paper_positions.json` is untouched; fills reference it by
  (symbol, target_et, created_at).
- **Live loop** (app thread, 15s tick, 09:25–16:30 ET weekdays): poll
  commands every tick; run the exit watch every ~2 min — 📟 SELL directives
  when TP/stop is touched (the 30-min score pass cannot deliver mid-trade
  exits for a 30-min ticket) and 📗 settlements with each reporter's P&L
  line (REALIZED once they reported the sell, REFERENCE until then).
- **Honesty rules**: a fill shows REFERENCE P&L until the user reports
  `sell`; every number is derived (no knobs); a settlement is pushed by
  exactly one process; the poller is offset-acked and persisted (a restart
  never reprocesses) and skips commands older than 24h; nothing here raises
  into the server or the scheduler.

## Config (env vars)

| Var | Default |
|---|---|
| `OMLX_BASE_URL` | `http://localhost:18000/v1` |
| `OMLX_API_KEY` | `omlx` |
| `OMLX_MODEL` | auto-detect from `/v1/models` |
| `PREDICT_HOST` | `0.0.0.0` |
| `PREDICT_TOKEN` | *(unset — no auth)* |

### The port is open on purpose; the API is not

The server binds `0.0.0.0` so the UI is reachable from the LAN. That also makes
every route reachable from the LAN — including `POST /api/settings/calibration/reset`,
`PATCH /api/settings` and `POST /api/analyze`. With `PREDICT_TOKEN` unset,
nothing asks who you are, and the app says so on every boot.

Set `PREDICT_TOKEN` (or Settings → Server access) and every non-loopback
`/api/` request must send it as `X-Predict-Token`. Loopback never needs it, so
the container healthcheck and a local `curl` keep working. The HTML shell is
never gated — a browser that cannot load the page cannot be given the token —
and the UI keeps it in `localStorage` rather than a query string, where it
would land in access logs, history and any `Referer`.

To lock it down completely instead, run with `PREDICT_HOST=127.0.0.1`.

## API

- `POST /api/analyze` `{"symbol": "^XSP", "horizon": "close"}` → full record
- `GET /api/ticket?symbol=` → the day ticket: direction, the number to bid,
  when to sell, and the dollars at risk (premium + measured spread + your
  commission). This is the answer to "what do I do today"; everything else is
  context for it.
- `GET /api/health` → a real probe of the oMLX server, not the configured model
  name. Returns 503 when the model server is unreachable or serving a different
  model than the calibration assumes, and lists quarantined files.
- `GET /api/history?symbol=&limit=` → past predictions, newest first by
  analysis time (not by filename).

## Notes / limitations

- The trading calendar is hardcoded through 2027-12-31 (`config.CALENDAR_THROUGH`).
  Past that, every weekday looks like a normal trading day and the holidays are
  wrong — extend `MARKET_HOLIDAYS`/`HALF_DAYS` before the year runs out, or the
  system will be confidently wrong about December.
- News is Google News RSS — headline-level only, no full articles.
- Sub-hour predictions are mostly the market's own vol pricing; treat the
  LLM's tilt as marginal.
