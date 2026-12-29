# Changes

Base: commit e088393. Tests: 946 pass.

Data: no forecast file is edited. Undo code with git. Undo data by copying the
files back from `predictions/backup_<time>/`.

Existing tests that pinned the old behaviour were updated (tuning after 2-15
results, paper trades without a quote, targets on closed days). Two older tests
failed whenever they ran during market hours; they are fixed too.

Config added: `predict.direction_up_min` 0.55, `predict.direction_down_max`
0.45, `predict.price_max_age_sec` 60. In code: 50 results, 5% a day. These are
cautious starting values, not proven ones.

## Not tested
- The Docker image build and live Yahoo/model data (neither was reachable).
  The full flow was run on simulated prices and a stand-in model.
- Accuracy. Nothing here shows that the forecasts beat a coin flip.

### [P0-1] Past ranges moved with the live price
Status: fixed
Cause found: session.board() rebuilt every row around the last price
Files and functions: session.py board(), _slot_predictions()
Before: 09:30 range centred on 741.30
After: Range as issued, or "not recorded"
Test: test_a_past_row_does_not_move_with_the_live_price (pass)
Effect on scores: none

### [P0-2] Dec 25 was scored
Status: fixed
Cause found: The holiday is in the calendar now, but grading never checked it, so forecasts stored earlier still counted
Files and functions: scoring.py target_was_open(), valid_entries(), score_record()
Before: Dec 25 counted as a market day
After: Closed days and hours excluded
Test: test_only_open_market_targets_count, test_a_holiday_grade_leaves_the_record (pass)
Effect on scores: run scripts/migrate_scores.py to see it on your data

### [P0-3] Direction, chance and target disagreed
Status: fixed
Cause found: The model's own word was kept after later steps changed the probability and the target
Files and functions: validate.py resolve_direction(); analyze.py; options.py; ticket.py; session.py plan_row()
Before: UP 60% with a target below spot
After: One rule on the final chance; a conflict means no direction and no trade
Test: test_no_output_contradicts_itself, test_the_exact_case_from_the_page (pass)
Effect on scores: direction is re-judged by the same rule

### [P0-4] Market IV too low
Status: fixed
Cause found: Yahoo's own IV column was shown as is. App vol also treated a part-day forecast as a full day
Files and functions: options.py market_iv(); analysis.py annualize()
Before: 3.6%
After: 6.6% in the test case. Solved from the quotes on trading time; uses the call/put pair for the index level
Test: test_market_iv_uses_the_trading_clock (pass)
Effect on scores: none

### [P0-5] Risk understated
Status: fixed
Cause found: Model value was labelled 'at risk'. The ticket and Telegram also divided the per-contract loss by 100
Files and functions: options.py max_loss_usd(); ticket.py; telegram.py fmt_ticket(); index.html
Before: $48, and $0.88 style worst cases
After: Ask x 100 + commission, for example $88. No live ask, no trade
Test: test_max_loss_is_the_ask_plus_commission, test_the_page_and_telegram_show_contract_dollars (pass)
Effect on scores: none

### [P0-6] Tuned on tiny samples, counted outcomes twice
Status: fixed
Cause found: The score job and a new analysis can grade the same forecast at the same moment, and both taught the tuner
Files and functions: adaptive.py update(), roll_daily(); tuning.py; scoring.py bias_correction()
Before: 0.89 to 0.61 in an hour
After: Each outcome once; nothing applied before 50; one step of at most 5% a day; 30-minute and longer forecasts learn separately
Test: test_the_same_outcome_counts_once, test_nothing_is_applied_before_fifty_then_five_percent_a_day (pass)
Effect on scores: corrections return to neutral until 50 results

### [P1-1] Brier and hit rate did not fit together
Status: fixed
Cause found: Hit rate used the target's side, Brier used the probability
Files and functions: scoring.py direction_call(), _dir_rate(), _trend()
Before: Two different samples
After: Both use the probability; sample sizes returned. A direction is right if the price moved that way at all, so 50% is a fair yardstick
Test: test_direction_uses_fifty_percent_as_a_fair_yardstick (pass)
Effect on scores: hit rate changes

### [P1-2] Timeframes pooled
Status: fixed
Cause found: One list for every horizon
Files and functions: scoring.py horizon_record(); /api/record
Before: One blended figure
After: One row per timeframe, 95% interval, 'Not proven' label. The old pooled figures remain under Details, labelled as mixed
Test: test_horizons_are_not_pooled_and_reruns_not_counted (pass)
Effect on scores: new table

### [P1-3] Overlapping forecasts counted
Status: fixed
Cause found: Every run was scored
Files and functions: scoring.py headline(); analyze.py trigger
Before: 13:35 and 13:45 both counted
After: One scheduled forecast per window
Test: test_horizons_are_not_pooled_and_reruns_not_counted (pass)
Effect on scores: fewer, independent results

### [P1-4] Blank slots
Status: fixed
Cause found: An unreadable model answer was stored and marked the slot done
Files and functions: analyze.py (one retry); session.py
Before: Empty rows
After: Retry once, then MISSED with the reason
Test: test_an_unreadable_forecast_says_so (pass)
Effect on scores: none

### [P1-5] Unclear $/ct, optimistic paper trades
Status: fixed
Cause found: Estimates had no label. Paper trades bought at the mid and settled against the entry price, not the strike
Files and functions: options.py maybe_open(), grade_open(), check_exits(), stats(); index.html
Before: '-$36/ct'
After: 'est. move'; buy at ask, sell at bid, commission, settle on strike; total in dollars
Test: test_paper_buys_at_the_ask_and_settles_on_the_strike (pass)
Effect on scores: new paper trades look worse and more real; old ones are unchanged

### [P1-6] Old prices
Status: fixed
Cause found: Age was shown in small print only
Files and functions: quality.py price_age_sec(); ticket.py; card.py
Before: 15-min lag note
After: Over 60 seconds old: 'Price delayed', no trade. Yahoo does not say how old an option quote is, so check your broker
Test: test_an_old_price_blocks_the_trade (pass)
Effect on scores: none

### [P2] Beginner screen
Status: fixed
Cause found: Three verdicts on one page
Files and functions: card.py; /api/card; index.html
Before: Day, 30-min and PLAN together
After: One card, one timeframe, plain words. The rest is under Details
Test: test_card_reasons_are_plain_and_not_repeated (pass)
Effect on scores: none

### [TG] Telegram switch
Status: fixed
Cause found: 'Off' still checked Telegram for commands every 15 seconds
Files and functions: settings.py tg_enabled(); telegram.py _post(); compose.yaml; env.example
Before: Calls while off
After: TELEGRAM_ENABLED=false stops all calls on this machine
Test: test_telegram_off_opens_no_connection (pass)
Effect on scores: none

### [X1] Downward drift alarm never fired (not in the spec)
Status: fixed
Cause found: Wrong sign in the check
Files and functions: adaptive.py _learn()
Before: Only upward drift detected
After: Both directions
Test: test_a_downward_drift_is_detected (pass)
Effect on scores: none

### [X2] Learned range width was never used (not in the spec)
Status: fixed
Cause found: Calculated and shown, never multiplied in
Files and functions: adaptive.py apply_to_feats(); validate.py
Before: No effect
After: Applied once 50 results exist
Test: test_the_learned_band_scale_reaches_the_band (pass)
Effect on scores: none until 50 results

### [UI] Page review, nine fixes
Status: fixed
1. The status dot turns red when the last chat failed, with the reason in words (llm.py, app.py)
2. After the close every panel shows the official closing price (session.py levels())
3. Missed slots say why: app not running, or the actual failure (autorefresh.py, session.py)
4. The old ticket is hidden without a forecast or when the market is closed
5. One forecast button; other options are under Advanced
6. Empty boxes are hidden
7. After the close the card names the next session and the next forecast time (card.py)
8. The card lines up with the rest of the page
9. A grey dot, not a tick, marks a finished slot
Test: test_health_is_not_ok_when_the_model_is_listed_but_cannot_answer, test_a_missed_slot_gives_the_real_reason, test_after_the_close_the_card_points_to_the_next_session (pass)

### [X3] Paper trade opened after the close on an expired option
Status: fixed
Files and functions: options.py maybe_open(); ticket.py build()
Test: test_no_paper_trade_on_a_contract_that_expires_before_the_target (pass)

### [RUN] start.command and scripts/check_local.py
Starts without Docker, checks the model, prices and certificates, and restarts
the app when a file named logs/restart.request appears.

## Trade plan, time-based ranges and strategy tests (2026-12-28)

- The day card shows a trade plan (buy, take profit, cut, out by, most you can
  lose), or on a SKIP what a trade still needs. Every number is the ticket's.
- Ranges by 10:30, 12:00, 14:00 and the close, from `ranges_table.json`. On
  newer days they had not seen, the 85% range held 80% to 93% of the time
  depending on the hours covered. The old ones held 90% to 96%.
- The last hour's movement widens or narrows the range. Error to the close fell
  1% to 7% before 14:00 and about 20% after 14:30.
- The cost check gives the chance of finishing past break-even for both sides.
- No direction model, alone or blended, beat always saying "up" for forecasts
  made between 09:30 and 14:00, so none was added to the verdict.
- `scripts/fetch_research_data.py` rebuilds the test history anywhere.

## The 3:30 PM paper signal (2026-12-28)

- At 15:31 ET on full trading days the tested blend calls the last half hour.
  With 5 points or more of confidence it records a 3-wide same-day credit spread
  on SPY and XSP, at the real bid and ask, and settles it at the official close.
- Paper only: it sends no message, places no order and does not touch the day
  verdict. No verdict on it before 100 graded trades.
- Missed days are written down as missed.
- Fixed: a blank closing price from the feed was treated as a number when grading.

## Fed days and option activity (2026-12-29)

- Fed days: ranges and chances that run past 14:00 are widened, and the card says
  so. On 30 past Fed days the 85% range held 54% of the time before and 86% after
  (each day checked with factors fitted without it). Dates come from `events.py`;
  past its last year the card says the calendar is missing.
- The 3:30 PM paper signal now has a second version that adds same-day SPY option
  activity up to 15:15. On 487 unseen days it was right 55% of the time against
  50.7%; luck alone does that about 4 times in 100. Both are recorded at the same
  quotes and graded apart. The first version is unchanged.
- News days and morning option activity did not help with direction; not added.
