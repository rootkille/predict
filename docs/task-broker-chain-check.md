# Task: broker vs system chain check (^XSP) — ~10 minutes

**Why:** every chain quote in the trade ticket carries the label
"chain — verify w/ broker", because the Yahoo options feed has never been
cross-checked against your broker. Known risk: stale prints (zero bids),
holiday/weekend data, and spreads that differ from what you'd actually pay.
This check is the one open item before the chain numbers (bids, spreads,
real-contract cost gate) are fully trusted.

**When:** Mon Dec 28, between 10:00 and 15:30 ET — mid-session, after the
opening churn settles. ~10 minutes.

## Steps

1. **Broker side:** open the ^XSP option chain. Note the **nearest expiry**
   and the **ATM strike** (closest strike to the current ^XSP level).
2. **System side:** within ±5 minutes, run on the Mac:

   ```
   cd ~/work/sandbox/predict && uv run python scripts/chain_snapshot.py
   ```

   It prints the system-side numbers as a markdown table (plus spot, expiry,
   ATM strike, spreads, and any zero-print warnings).
3. **Fill** the Broker column of the table below from your terminal.
4. **Report:** paste the completed table + any impressions into the
   opencode chat. That's the whole task.

## Comparison table

| Field            | Broker (fill in) | System (from script) | Δ |
|------------------|------------------|----------------------|---|
| Expiry           |                  |                      |   |
| Strike (ATM)     |                  |                      |   |
| CALL bid         |                  |                      |   |
| CALL ask         |                  |                      |   |
| CALL last        |                  |                      |   |
| CALL volume      |                  |                      |   |
| CALL IV          |                  |                      |   |
| PUT bid          |                  |                      |   |
| PUT ask          |                  |                      |   |
| PUT IV           |                  |                      |   |
| Broker feed type | real-time / 15-min delayed (note delay) | | |

## What counts as a finding

- **Match (pass):** expiry + strike line up; bid/ask within ±$0.10 (a few
  cents of timing skew is normal); no zero bids where your broker shows a
  live quote.
- **System shows 0.00 bid/ask** where your broker shows a real quote →
  stale Yahoo print. (The snapshot script warns about these automatically.)
- **Your broker's spread consistently wider** than the system's → the cost
  gate under-prices the round trip; we'd re-derive `cost_pct` from the
  measured spread (measured value, not a knob).
- **IV differs by >30% relative** → one feed is pricing vol differently;
  worth understanding before the real-contract gate leans on it.
- **Expiry mismatch** (e.g. your broker lacks the nearest expiry the system
  would trade) → chain fetch should skip expiries you can't actually trade.

## What happens after your findings

| Finding | Principled fix |
|---|---|
| Matches | drop "verify w/ broker" from ticket lines; replace with quote as-of time |
| Stale prints | freshness filter in `fetch_chain_slice` (zero bid/ask → treat as no chain → model-only gates) |
| Wider broker spreads | re-derive cost gate from measured spreads |
| Expiry mismatch | restrict chain fetch to broker-listed expiries |

No manual tuning either way — every adjustment comes from the measured
difference, and the ticket keeps its honest labels until then.
