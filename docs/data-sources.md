# Where the data comes from

Researched 2026-12-28 after the implied-vol backtest came back negative and
named two things it could not do: it had ten years of vol history when thirty-six
were available, and it priced every option with Black-Scholes instead of with a
real bid and ask.

Everything marked **verified** was fetched from this machine on that date.
Everything else is a vendor's own claim and is labelled as such.

## The two gaps this has to close

1. **History.** `backtest_vol_premium.py` ran ten years, and `^VIX1D` — the only
   index with the right tenor for a one-day position — started 2023-04-24 in
   yfinance. That is 922 sessions. Enough to say a ratio is near 1.0; not enough
   to know whether it is near 1.0 *in every regime*.
2. **Friction.** Every P&L in this repo prices the option at a model value and
   subtracts a flat $11 or $22 a contract. The real cost of an XSP straddle is
   its bid-ask spread, which on a one-day ATM option is not small and is not
   constant. `ticket.py` measures this against a live chain; nothing has ever
   measured it historically.

## Free, no key, verified working

Cboe publishes daily OHLC for twelve volatility series as plain CSV. No signup,
no API key, no rate limit encountered. Pattern:

    https://cdn-api.cboe.com/api/global/us_indices/daily_prices/<SYMBOL>_History.csv

Dates are `MM/DD/YYYY`. **The column layout is not uniform, and assuming that
it is will silently empty half the table.** Nine series publish
`DATE,OPEN,HIGH,LOW,CLOSE`; three publish only `DATE,<SYMBOL>` — no OHLC at
all. A parser that reads column 4 as the close returns an empty series for
`VVIX`, `OVX` and `GVZ` with no error, which is exactly what happened the
first time. Read the header.

| Series | Sessions | From | To | Header | What it is |
|---|---|---|---|---|---|
| `VIX` | 9,345 | 1990-01-02 | 2026-12-24 | OHLC | 30-day S&P 500 implied vol |
| `VVIX` | 5,175 | 2006-03-06 | 2026-12-24 | `DATE,VVIX` | vol of VIX — a regime detector |
| `VIX6M` | 4,776 | 2008-01-02 | 2026-12-24 | OHLC | 6-month leg |
| `VIX9D` | 4,018 | 2011-01-04 | 2026-12-24 | OHLC | 9-day leg |
| `VIX3M` | 4,344 | 2009-09-18 | 2026-12-24 | OHLC | 3-month leg |
| `VXN` | 4,350 | 2009-09-14 | 2026-12-24 | OHLC | Nasdaq-100 |
| `OVX` | 4,342 | 2009-09-18 | 2026-12-24 | `DATE,OVX` | crude oil |
| `GVZ` | 4,342 | 2009-09-18 | 2026-12-24 | `DATE,GVZ` | gold |
| `VXAPL` | 4,011 | 2011-01-07 | 2026-12-24 | OHLC | Apple |
| `VXAZN` | 4,011 | 2011-01-07 | 2026-12-24 | OHLC | Amazon |
| `VXEEM` | 3,965 | 2011-03-16 | 2026-12-24 | OHLC | emerging markets |
| `VIX1D` | 1,159 | 2022-05-13 | 2026-12-24 | OHLC | 1-day — the honest tenor |

Sessions are the rows `predict/cboe.py` actually parses, measured 2026-12-28 —
not the line counts of the files, which run one higher because they include
the header.

### Does Cboe agree with what the app already uses?

It has to, or switching sources would quietly change every number in the repo.
Over the 2,515 days both sources cover (2016-12-28 to 2026-12-24), Cboe and
yfinance `^VIX` agree to a **mean absolute difference of 0.0013** — rounding
level. Cboe additionally carries **6,830 days** yfinance does not have.

Seven days differ by more than a hundredth, and six of those are 0.05 to 0.11,
which is a settlement-rounding difference. One is not:

    2026-02-06   Cboe 17.76   yfinance 20.37

That is 2.61 points, 15% apart, on a single date. Neither source is obviously
wrong from the numbers alone. Whatever replaces the yfinance fetch should
assert on this date rather than average it away — a backtest that is wrong on
one day is wrong on that day, and 2026-02-06 sits in the sample the current
negative result is built from.

`VIXST` (short-term) returns 403. The older
`cboe.com/publish/scheduledtask/mktdata/datahouse/*.csv` paths are dead: they
now return a 343 KB HTML app shell with a 200 status, so a naive fetch looks
like it worked and silently writes HTML into the parser.

### What this buys

**VIX from 1990 rather than 2016.** The negative result in
`scripts/backtest_vol_premium.py` rests on a sample that begins 2016-12-28 and
therefore contains no crash. Thirty-six years contains 2000-02, 2008-09, 2011,
2018Q4, 2020 and 2022. Whether implied vol is unbiased is a different question
in a calm decade than across four volatility regimes, and the honest answer to
"did you test this properly" is currently no.

**A term structure to condition on.** The prior run conditioned on six crude
things — vol index rose, fell, rose >10%, dearer half, cheaper half. With
1D/9D/3M/6M it can condition on *inversion*, which is the state the market is
actually in when a regime turns, and on VVIX, which measures how violently the
market expects to be surprised. Neither was available before.

**VIX1D from 2022-05 rather than 2023-04.** 1,159 sessions instead of 922.

### What it does not buy

**VIX1D cannot go back further.** 2022-05-13 is where the index begins, not
where free coverage ends. No amount of money changes this. Any one-day-tenor
test is permanently capped at about 4.6 years and roughly 1,159 sessions —
which includes no major crash, because VIX1D did not exist during one. A
one-day vol edge, if it exists, may simply be unmeasurable on history alone, and
the only way around it is to stop measuring and start paper trading it.

## Paid: real bid and ask on historical options

Nothing free was found that serves a historical option chain. yfinance serves
the current chain only. This is the expensive half of the hunt.

| Vendor | Price | History | Granularity | Notes |
|---|---|---|---|---|
| **Databento** | metered; **$125 credit on new accounts** | OPRA from 2013-04 | 1-minute and tick | Verified rates via Volatlas, Aug 2026: 1yr SPXW quotes ≈ $272, SPX quotes ≈ $145, SPX bars ≈ $64 |
| **ThetaData** Value | $40/mo | 6 years | 1-minute | Vendor page |
| **ThetaData** Standard | $80/mo | 10 years | tick + every OPRA NBBO quote + chain snapshots | "Best for research" |
| **ThetaData** Pro | $160/mo | 14 years | tick | Vendor page |
| **Massive** (ex-Polygon) | free Basic: 5 calls/min, 2 years, EOD | 2 years | end-of-day | Options priced separately; their pricing page renders client-side so this is unconfirmed |
| **Alpha Vantage** | premium only | "15+ years", back to 2008-01-01 | daily, with IV and Greeks | `function=HISTORICAL_OPTIONS`. Vendor page does not say whether bid/ask are in the row |
| **Tradier** | brokerage account required | — | chain + Greeks | Their docs say "historical data"; scope unverified |
| **Cboe DataShop** | per-request | — | authoritative | The primary source; priced on request |

Two caveats on all of these. ThetaData's plans are personal use with no
redistribution, which is fine here. And a third party, Volatlas, describes a
ThetaData free tier giving end-of-day option history from June 2023 — that tier
does **not** appear on ThetaData's own pricing page, so treat it as unconfirmed,
though if true it would be the cheapest place to start.

### The budget problem, stated plainly

The account is sized at about $200. ThetaData Value is $40 a month — a fifth of
the capital, every month, to find out whether an edge exists. That is a poor
trade on its own terms.

Databento is the only credible way to do this without a subscription, because
the $125 new-account credit is enough for roughly five months of one-minute
SPXW quotes. That is a real sample of real spreads, it costs nothing to try, and
if it says the spreads eat the edge then the hunt ends for the price of a
signup.

## The keys on hand, tested 2026-12-28

Five keys were added to `.env` (mode 0600, gitignored, and `.env.*` added to
`.gitignore` so a backup cannot be committed). Every verdict below is from a
live request, not from a vendor's marketing page.

### MASSIVE — the useful one

Free tier, 5 requests per minute. Three of four probes returned real data:

| Probe | Result |
|---|---|
| Stock EOD bars (`/v2/aggs/ticker/SPY/...`) | 200 |
| Option contract reference (`/v3/reference/options/contracts`) | 200, **including `underlying_ticker=XSP`** |
| **Option daily OHLCV bars** (`/v2/aggs/ticker/O:<contract>/range/...`) | **200, real traded prices** |
| Option chain snapshot (`/v3/snapshot/options/SPY`) | **403 `NOT_AUTHORIZED` — "not entitled to this data"** |

Two things matter here.

**Real option prices, not model prices.** Every P&L in this repo has priced the
option with Black-Scholes and then subtracted a made-up friction number. That is
the single weakest assumption in the whole body of work, and the free tier
returns actual traded OHLCV on actual contracts — back to about January 2025,
which is the two-year free-window limit. For XSP specifically, which is the
instrument being traded, contracts resolve and bars are served.

**Bid and ask is still paywalled.** The snapshot endpoint that carries NBBO is
the one that returns 403. So the true cost of crossing the spread remains
unmeasured, and the daily high-minus-low range is not a substitute for it — that
range is mostly the underlying's move, not the spread. Databento's credit is
still the only route to real friction.

One trap found the hard way: the `underlying=` parameter on the reference
endpoint is **silently ignored**. A query for `underlying=XSP` returned Apple
contracts with a 200. The parameter that works is `underlying_ticker=`. A fetch
built on the wrong name would have looked successful and backtested AAPL.

#### The filters are unreliable, and fail in three different ways

Re-probed 2026-12-28. Every one of these returned **HTTP 200 with plausible
rows**:

| Query | What came back |
|---|---|
| `underlying=XSP` | Apple contracts — parameter ignored |
| `underlying_ticker=NOSUCH` | 0 results — so the filter *does* bind |
| `underlying_ticker=XSP&expired=true` | `O:JGA…` contracts, not XSP |
| `underlying_ticker=XSP&expiration_date_lte=2026-06-30` | only 2026-12-28 expirations |
| `underlying_ticker=XSP&expiration_date_gte=2026-01-01&expiration_date_lte=2026-06-30` | only 2026-12-28 |

The `expired` and `expiration_date_lte` parameters do not narrow the result set.
A history built by paging past expirations would silently re-read the same
front month forever, and the row count would look healthy. Only
`underlying_ticker` + `contract_type` is dependable, and a query for past
expirations has to be built some other way.

#### What the real traded prices say about the app's own quotes

The chain the ticket bids off is Yahoo's, and "is that quote real?" had been an
assumption. It is not one any more. Massive's daily bars for the 2026-12-28
expiry, against the chain slice the app stored on 2026-12-25:

| | app's chain (12-25) | Massive traded close (12-24) |
|---|---|---|
| 743 call | bid 1.61 / ask 1.69, **last 1.60** | **C = 1.60**, 1,098 contracts |
| 743 put | bid 1.80 / ask 1.85, **last 1.82** | **C = 1.82**, 704 contracts |

Both `last` fields match the traded close to the cent. Put-call parity on the
two real closes implies a spot of `743 + 1.60 − 1.82 = 742.78` against an actual
`^XSP` close of 743.09 — 0.31 points, or 0.04%. The chain is genuine.

**But the quoted spread is not the fill risk, and it was the only uncertainty
the ticket showed.** The same 743 call's real daily high-low range, as a share
of its close:

| session | O | H | L | C | range/close | volume |
|---|---|---|---|---|---|---|
| 12-18 | 0.45 | 1.47 | 0.42 | 0.99 | 106% | 47 |
| 12-21 | 1.73 | 1.73 | 0.83 | 1.18 | 76% | 40 |
| 12-22 | 0.44 | 0.49 | 0.21 | 0.31 | 90% | 38 |
| 12-23 | 0.17 | 0.88 | 0.16 | 0.88 | 82% | 56 |
| 12-24 | 0.84 | 2.28 | 0.84 | 1.60 | **90%** | 1,098 |

The 743 put on 12-24 ranged 115% of its close. The chain quoted these a 4–5%
spread. So "limit at the mid, never above the ask" is an instruction whose
outcome varies by most of the premium — roughly **twenty times** the spread the
trader was shown.

Two things follow, and both are now in the ticket. A 1-sigma day is the honest
scale for that dispersion and the app already computes one (`gain_x100`, the
option's move at ATM delta); it is now printed as a percentage of the premium,
and flagged when it exceeds 100%. And at the levels actually quoted on
2026-12-28 — a 743 call at a 0.60/0.61 mid — the 1-sigma move was **340% of
the premium**, which means the step-3 take-profit and cut levels sit inside the
noise and no exit rule survives that.

Liquidity is fine at the money near expiry (1,098 contracts in a session) and
absent away from it: the same contract traded 1, 3 and 8 contracts on 12-11,
12-14 and 12-17. Volume arrives as the strike becomes the money.

### TIINGO — works, no options

Daily EOD OHLCV with adjusted prices for stocks and ETFs, 200 on the first
try. No options endpoints. Its value here is as a sturdier source of index and
ETF history than yfinance, which has already caused two problems in this repo —
a missing `XSP` symbol and the 2026-02-06 VIX disagreement above.

### ALPHAVANTAGE — free key, options gated

`GLOBAL_QUOTE` returns data. `HISTORICAL_OPTIONS` returns the upsell:

    "You may subscribe to any of the premium plans ... to instantly unlock all
     premium endpoints"

So the "15+ years of option history" on their site is behind a paywall and the
free allowance is 25 requests a day. Not useful for this hunt.

### ITICK — dead

401 `Invalid API key in request` on every endpoint tried. The header name is
correct — `token` produces "Invalid API key" where every other header produces
"Missing API key", so the request is authenticated-as-attempted and the key
itself is rejected. Probably expired or never activated. Note it has no options
endpoints in any case: stocks, indices, forex, crypto, futures, funds, news.

### NTFY — works, and already in use

The topic is live and currently holds a message titled "Overnight: 7 items on
your stocks". Something is already publishing to it. Not market data; useful as
a notification channel for the app, and a reminder that whatever is posting
there is not this repo.

## What to do with this

In order of cost:

1. **Free, today.** Replace the yfinance vol fetch with the Cboe CSVs. Thirty-six
   years of VIX, a term structure, and VVIX, for no money and no signup. This
   reopens the implied-vol question on a sample that contains a crash.
2. **Free, today.** Replace Black-Scholes with Massive's real option bars for the
   two years they cover, XSP included. This is the weakest assumption in the
   existing P&L work and it can be fixed without money.
3. **Free, today.** Build the analysis-tool half. Nothing in it is blocked on
   data — the direction read, the vol read, the option pricing and the broker
   mirror all already run.
4. **$0 to try, then maybe more.** Databento's credit, to price real spreads on
   SPXW for a few months. The only thing that can settle the friction question,
   and it settles it downward as readily as upward.
5. **Not recommended.** A $40/month subscription against a $200 account.

**The order, and why.** Data first, product second — but not because the product
matters less. Steps 1 and 2 can each *change what the analysis tool should say*.
If thirty-six years of VIX turns up a conditional slice with an edge, the tool
has to surface that slice rather than a generic vol read; if real option bars
show the spread eats the trade, the tool's job becomes showing you what the
market is charging rather than recommending a trade. Building the interface
before either answer would mean building it twice.

Steps 1 and 2 are also the cheap ones and the decisive ones, and they are
independent of each other — different sources, different files, no shared state.
Step 3 follows.