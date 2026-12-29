"""Download the history the backtests need into research_data/.

    uv run python scripts/fetch_research_data.py            # everything
    uv run python scripts/fetch_research_data.py --check    # what is here already

THE APP DOES NOT NEED THIS TO RUN. The only measured data it uses is
src/predict/ranges_table.json, which ships with the code. This is for repeating
or extending the tests in a new environment.

Needs ALPACA_KEY_ID and ALPACA_SECRET_KEY in that environment's .env (a free
paper account is enough). Market data is only read; nothing touches an account.
Finished files are kept, so run it again after an interruption, or later to
add the newest sessions.
"""
from __future__ import annotations

import argparse
import gzip
import http.client
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from predict import config  # noqa: E402

OUT = ROOT / "research_data"
API = "https://data.alpaca.markets"
STOCKS = ["SPY", "QQQ", "IWM", "TLT", "HYG", "GLD", "SMH", "XLF", "UUP", "EEM"]
FIRST_YEAR = 2016
OPTIONS_FROM = date(2024, 2, 5)      # the first full week the service has
ET = "America/New_York"
# Fed statements nobody could have had in a calendar beforehand
UNSCHEDULED = {"20191011", "20200303", "20200315", "20200323", "20200331", "20200827", "20250822"}
_lock, _next = threading.Lock(), [0.0]


def _pace() -> None:                 # the free plan allows 200 calls a minute
    with _lock:
        wait = _next[0] - time.monotonic()
        _next[0] = max(_next[0], time.monotonic()) + 0.33
    if wait > 0:
        time.sleep(wait)


def call(path: str, **q) -> dict:
    url = f"{API}{path}?" + urllib.parse.urlencode(q)
    head = {"APCA-API-KEY-ID": config.ALPACA_KEY_ID,
            "APCA-API-SECRET-KEY": config.ALPACA_SECRET_KEY, "Accept-Encoding": "gzip"}
    for _ in range(8):
        _pace()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=20) as r:
                b = r.read()
                return json.loads(gzip.decompress(b) if r.headers.get("Content-Encoding") == "gzip" else b)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                sys.exit(f"Alpaca refused the request ({e.code}). Check the keys in .env.")
            if e.code != 429 and e.code < 500:
                raise
            time.sleep(8)
        except (OSError, http.client.HTTPException, ValueError):
            time.sleep(3)
    raise RuntimeError(f"no answer from {path} after 8 tries")


def pages(path: str, **q):
    while True:
        r = call(path, **q)
        yield r.get("bars") or {}
        if not r.get("next_page_token"):
            return
        q["page_token"] = r["next_page_token"]


def save(df: pd.DataFrame, f: Path) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".part")     # a cut-off run never leaves half a file
    df.to_csv(tmp, index=False, compression="gzip")
    tmp.replace(f)


def stock_year(sym: str, year: int, adjust: str, f: Path) -> None:
    this_year = year == date.today().year
    if f.exists() and not this_year:
        return
    end = (datetime.now(timezone.utc) - timedelta(minutes=20)).strftime("%Y-%m-%dT%H:%M:%SZ") \
        if this_year else f"{year + 1}-01-01"
    rows = [b for p in pages(f"/v2/stocks/{sym}/bars", timeframe="15Min", start=f"{year}-01-01",
                             end=end, limit=10000, adjustment=adjust, feed="sip") for b in p]
    if rows:
        save(pd.DataFrame(rows)[["t", "o", "h", "l", "c", "v"]], f)


def read_bars(pattern: str) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob(pattern))])
    df.index = pd.to_datetime(df.pop("t"), utc=True).dt.tz_convert(ET)
    return df[~df.index.duplicated()].sort_index()


def option_day(d: date, low: float, high: float) -> None:
    f = OUT / "options" / f"{d}.csv.gz"
    if f.exists():
        return
    syms = [f"SPY{d:%y%m%d}{s}{k * 1000:08d}" for s in "CP"
            for k in range(int(low) - 7, int(high) + 9)]
    rows = []
    for i in range(0, len(syms), 90):
        for p in pages("/v1beta1/options/bars", symbols=",".join(syms[i:i + 90]),
                       timeframe="15Min", start=str(d), end=f"{d}T21:15:00Z", limit=10000):
            rows += [(k[9], int(k[10:]) / 1000, b["t"], b["o"], b["h"], b["l"], b["c"], b["v"])
                     for k, bars in p.items() for b in bars]
    save(pd.DataFrame(rows, columns=["side", "strike", "t", "o", "h", "l", "c", "v"]), f)


def volatility() -> None:
    import yfinance as yf
    for sym in ("^VIX", "^VIX1D"):
        h = yf.Ticker(sym).history(period="max", auto_adjust=False)
        if h.empty:
            print(f"WARN no history came back for {sym}")
            continue
        save(pd.DataFrame({"date": [t.date() for t in h.index], "close": h["Close"].values}),
             OUT / f"{sym.strip('^')}.csv.gz")


def news() -> None:
    """Scheduled Fed decisions, inflation and jobs reports, from the Fed and BLS."""
    def page(url: str) -> str:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=40) as r:
            return r.read().decode("utf-8", "ignore")

    fed, bls = "https://www.federalreserve.gov/monetarypolicy/", "https://www.bls.gov/"
    rows, text = [], page(fed + "fomccalendars.htm")
    first = min(int(y) for y in re.findall(r"monetary(20\d\d)\d{4}a", text))
    text += "".join(page(f"{fed}fomchistorical{y}.htm") for y in range(FIRST_YEAR, first))
    rows += [("fomc", d) for d in set(re.findall(r"monetary(20\d{6})a", text)) - UNSCHEDULED]
    for kind, name in (("cpi", "cpi"), ("jobs", "empsit")):
        old = re.findall(name + r"_(\d{4})(\d{4})\.", page(f"{bls}bls/news-release/{name}.htm"))
        rows += [(kind, y + md) for md, y in set(old)]
        for d in re.findall(r"[A-Z][a-z]{2}\. \d\d, 20\d\d", page(f"{bls}schedule/news_release/{name}.htm")):
            rows.append((kind, datetime.strptime(d, "%b. %d, %Y").strftime("%Y%m%d")))
    df = pd.DataFrame(sorted({r for r in rows if r[1] >= str(FIRST_YEAR)}), columns=["kind", "date"])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    save(df, OUT / "news.csv.gz")


def check() -> None:
    n = lambda g: len(list(OUT.glob(g)))  # noqa: E731
    years = date.today().year - FIRST_YEAR + 1
    print(f"stock files    {n('stocks/*.csv.gz')} of {years * len(STOCKS)}")
    print(f"raw SPY files  {n('spy_raw/*.csv.gz')} of {date.today().year - OPTIONS_FROM.year + 1}")
    print(f"option days    {n('options/*.csv.gz')}")
    print(f"volatility     {n('VIX*.csv.gz')} of 2")
    print(f"news dates     {n('news.csv.gz')} of 1")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="show what is downloaded and stop")
    if ap.parse_args().check:
        return check()
    if not (config.ALPACA_KEY_ID and config.ALPACA_SECRET_KEY):
        sys.exit("Put ALPACA_KEY_ID and ALPACA_SECRET_KEY in .env first.")
    volatility()
    news()
    now = date.today().year
    jobs = [(s, y, "all", OUT / "stocks" / f"{s}_{y}.csv.gz")
            for s in STOCKS for y in range(FIRST_YEAR, now + 1)]
    # strikes are set on real prices, so the option tests need unadjusted ones
    jobs += [("SPY", y, "raw", OUT / "spy_raw" / f"SPY_{y}.csv.gz")
             for y in range(OPTIONS_FROM.year, now + 1)]
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda j: stock_year(*j), jobs))
    spy = read_bars("spy_raw/*.csv.gz")
    spy = spy[(spy.index.hour * 60 + spy.index.minute >= 570) & (spy.index.hour < 16)]
    g = spy.groupby(spy.index.date).agg(low=("l", "min"), high=("h", "max"), n=("c", "size"))
    g = g[(g.n >= 20) & (g.index >= OPTIONS_FROM) & (g.index < date.today())]
    print(f"stocks done; fetching same-day SPY options for {len(g)} sessions")
    with ThreadPoolExecutor(8) as ex:
        for k, _ in enumerate(ex.map(lambda r: option_day(*r), zip(g.index, g.low, g.high)), 1):
            if k % 100 == 0:
                print(f"  {k} of {len(g)}", flush=True)
    check()


if __name__ == "__main__":
    main()
