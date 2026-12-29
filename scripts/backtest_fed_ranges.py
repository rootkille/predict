"""How much farther the price goes on Fed days, and do the app's ranges hold then?

    uv run python scripts/fetch_research_data.py                         # once
    uv run python scripts/backtest_fed_ranges.py [--save]

SPY against the prior ^VIX1D close, from each start time to the bell. "was" is
the ordinary range; "now" is widened by a factor fitted WITHOUT the day being
checked. --save writes the factors into src/predict/ranges_table.json. Inflation
and jobs days are shown too; they come out before the open and need no change.

RESULT, 2026-12-29, 30 Fed days: the 85% range held 54% of the time before and
86% after; the 97% range 81% and 96%. The two halves gave similar factors.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from fetch_research_data import OUT, read_bars  # noqa: E402
from predict import ranges  # noqa: E402

STARTS = [0, 60, 120, 180, 240, 270, 285, 300, 330, 360]


def load():
    b = read_bars("stocks/SPY_202[2-9].csv.gz")
    b["d"], b["m"] = b.index.date, b.index.hour * 60 + b.index.minute - 570
    b = b[(b.m >= 0) & (b.m < 390)]
    v = pd.read_csv(OUT / "VIX1D.csv.gz", parse_dates=["date"])
    v = pd.Series(v.close.values, v.date.dt.date).shift(1)
    n = pd.read_csv(OUT / "news.csv.gz", parse_dates=["date"])
    kind = dict(zip(n.date.dt.date, n.kind)) | {d.date(): "fomc" for d in n.date[n.kind == "fomc"]}
    t, rows = ranges.table(), []
    for d, g in b.groupby("d"):
        if len(g) < 26 or d not in v.index or not v[d] > 0:
            continue
        g, s = g.set_index("m"), v[d] / 252 ** .5 / 100
        for a in STARTS:
            p, w, h = g.o[a], g[g.index >= a], g[(g.index >= a - 60) & (g.index < a)]
            pace = ranges.pace_factor(t, a, (h.h.max() - h.l.min()) / p / s if a >= 60 else None)
            far = max(w.h.max() / p - 1, 1 - w.l.min() / p) / s
            rows.append((d, a, kind.get(d, "other"), pace, far / ranges.width(t, "r85", a, 390),
                         far / ranges.width(t, "r97", a, 390)))
    return pd.DataFrame(rows, columns=["d", "a", "kind", "pace", "x85", "x97"])


def fit(fed, other):
    """The typical ratio across the middle and upper part, not one noisy tail."""
    q, out = [.5, .6, .7, .8, .9], []
    for a in STARTS:
        o = other[other.a == a]
        ratio = np.quantile(fed.x85[fed.a == a], q) / np.quantile(o.x85 / o.pace, q)
        out.append(round(float(np.exp(np.log(ratio).mean())), 2))
    return out


def main():
    r = load()
    fed, other = r[r.kind == "fomc"], r[r.kind == "other"]
    days = sorted(fed.d.unique())
    print(f"{r.d.nunique()} sessions, {len(days)} Fed days")
    for k, g in r[r.kind != "fomc"].groupby("kind"):
        print(f"  {k}: 85% range held {(g.x85 <= g.pace).mean():.0%}, 97% range {(g.x97 <= g.pace).mean():.0%}")
    rows = []
    for d in days:
        k = dict(zip(STARTS, fit(fed[fed.d != d], other)))
        g = fed[fed.d == d]
        w = g.a.map(k)
        rows.append(pd.DataFrame({"from": g.a.map(ranges.clock), "was85": g.x85 <= g.pace, "now85": g.x85 <= w,
                                  "was97": g.x97 <= g.pace, "now97": g.x97 <= w}))
    c = pd.concat(rows)
    print(c.groupby("from").mean().round(2).to_string())
    print("all:", c.drop(columns="from").mean().round(3).to_dict())
    mid = days[len(days) // 2]
    print("factors, older half:", fit(fed[fed.d < mid], other))
    print("factors, newer half:", fit(fed[fed.d >= mid], other))
    f = fit(fed, other)
    print("factors, all:       ", f)
    if "--save" in sys.argv:
        t = json.loads(ranges.TABLE_FILE.read_text())
        t["fed"] = {"fitted_on": f"{len(days)} Fed days, {days[0]} to {days[-1]}", "from": STARTS, "times": f}
        ranges.TABLE_FILE.write_text(json.dumps(t) + "\n")
        print(f"saved into {ranges.TABLE_FILE.name}")


if __name__ == "__main__":
    main()
