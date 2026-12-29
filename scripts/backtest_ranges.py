"""Fit and check the price ranges in src/predict/ranges.py. Reads only.

    PYTHONPATH=src uv run python scripts/backtest_ranges.py

Hourly ^XSP bars (Yahoo keeps about 730 sessions) against the PRIOR day's
^VIX1D close, so nothing here uses a number that was unknown at the open. The
older half fits the table and the newer half checks it. --save then fits every
day and writes the table the app uses.
"""
import json
import math
import sys

import numpy as np

from predict import ranges

NODES = [0, 60, 120, 180, 240, 300, 360, 390]


def load():
    import yfinance as yf
    h = yf.Ticker("^XSP").history(period="730d", interval="1h", auto_adjust=False)
    v = yf.Ticker("^VIX1D").history(period="max", auto_adjust=False)["Close"]
    v.index = [t.date() for t in v.index]
    v = v.shift(1)
    days = []
    for d, g in h.groupby(h.index.date):
        if len(g) != 7 or d not in v.index or not v[d] > 0:   # full sessions only
            continue
        s = v[d] / math.sqrt(252) / 100
        days.append((d, s, np.r_[g.Open.iloc[0], g.Close.values],
                     g.High.values, g.Low.values))
    return days


TOUCH_P = [1, .8, .65, .5, .4, .3, .2, .15, .1, .05, .03]
FINISH_P = [.5, .45, .4, .35, .3, .25, .2, .15, .1, .05, .03]


def last_hour(days, i):
    """High to low over the hour before node i, in units of the day's sigma."""
    return np.array([(h[i - 1] - lo[i - 1]) / p[i] / s for _d, s, p, h, lo in days])


def fit_pace(days):
    """How much a busy or quiet last hour widens or narrows what is left."""
    beta, typical = [0.0], [1.0]
    for i in range(1, len(NODES) - 1):
        x = np.log(last_hour(days, i))
        y = np.log(reach(days, i, len(NODES) - 1)[2].clip(1e-4))
        beta.append(round(float(np.polyfit(x, y, 1)[0]), 3))
        typical.append(round(float(np.exp(np.median(x))), 3))
    return {"beta": beta + [beta[-1]], "typical": typical + [typical[-1]]}


def factors(tab, days, i):
    if i == 0:
        return np.ones(len(days))
    return np.array([ranges.pace_factor(tab, NODES[i], x) for x in last_hour(days, i)])


def fit(days, use_pace=True):
    n = len(NODES)
    pace = fit_pace(days)
    if not use_pace:
        pace["beta"] = [0.0] * n
    t = {"pace": pace, **{k: [[0.0] * n for _ in range(n)] for k in ("r85", "r97")}}
    for i, j in PAIRS:
        far = reach(days, i, j)[2] / factors(t, days, i)
        for key, q in (("r85", .85), ("r97", .97)):
            t[key][i][j] = round(float(np.quantile(far, q)), 3)
    t["touch_p"], t["finish_p"] = TOUCH_P, FINISH_P
    t["touch"], t["finish"] = [], []
    for i in range(n - 1):
        up, dn, _f, end = (x / factors(t, days, i) for x in reach(days, i, n - 1))
        # both sides pooled: which way is not something this can know
        side, ends = np.r_[up, dn], np.r_[end, -end]
        t["touch"].append([0.0] + [round(float(np.quantile(side, 1 - p)), 3) for p in TOUCH_P[1:]])
        t["finish"].append([0.0] + [round(float(np.quantile(ends, 1 - p)), 3) for p in FINISH_P[1:]])
    t["touch"].append([0.0] * len(TOUCH_P))
    t["finish"].append([0.0] * len(FINISH_P))
    return t


def reach(days, i, j):
    """From node i to node j: highest up, lowest down, farthest, and end, in
    units of the day's sigma."""
    up = np.array([(h[i:j].max() / p[i] - 1) / s for _d, s, p, h, _l in days])
    dn = np.array([(1 - lo[i:j].min() / p[i]) / s for _d, s, p, _h, lo in days])
    end = np.array([(p[j] / p[i] - 1) / s for _d, s, p, _h, _l in days])
    return up, dn, np.maximum(up, dn), end


PAIRS = [(i, j) for i in range(7) for j in range(i + 1, 8)]


def main():
    days = load()
    half = len(days) // 2
    old, new = days[:half], days[half:]
    print(f"{len(days)} full sessions, {days[0][0]} to {days[-1][0]}; "
          f"checked on {new[0][0]} onward")
    tab = fit(old)
    print("\nDid the price stay inside the range the WHOLE time? (newer half)")
    cov = []
    for i, j in PAIRS:
        far = reach(new, i, j)[2] / factors(tab, new, i)
        cov.append([(far <= ranges.width(tab, k, NODES[i], NODES[j])).mean()
                    for k in ("r85", "r97")])
        if i in (0, 3) or j == 7:
            print(f"  {ranges.clock(NODES[i])} to {ranges.clock(NODES[j])}: "
                  f"85% range held {cov[-1][0]:.0%}, 97% range held {cov[-1][1]:.0%}")
    c = np.array(cov)
    print(f"  all {len(PAIRS)} windows: 85% range {c[:, 0].mean():.1%} "
          f"({c[:, 0].min():.0%} to {c[:, 0].max():.0%}), "
          f"97% range {c[:, 1].mean():.1%} ({c[:, 1].min():.0%} to {c[:, 1].max():.0%})")

    print("\nDoes the last hour help? Error score to the close, lower is better (newer half)")
    plain = fit(old, use_pace=False)
    for i in range(1, 7):
        far = reach(new, i, 7)[2]
        sc = []
        for t in (plain, tab):
            w = ranges.width(t, "r85", NODES[i], 390) * factors(t, new, i)
            sc.append(np.maximum(.85 * (far - w), -.15 * (far - w)).mean())
        print(f"  from {ranges.clock(NODES[i])}: {sc[0]:.4f} without, {sc[1]:.4f} with "
              f"({sc[1] / sc[0] - 1:+.0%})")

    print("\nChance of touching / finishing past a level (newer half, to the close)")
    for lo, hi in ((.05, .15), (.15, .25), (.25, .35), (.35, .5), (.5, .7), (.7, .95)):
        for key in ("touch", "finish"):
            said, was = [], []
            for i in range(7):
                up, dn, _f, end = (z / factors(tab, new, i) for z in reach(new, i, 7))
                for x in np.arange(.02, 2.5, .04):
                    p = ranges.chance(tab, key, NODES[i], x)
                    if lo <= p < hi:
                        said.append(p)
                        was.append(((up >= x).mean() + (dn >= x).mean()) / 2 if key == "touch"
                                   else ((end >= x).mean() + (end <= -x).mean()) / 2)
            if said:
                print(f"  {key:6} said {np.mean(said):.0%}, happened {np.mean(was):.0%}")

    if "--save" in sys.argv:
        out = {"fitted_on": f"{len(days)} full ^XSP sessions, {days[0][0]} to {days[-1][0]}",
               "checked": {"windows": len(PAIRS), "held_85": [round(float(c[:, 0].min()), 2),
                                                              round(float(c[:, 0].max()), 2)]},
               **fit(days), "fed": ranges.table()["fed"]}   # from backtest_fed_ranges.py
        ranges.TABLE_FILE.write_text(json.dumps(out) + "\n")
        print(f"\nSaved {ranges.TABLE_FILE.name}, fitted on every day")


if __name__ == "__main__":
    main()
