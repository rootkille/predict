"""Do scheduled news days or same-day option activity help call the rest of the day?

    uv run python scripts/fetch_research_data.py                              # once
    uv run --with scikit-learn python scripts/backtest_news_options.py

Rules set before looking at any result:
- News: Fed decisions, inflation (CPI) and jobs reports. The same blend as
  backtest_hybrid.py, with and without them, each year forecast from earlier years.
- Options: SPY same-day trades before the forecast time, only at strikes within
  $6 of the price AT THAT TIME. (The files hold strikes around the day's final
  low and high, so using them all would give away where the day went.) Added on
  top of the blend; each quarter from 2025 is forecast from earlier days only.
- An input counts only if it helps on unseen days by more than chance, allowing
  for how many were tried. A shuffled copy of the inputs shows what chance does.

RESULT, 2026-12-29:
- News days: no help with direction at any time of day.
- Options before 15:30: no help. At 15:30, on 487 unseen days: right 55.2%
  against 50.7% for the blend alone, 2.9 bp a call. Only 0.8% of shuffled copies
  did as well, about 4% after allowing for the five times tried. A lead, not proof.
  scripts/backtest_option_spreads.py prices it with real spreads.
- Fed days: the app's 85% range from 14:00 to the close held on 30% of 30 Fed
  days, against 86% on ordinary days. See scripts/backtest_fed_ranges.py.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from joblib import Parallel, delayed  # noqa: E402
from sklearn.ensemble import ExtraTreesClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import backtest_hybrid as bh  # noqa: E402
from fetch_research_data import OUT, read_bars  # noqa: E402
from predict.optionflow import against_usual, day_inputs  # noqa: E402

TIMES = [585, 630, 720, 840, 930]
clock = lambda t: f"{t // 60:02d}:{t % 60:02d}"  # noqa: E731
tstat = lambda x: x.mean() / x.std() * len(x) ** .5  # noqa: E731


def news_flags(index) -> pd.DataFrame:
    n = pd.read_csv(OUT / "news.csv.gz", parse_dates=["date"])
    n["date"] = n["date"].dt.date
    all_days = pd.Index(bh.C["SPY"].index)
    f = pd.DataFrame({k: all_days.isin(n.date[n.kind == k]) * 1. for k in ("fomc", "cpi", "jobs")}, index=all_days)
    f["fomc_next"] = f.fomc.shift(-1).fillna(0)      # on the calendar weeks ahead
    return f.reindex(index)


def news_inputs(D: pd.DataFrame) -> pd.DataFrame:
    f = news_flags(D.index)
    data = f.cpi + f.jobs
    return f.assign(data_spy=data * D.SPY_gap, data_tlt=data * D.TLT_gap, fomc_spy=f.fomc * D.SPY_gap)


def option_day(f: Path, spots: pd.Series, times: list[int]) -> list[dict]:
    d = pd.read_csv(f)
    t = pd.to_datetime(d.t, utc=True).dt.tz_convert("America/New_York")
    d["m"] = t.dt.hour * 60 + t.dt.minute
    rows = ((T, day_inputs(d, spots.get(T, np.nan), T)) for T in times)
    return [{"date": f.name[:10], "T": T, **r} for T, r in rows if r]


def option_inputs(times: list[int] = TIMES) -> pd.DataFrame:
    raw = read_bars("spy_raw/*.csv.gz")
    g = pd.DataFrame({"d": raw.index.date, "m": raw.index.hour * 60 + raw.index.minute, "c": raw.c.values})
    spot = pd.DataFrame({T: g[g.m < T].groupby("d").c.last() for T in times})
    files = sorted((OUT / "options").glob("*.csv.gz"))
    blank = pd.Series(dtype=float)
    rows = Parallel(6)(delayed(option_day)(f, spot.loc[d] if (d := pd.Timestamp(f.name[:10]).date()) in spot.index else blank, times)
                       for f in files)
    X = pd.DataFrame([r for day in rows for r in day]).set_index(["T", "date"]).sort_index()
    return pd.concat({T: against_usual(X.loc[T]) for T in times}, names=["T"]).dropna()


def with_blend(X: pd.DataFrame, T: int = 930) -> tuple[pd.DataFrame, list[str]]:
    """Add the 15:30 blend's own unseen-year forecast and what happened next."""
    old = pd.read_csv(OUT / "hybrid.csv.gz")
    old = old[old["T"] == T].copy()
    old["blend"] = np.log(old.equal / (1 - old.equal))
    X = X.merge(old[["date", "y", "blend"]], on="date")
    return X, [c for c in X if c not in ("date", "y", "blend")]


def quarters(G: pd.DataFrame, cols: list[str], blend: bool = True) -> pd.DataFrame:
    """Forecast each quarter from 2025 on using only days before it."""
    q = pd.PeriodIndex(G.date, freq="Q")
    out = []
    for k in sorted(set(q[q >= "2025Q1"])):
        tr, te = G[q < k], G[q == k]
        u = (tr.y > 0).astype(int)
        sc = StandardScaler().fit(tr[cols])
        A, B = sc.transform(tr[cols]).clip(-3, 3), sc.transform(te[cols]).clip(-3, 3)
        p = LogisticRegression(C=.01, max_iter=500).fit(A, u).predict_proba(B)[:, 1]
        if blend:
            p = (p + ExtraTreesClassifier(200, max_depth=4, min_samples_leaf=25, max_features=.4, random_state=0,
                                          n_jobs=1).fit(A, u).predict_proba(B)[:, 1]) / 2
        out.append(te.assign(p=p, base=u.mean()))
    return pd.concat(out)


def line(name: str, r: pd.DataFrame, p: str = "p") -> str:
    up, ok = r.y > 0, (r[p] > .5) == (r.y > 0)
    move = np.sign(r[p] - r.base) * (r.y - r.y.mean()) * 1e4
    e = (r[p] - r.base).abs()
    top = e >= e.quantile(.7)
    return (f"  {name:26} right {ok.mean():.1%} (always up {up.mean():.1%})  brier {((r[p] - up) ** 2).mean():.4f}  "
            f"timing {move.mean():+.1f}bp t={tstat(move):+.1f}  strongest 30%: {move[top].mean():+.1f}bp t={tstat(move[top]):+.1f}")


def test_news() -> None:
    print("== NEWS DAYS IN THE BLEND, forecast years 2019-2026")
    R = pd.concat(Parallel(6)(delayed(bh.job)(T, y, news_inputs) for T in TIMES for y in range(2019, 2027)))
    R["p"] = R[["logit", "ridge", "boost", "trees"]].mean(axis=1)
    R = R.rename_axis("date").reset_index()
    old = pd.read_csv(OUT / "hybrid.csv.gz", parse_dates=["date"])
    old["date"] = old.date.dt.date
    M = R.merge(old[["date", "T", "equal"]], on=["date", "T"])
    flags = news_flags(sorted(set(M.date)))
    M["event"] = M.date.map(flags[["fomc", "cpi", "jobs"]].max(axis=1)) > 0
    for T in TIMES:
        for label, g in (("all days", M[M["T"] == T]), ("news days", M[(M["T"] == T) & M.event])):
            up = g.y > 0
            gain = (g.equal - up) ** 2 - (g.p - up) ** 2
            print(f"{clock(T)} {label} n={len(g)}\n{line('blend', g, 'equal')}\n{line('blend + news', g)}   gain t={tstat(gain):+.1f}")
    print("\n== SIMPLE NEWS RULES: average move from the time shown to the close, earlier | later years")
    for T in TIMES:
        D = bh.data(T)
        f = news_flags(D.index)
        yr = np.array([d.year for d in D.index])
        for k in f:
            cells = []
            for era in (yr <= 2021, yr >= 2022):
                g, rest = D[(f[k] > 0) & era], D[(f[k] == 0) & era]
                follow = np.sign(g.SPY_gap) * g.y * 1e4
                size = (g.y / g.vol).abs().mean() / (rest.y / rest.vol).abs().mean()
                cells.append(f"n={len(g)} up {(g.y > 0).mean():.0%} {g.y.mean() * 1e4:+.0f}bp t={tstat(g.y):+.1f} "
                             f"follow {follow.mean():+.0f}bp t={tstat(follow):+.1f} size x{size:.2f}")
            print(f"{clock(T)} {k:9} {cells[0]}  |  {cells[1]}")


def test_options() -> None:
    X = option_inputs()
    old = pd.read_csv(OUT / "hybrid.csv.gz")
    old["blend"] = np.log(old.equal / (1 - old.equal))
    X = X.reset_index().merge(old[["date", "T", "y", "blend"]], on=["date", "T"])
    cols = [c for c in X if c not in ("T", "date", "y", "blend")]
    rng = np.random.default_rng(0)
    print("\n== OPTION ACTIVITY, unseen quarters 2025-2026")
    for T in TIMES:
        g = X[X["T"] == T].sort_values("date").reset_index(drop=True)
        a, b = quarters(g, ["blend"], False), quarters(g, ["blend"] + cols)
        up = a.y > 0
        gain = (a.p - up) ** 2 - (b.p - up) ** 2
        def fake(seed):
            z = g.copy()
            z[cols] = g[cols].values[np.random.default_rng(seed).permutation(len(g))]
            r = quarters(z, ["blend"] + cols, False)
            return tstat(np.sign(r.p - r.base) * (r.y - r.y.mean()))
        shuffled = np.array(Parallel(6)(delayed(fake)(s) for s in rng.integers(1e9, size=60)))
        print(f"{clock(T)} days {len(g)}, unseen {len(a)}\n{line('blend only', a)}\n{line('options only', quarters(g, cols))}\n"
              f"{line('blend + options', b)}   gain t={tstat(gain):+.1f}\n"
              f"{line('blend + options, linear', quarters(g, ['blend'] + cols, False))}   shuffled t 90% {np.quantile(shuffled, .05):+.1f} to {np.quantile(shuffled, .95):+.1f}")
    print("\n== EACH OPTION INPUT ALONE: rank correlation with the rest-of-day move, first half | second half")
    kept = tried = 0
    for T in TIMES:
        g = X[X["T"] == T].sort_values("date")
        h = len(g) // 2
        for c in cols:
            r = [z[c].corr(z.y, method="spearman") for z in (g[:h], g[h:])]
            t = [x * h ** .5 for x in r]
            tried += 1
            if abs(t[0]) >= 1.96:
                same = t[0] * t[1] > 0 and abs(t[1]) >= 1.96
                kept += same
                print(f"{clock(T)} {c:24} {r[0]:+.3f} (t {t[0]:+.1f}) | {r[1]:+.3f} (t {t[1]:+.1f}) {'HELD' if same else ''}")
    print(f"tried {tried}; chance alone would show about {tried * .05:.0f} in the first half and {tried * .05 * .025:.1f} that hold")


if __name__ == "__main__":
    {"news": test_news, "options": test_options}[sys.argv[1]]() if len(sys.argv) > 1 else (test_news(), test_options())
