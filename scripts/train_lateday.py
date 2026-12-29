"""Fit the 3:30 PM blend and write src/predict/lateday_model.json.

    uv run python scripts/fetch_research_data.py                     # refresh history
    uv run --with scikit-learn python scripts/train_lateday.py       # check only
    uv run --with scikit-learn python scripts/train_lateday.py --save

Same four models and settings as backtest_hybrid.py at 15:30. Retrain about once
a year: that is how it was tested. Two checks run first: a model trained on
earlier years must reproduce the backtest's forecasts for the newest year, and
the app's own reader must agree with scikit-learn.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from fetch_research_data import OUT, read_bars  # noqa: E402
from predict import lateday  # noqa: E402


def history():
    bars = {s: read_bars(f"stocks/{s}_*.csv.gz") for s in lateday.SYMBOLS}
    v = pd.read_csv(OUT / "VIX.csv.gz", parse_dates=["date"]).set_index("date").close
    v.index = v.index.date
    f = lateday.features(bars, v)
    spy = bars["SPY"]
    m = spy.index.hour * 60 + spy.index.minute
    at = lambda k: pd.Series(np.log(spy.c[m == k].values), index=spy.index[m == k].date)  # noqa: E731
    f["y"] = at(945).reindex(f.index) - at(915).reindex(f.index)
    f["vol"] = at(945).reindex(f.index).diff().rolling(20).std().shift(1)
    return f.dropna()


def fit(d):
    X = d.drop(columns=["y", "vol"])
    sc = StandardScaler().fit(X)
    A, u = np.clip(sc.transform(X), -4, 4), (d.y > 0).astype(int)
    z = np.clip(d.y / d.vol, -3, 3)
    return {"names": list(X), "sc": sc, "sd": float(z.std()),
            "logit": LogisticRegression(C=.003, max_iter=500).fit(A, u),
            "ridge": Ridge(alpha=3000).fit(A, z),
            "boost": HistGradientBoostingClassifier(
                max_iter=80, learning_rate=.03, max_depth=3, min_samples_leaf=80,
                l2_regularization=20, random_state=0).fit(A, u),
            "trees": ExtraTreesClassifier(400, max_depth=5, min_samples_leaf=40,
                                          max_features=.3, random_state=0).fit(A, u)}


def forecast(k, d):
    A = np.clip(k["sc"].transform(d[k["names"]]), -4, 4)
    return (k["logit"].predict_proba(A)[:, 1] + norm.cdf(k["ridge"].predict(A) / k["sd"])
            + k["boost"].predict_proba(A)[:, 1] + k["trees"].predict_proba(A)[:, 1]) / 4


def export(k, through):
    r = lambda a, n=7: [float(f"{x:.{n}g}") for x in np.ravel(a)]  # noqa: E731
    boost = []
    for (p,) in k["boost"]._predictors:
        n = p.nodes
        leaf = n["is_leaf"].astype(bool)
        boost.append({"f": n["feature_idx"].tolist(), "t": [float(x) if np.isfinite(x) else 0.0 for x in n["num_threshold"]],
                      "l": np.where(leaf, -1, n["left"].astype(int)).tolist(),
                      "r": np.where(leaf, -1, n["right"].astype(int)).tolist(), "v": r(n["value"])})
    trees = []
    for e in k["trees"].estimators_:
        t = e.tree_
        v = t.value[:, 0, :]
        trees.append({"f": t.feature.tolist(), "t": [float(x) for x in t.threshold],
                      "l": t.children_left.tolist(), "r": t.children_right.tolist(),
                      "v": r(v[:, 1] / v.sum(axis=1))})
    return {"trained_through": str(through), "features": k["names"],
            "mean": [float(x) for x in k["sc"].mean_], "scale": [float(x) for x in k["sc"].scale_],
            "logit": {"w": k["logit"].coef_[0].tolist(), "b": float(k["logit"].intercept_[0])},
            "ridge": {"w": k["ridge"].coef_.tolist(), "b": float(k["ridge"].intercept_), "sd": k["sd"]},
            "boost": {"b": float(k["boost"]._baseline_prediction[0, 0]), "trees": boost},
            "trees": trees}


def main():
    d = history()
    yr = np.array([x.year for x in d.index])
    last = yr.max()
    k = fit(d[yr < last])
    new = d[yr == last]
    p = pd.Series(forecast(k, new), index=new.index)
    if (OUT / "hybrid.csv.gz").exists():
        h = pd.read_csv(OUT / "hybrid.csv.gz", parse_dates=["date"])
        h = h[h["T"] == lateday.T].set_index("date")["equal"]
        h.index = h.index.date
        gap = (p - h.reindex(p.index)).abs().dropna()
        print(f"against the backtest, {last}: {len(gap)} days, largest difference {gap.max():.4f}")
        if gap.max() > .005:
            sys.exit("FAIL this is not the model that was tested")
    m = export(k, new.index[0])
    mine = [lateday.predict(row, m) for _, row in new.iterrows()]
    worst = float(np.abs(np.array(mine) - p.values).max())
    print(f"against scikit-learn: largest difference {worst:.6f}")
    if worst > 1e-4:
        sys.exit("FAIL the app reads the model differently")
    if "--save" in sys.argv:
        m = export(fit(d), d.index[-1])
        lateday.MODEL_FILE.write_text(json.dumps(m, separators=(",", ":")) + "\n")
        print(f"saved {lateday.MODEL_FILE.name}: {len(d)} days through {d.index[-1]}, "
              f"{lateday.MODEL_FILE.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
