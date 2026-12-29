"""Fit the option part of the 3:30 PM signal; writes src/predict/optionflow_model.json.

    uv run python scripts/fetch_research_data.py                       # refresh history
    uv run --with scikit-learn python scripts/backtest_hybrid.py       # refresh the blend
    uv run --with scikit-learn python scripts/train_optionflow.py      # check only
    uv run --with scikit-learn python scripts/train_optionflow.py --save

Retrain every quarter: that is how it was tested. First a model trained without
the newest quarter must give the backtest's forecasts for it, read the app's way.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
import backtest_news_options as bn  # noqa: E402
from predict import optionflow  # noqa: E402


def export(d, cols):
    u = (d.y > 0).astype(int)
    sc = StandardScaler().fit(d[cols])
    A = sc.transform(d[cols]).clip(-3, 3)
    lr = LogisticRegression(C=.01, max_iter=500).fit(A, u)
    et = ExtraTreesClassifier(200, max_depth=4, min_samples_leaf=25, max_features=.4, random_state=0).fit(A, u)
    trees = []
    for e in et.estimators_:
        t = e.tree_
        v = t.value[:, 0, :]
        trees.append({"f": t.feature.tolist(), "t": [float(x) for x in t.threshold],
                      "l": t.children_left.tolist(), "r": t.children_right.tolist(),
                      "v": [float(f"{x:.7g}") for x in v[:, 1] / v.sum(axis=1)]})
    return {"trained_through": str(d.date.iloc[-1]), "days": len(d), "features": cols,
            "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
            "logit": {"w": lr.coef_[0].tolist(), "b": float(lr.intercept_[0])}, "trees": trees}


def main():
    X, cols = bn.with_blend(bn.option_inputs([optionflow.CUT]).reset_index().drop(columns="T"))
    cols = ["blend"] + cols
    want = bn.quarters(X, cols).set_index("date").p
    q = pd.PeriodIndex(X.date, freq="Q")
    new = X[q == q.max()]
    m = export(X[q < q.max()], cols)
    mine = [optionflow.predict(r[cols[1:]].astype(float), 1 / (1 + np.exp(-r.blend)), m) for _, r in new.iterrows()]
    worst = float(np.abs(np.array(mine) - want[new.date].values).max())
    print(f"against the backtest, {q.max()}: {len(new)} days, largest difference {worst:.6f}")
    if worst > 1e-4:
        sys.exit("FAIL this is not the model that was tested")
    if "--save" in sys.argv:
        optionflow.MODEL_FILE.write_text(json.dumps(export(X, cols), separators=(",", ":")) + "\n")
        print(f"saved {optionflow.MODEL_FILE.name}: {len(X)} days through {X.date.iloc[-1]}, "
              f"{optionflow.MODEL_FILE.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
