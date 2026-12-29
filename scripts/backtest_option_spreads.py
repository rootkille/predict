"""Credit spreads at 15:30 in the direction of the blend, with and without option
activity, at real SPY same-day prices. Unseen days only, 2025 onward.

    uv run python scripts/fetch_research_data.py                              # once
    uv run --with scikit-learn python scripts/backtest_option_spreads.py

RESULT, 2026-12-29, calls at least 5 points from 50%: with option data up to
15:15, $10.01 a trade at 2c slippage and $6.01 at 4c (232 trades, both halves
alike); the blend alone $7.04 and $3.04 (155 trades). Weaker calls earned little.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import backtest_news_options as bn  # noqa: E402

# the pricing code and rules from backtest_strategies.py, without its own run
src = (HERE / 'backtest_strategies.py').read_text().split("\nsg=np.sign; trend")[0]
sys.argv = sys.argv[:1]
exec(src)


def forecasts(cut):
    """Option inputs up to `cut`, still forecasting from 15:30."""
    X, cols = bn.with_blend(bn.option_inputs([cut]).reset_index().drop(columns='T'))
    return bn.quarters(X, ['blend'] + cols)


A = {c: forecasts(c) for c in (930, 915)}
h=pd.read_csv(OUT/'hybrid.csv.gz'); h=h[h['T']==930].set_index('date').equal
ok={str(d):d for d in days}
P0={'old blend':h}|{f'with options, data to {c//60}:{c%60:02d}':a.set_index('date').p for c,a in A.items()}
test=[d for d in A[930].date if d in ok and d in set(A[915].date)]; D={d:Day(ok[d]) for d in test}; print(len(test),'unseen days',test[0],test[-1])
for SLIP in(2.,4.):
    print('slippage',SLIP,'cents')
    for band in(.05,.03,0):
        for nm,p in P0.items():
            r=[]
            for d in test:
                q=p.get(d)
                if q is None or abs(q-.5)<max(band,1e-9): continue
                x=cr('x',930,.5,sig=lambda _,q=q:np.sign(q-.5))(D[d])
                if x: r.append((d,x[0]))
            z=pd.Series(dict(r)); k=[z[i] for i in z.index if i<test[len(test)//2]]; m=[z[i] for i in z.index if i>=test[len(test)//2]]
            print(f'  band {band:.2f} {nm:32} n={len(z)} avg ${z.mean():+.2f} t={z.mean()/z.std()*len(z)**.5:+.1f} win {(z>0).mean():.0%} worst {z.min():.0f} | halves {np.mean(k):+.2f} {np.mean(m):+.2f}')
    r=pd.Series([np.mean([v[0] for v in(cr(s,930,.5)(D[d]) for s in('put','call')) if v] or [np.nan]) for d in test]).dropna(); print(f'  no forecast, average of both sides ${r.mean():+.2f}')
