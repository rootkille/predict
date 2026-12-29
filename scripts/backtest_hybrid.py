"""Can a blend of models call the rest of the day? Reads research_data/ only.

    uv run python scripts/fetch_research_data.py                              # once
    uv run --with scikit-learn python scripts/backtest_hybrid.py

Logistic, ridge, boosted trees and random trees, alone and blended, on the
overnight gap, the session so far, VWAP, volume, volatility and nine other
markets. Each year is forecast by models trained only on earlier years. The mix
is judged on 2019-2022, then scored once on 2023 onward.

RESULT, 2026-12-28: no model or blend beat always saying "up" for a forecast
made between 09:30 and 14:00. From 15:30 to the close the confident calls were
right 52-55% of the time in most years, about 2 basis points a call. That is
smaller than the cost of buying an option. Forecasts are saved to
research_data/hybrid.csv.gz for backtest_strategies.py.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).parent))
from fetch_research_data import OUT, read_bars  # noqa: E402

from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.ensemble import HistGradientBoostingClassifier as HGB,ExtraTreesClassifier as ET
from sklearn.preprocessing import StandardScaler
from joblib import Parallel,delayed
from scipy.stats import norm
S='SPY QQQ IWM TLT HYG GLD SMH XLF UUP EEM'.split()
B={s:read_bars(f'stocks/{s}_*.csv.gz') for s in S}
vix=pd.read_csv(OUT/'VIX.csv.gz',parse_dates=['date']).set_index('date').close; vix.index=vix.index.date
def grid(s,col):
    d=B[s]; return pd.pivot_table(pd.DataFrame({'d':d.index.date,'m':d.index.hour*60+d.index.minute,'x':d[col].values}),index='d',columns='m',values='x')
C={s:grid(s,'c') for s in S}; O={s:grid(s,'o') for s in S}; V=grid('SPY','v'); Hh=grid('SPY','h'); Ll=grid('SPY','l')
days=[d for d in C['SPY'].index if d in C['SPY'].index and not np.isnan(C['SPY'].at[d,945]) and not np.isnan(O['SPY'].at[d,570])
      and V.loc[d,780:945].notna().all() and V.at[d,945]>1e5]
def px(s,m):  # last trade price before minute m
    c=C[s].reindex(days); return c.loc[:,[k for k in c.columns if k<m]].ffill(axis=1).iloc[:,-1]
def data(T):
    F={}; lg=np.log
    close={s:lg(C[s].reindex(days)[945]) for s in S}; op={s:lg(O[s].reindex(days)[570]) for s in S}
    now={s:lg(px(s,T)) for s in S}
    r=close['SPY'].diff(); vol=r.rolling(20).std().shift(1)
    for s in S:
        F[s+'_gap']=now[s]-close[s].shift(1)          # overnight + session so far
        F[s+'_r1']=close[s].diff().shift(1); 
        if s in('SPY','QQQ','TLT','HYG'): F[s+'_r5']=close[s].diff(5).shift(1); F[s+'_r20']=close[s].diff(20).shift(1)
    F['on']=(op['SPY'] if T>570 else now['SPY'])-close['SPY'].shift(1)
    F['pre_late']=now['SPY']-lg(px('SPY',max(T-90,300)))
    if T>570:
        F['sess']=now['SPY']-op['SPY']; F['first']=lg(px('SPY',585))-op['SPY']
        cols=[k for k in V.columns if 570<=k<T]; hi=lg(Hh.reindex(days)[cols].max(axis=1)); lo=lg(Ll.reindex(days)[cols].min(axis=1))
        F['pos']=(now['SPY']-lo)/(hi-lo+1e-6)-.5; F['rng']=(hi-lo)/vol
        v=V.reindex(days)[cols].sum(axis=1); F['relv']=lg(v/v.rolling(20).mean().shift(1))
        vw=(V.reindex(days)[cols]*C['SPY'].reindex(days)[cols]).sum(axis=1)/v; F['vwap']=now['SPY']-lg(vw)
    F['lasthr']=(close['SPY']-lg(px('SPY',900))).shift(1); F['prevsess']=(close['SPY']-op['SPY']).shift(1)
    F=pd.DataFrame(F); 
    for k in F: 
        if k not in('pos','rng','relv'): F[k]=F[k]/vol
    c=close['SPY'].shift(1); F['sma50']=(c-c.rolling(50).mean())/vol/7; F['sma200']=(c-c.rolling(200).mean())/vol/14
    x=vix.reindex(days).ffill(); F['vix']=lg(x).shift(1); F['dvix']=lg(x).diff().shift(1); F['vix20']=lg(x/x.rolling(20).mean()).shift(1); F['vrp']=lg(x/100/16/r.rolling(20).std()).shift(1)
    dt=pd.DatetimeIndex(days); 
    for k in(0,4): F[f'dow{k}']=(dt.dayofweek==k)*1.
    F['tom']=((dt.day>=28)|(dt.day<=3))*1.
    F['y']=close['SPY']-now['SPY']; F['vol']=vol
    return F.dropna()
def job(T,yr,extra=None):   # extra: more inputs, one row per day
    D=data(T)
    if extra is not None: D=D.join(extra(D) if callable(extra) else extra,how='inner')
    ys=np.array([d.year for d in D.index]); tr,te=D[ys<yr],D[ys==yr]; X=tr.drop(columns=['y','vol']);Z=te.drop(columns=['y','vol'])
    sc=StandardScaler().fit(X); A,Bz=np.clip(sc.transform(X),-4,4),np.clip(sc.transform(Z),-4,4); u=(tr.y>0).astype(int)
    P={'base':np.full(len(te),u.mean())}
    P['logit']=LogisticRegression(C=.003,max_iter=500).fit(A,u).predict_proba(Bz)[:,1]
    yz=np.clip(tr.y/tr.vol,-3,3); m=Ridge(alpha=3000).fit(A,yz); P['ridge']=norm.cdf(m.predict(Bz)/yz.std())
    P['boost']=HGB(max_iter=80,learning_rate=.03,max_depth=3,min_samples_leaf=80,l2_regularization=20,random_state=0).fit(A,u).predict_proba(Bz)[:,1]
    P['trees']=ET(400,max_depth=5,min_samples_leaf=40,max_features=.3,random_state=0,n_jobs=1).fit(A,u).predict_proba(Bz)[:,1]
    r=pd.DataFrame(P,index=te.index); r['y']=te.y; r['T']=T; r['yr']=yr; return r
if __name__=='__main__':
    TS=[570,585,630,720,840,930]
    R=pd.concat(Parallel(6)(delayed(job)(T,y) for T in TS for y in range(2018,2027))); M=['logit','ridge','boost','trees']; R['equal']=R[M].mean(axis=1); lo=lambda p:np.log(p/(1-p))
    R['stack']=np.nan
    for T in TS:
        for y in range(2019,2027):
            a=R[(R['T']==T)&(R.yr<y)]; b=(R['T']==T)&(R.yr==y)
            # stacked weights: learned only from earlier unseen-year forecasts, shrunk to the base rate
            L=LogisticRegression(C=.05).fit(lo(a[M])-lo(a[['base']]).values,(a.y>0)*1); R.loc[b,'stack']=L.predict_proba(lo(R.loc[b,M])-lo(R.loc[b,['base']]).values)[:,1]
    R.rename_axis('date').reset_index().to_csv(OUT/'hybrid.csv.gz',index=False)
    rng=np.random.default_rng(1)
    for nm,lohi in(('SELECT 2019-2022',(2019,2022)),('FINAL 2023-2026',(2023,2026))):
        print('\n==',nm)
        for T in TS:
            g=R[(R['T']==T)&R.yr.between(*lohi)]; up=(g.y>0).values; print(f'{T//60:02d}:{T%60:02d} n={len(g)} always-up {up.mean():.1%} brier {((g.base-up)**2).mean():.4f}')
            for k in M+['equal','stack']:
                p=g[k].values; ok=(p>.5)==up; df=ok*1.-up; se=df.std()/len(df)**.5; e=abs(p-g.base.values); top=e>=np.quantile(e,.8); sg=np.sign(p-g.base.values)
                edge=(sg*(g.y-g.y.mean())*1e4).values
                print(f'   {k:6} acc {ok.mean():.1%} ({df.mean():+.1%} ±{1.96*se:.1%}) brier {((p-up)**2).mean():.4f} | top20% acc {ok[top].mean():.1%} vs up {up[top].mean():.1%} | timing {edge.mean():+.1f}bp t={edge.mean()/edge.std()*len(edge)**.5:+.1f} | >=60%:{(p>=.6).sum()} hit {up[p>=.6].mean() if (p>=.6).any() else np.nan:.0%} <=40%:{(p<=.4).sum()} hit {1-up[p<=.4].mean() if (p<=.4).any() else np.nan:.0%}')
