"""Common option strategies on REAL same-day SPY option prices. Reads
research_data/ only.

    uv run python scripts/fetch_research_data.py          # once
    uv run python scripts/backtest_strategies.py [--slip 4]

Trend, momentum, opening range breakout, mean reversion, VWAP, iron condors and
butterflies, credit spreads, straddles, and the blend from backtest_hybrid.py
when its forecasts are there. Every rule was fixed before its results were seen.
Each leg pays the slippage (cents a share, default 2) plus $0.65 each way; a
position held to expiry settles at its intrinsic value for free.

About 45 rules are tried, so one or two will look good by luck. Read `t` (3 or
more is worth a second look) and whether BOTH halves made money.

RESULT, 2026-12-28 (669 sessions): buying options on any direction rule was not
distinguishable from zero, and buying at 15:30 clearly lost. One lead: at 15:30
a credit spread in the blend's direction made $8 a trade (t 3.8) at 2c slippage,
but $4 at 4c, with nothing in the newer half. Track it; do not trade it.
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).parent))
from fetch_research_data import ET, OUT, read_bars  # noqa: E402

ap=argparse.ArgumentParser(); ap.add_argument('--slip',type=float,default=2.0); SLIP=ap.parse_args().slip
def options():
    out=[]
    for x in sorted((OUT/'options').glob('*.csv.gz')):
        z=pd.read_csv(x)
        if len(z): z['d']=pd.Timestamp(x.name[:10]).date(); out.append(z)
    z=pd.concat(out); t=pd.to_datetime(z.t,utc=True).dt.tz_convert(ET); z['m']=t.dt.hour*60+t.dt.minute
    return z.drop(columns='t').rename(columns={'strike':'k'})
S=read_bars('spy_raw/*.csv.gz'); o=options(); vx=pd.read_csv(OUT/'VIX1D.csv.gz',parse_dates=['date']).set_index('date').close; vx.index=vx.index.date
S['d']=S.index.date; S['m']=S.index.hour*60+S.index.minute; full=S; S=S[(S.m>=570)&(S.m<960)]
P={(d,s):g for (d,s),g in o.groupby(['d','side'])}
days=[d for d,g in S.groupby('d') if len(g)==26 and (d,'C') in P and (d,'P') in P]
daily=S.groupby('d').agg(o=('o','first'),c=('c','last')); c=daily.c; dl=c.diff()
f=pd.DataFrame({'pc':c.shift(1),'s20':c.rolling(20).mean().shift(1),'s50':c.rolling(50).mean().shift(1),'r5':(c/c.shift(5)-1).shift(1),
 'rsi2':(dl.clip(lower=0).ewm(alpha=.5).mean()/dl.abs().ewm(alpha=.5).mean()*100).shift(1),'v':vx.reindex(c.index).ffill().shift(1)}); f['vmed']=f.v.rolling(60).median()
class Day:
    def __init__(s,d):
        s.d=d; g=S[S.d==d].set_index('m'); s.g=g; s.f=f.loc[d]; s.T={}
        for q in 'CP':
            x=P[(d,q)]; s.T[q]=x.pivot_table(index='m',columns='k',values='o'),x.pivot_table(index='m',columns='k',values='c'),x.pivot_table(index='m',columns='k',values='h'),x.pivot_table(index='m',columns='k',values='l')
        s.close=g.c.iloc[-1]; s.sig=s.f.v/100/252**.5
        s.vw=(g.v*(g.h+g.l+g.c)/3).cumsum()/g.v.cumsum()
    def spot(s,m): return s.g.o[m]
    def px(s,q,k,m):
        if m>=960: return max(0,(s.close-k)*(1 if q=='C' else -1))
        O,C=s.T[q][:2]
        if k in O.columns:
            if m in O.index and O.at[m,k]>0: return O.at[m,k]
            a=C[k][C.index<m].dropna()
            if len(a) and a.index[-1]>=m-30: return a.iloc[-1]
        return None
def trade(D,legs,m0,m1,stop=None,tp=None):
    """legs: (qty,side,strike). Returns $ P&L per 1 contract set, risk $"""
    def val(m):
        v=[D.px(q,k,m) for _,q,k in legs]; return None if any(x is None for x in v) else sum(n*x for (n,_,_),x in zip(legs,v))
    e=val(m0)
    if e is None: return None
    n=len(legs); cost=n*(SLIP+.65)
    if (e<=0.02 and all(l[0]>0 for l in legs)): return None
    x=None
    for m in range(m0+15,m1,15):
        if stop is None and tp is None: break
        v=val(m)
        if v is None: continue
        p=v-e
        if (stop and p<=-stop*abs(e)) or (tp and p>=tp*abs(e)): x=v;break
    if x is None: x=val(m1); fee2=0 if m1>=960 else cost
    else: fee2=cost
    if x is None: return None
    k=[l[2] for l in legs]; risk=abs(e)*100 if e>0 else (WING[0]*100-abs(e)*100)
    return (x-e)*100-cost-fee2, max(risk,1)
WING=[3]
def atm(D,m): return float(round(D.spot(m)))
def lng(sig,m0,m1=945,**kw):
    def r(D):
        s=sig(D); 
        if not s: return None
        m=m0 if isinstance(m0,int) else m0(D)
        if m is None: return None
        return trade(D,[(1,'C' if s>0 else 'P',atm(D,m))],m,m1,**kw)
    return r
def spr(sig,m0,m1=945,w=3,**kw):
    def r(D):
        s=sig(D); 
        if not s: return None
        m=m0 if isinstance(m0,int) else m0(D)
        if m is None: return None
        k=atm(D,m); q='C' if s>0 else 'P'; return trade(D,[(1,q,k),(-1,q,k+w*np.sign(s))],m,m1,**kw)
    return r
def orb(D,n=30,last=840):
    g=D.g; hi=g.h[g.index<570+n].max(); lo=g.l[g.index<570+n].min()
    for m in range(570+n,last,15):
        if g.c[m]>hi: return 1,m+15
        if g.c[m]<lo: return -1,m+15
    return 0,None
def rem(m): return ((960-m)/390)**.5
def cr(kind,m0,dist=1.,w=3,m1=960,filt=lambda D:True,sig=None,**kw):
    def r(D):
        if not filt(D): return None
        m=m0 if isinstance(m0,int) else m0(D)
        if m is None: return None
        p=D.spot(m); z=dist*D.sig*rem(m)*p; c=float(np.ceil(p+z)) if dist else atm(D,m); u=float(np.floor(p-z)) if dist else atm(D,m); WING[0]=w
        L=[]; kk=kind if sig is None else ('put' if sig(D)>0 else 'call' if sig(D)<0 else None)
        if kk is None: return None
        if kk in('both','call'): L+=[(-1,'C',c),(1,'C',c+w)]
        if kk in('both','put'): L+=[(-1,'P',u),(1,'P',u-w)]
        return trade(D,L,m,m1,**kw)
    return r
sg=np.sign; trend=lambda D:sg(D.f.pc-D.f.s20); gap=lambda D:sg(D.g.o[570]-D.f.pc) if abs(D.g.o[570]/D.f.pc-1)>.25*D.sig else 0
vwap=lambda m:(lambda D:sg(D.spot(m)-D.vw[m-15]))
def vrev(m): return lambda D:(-sg(D.spot(m)-D.vw[m-15]) if abs(D.spot(m)/D.vw[m-15]-1)>.4*D.sig else 0)
agree=lambda *a:(lambda D:(lambda v:v[0] if len(set(v))==1 else 0)([x(D) for x in a]))
o1=lambda D:orb(D)[0]; t1=lambda D:orb(D)[1]; o0=lambda D:orb(D,15)[0]; t0=lambda D:orb(D,15)[1]
lh=lambda D:sg(D.spot(600)/D.f.pc-1)
R={'always CALL 9:45':lng(lambda D:1,585),'always PUT 9:45':lng(lambda D:-1,585),
'trend (20-day avg)':lng(trend,585),'momentum (5-day)':lng(lambda D:sg(D.f.r5),585),'mean reversion (RSI2)':lng(lambda D:1 if D.f.rsi2<15 else -1 if D.f.rsi2>85 else 0,585),
'gap: follow':lng(gap,585),'gap: fade':lng(lambda D:-gap(D),585),'ORB 15 min':lng(o0,t0),'ORB 30 min':lng(o1,t1),'ORB 30, stop -50%':lng(o1,t1,stop=.5),'ORB 30, stop -50% / +100%':lng(o1,t1,stop=.5,tp=1),
'ORB 30 debit spread':spr(o1,t1),'ORB 30 + trend':lng(agree(o1,trend),t1),'VWAP side 10:30':lng(vwap(630),630),'VWAP snap-back 12:00':lng(vrev(720),720),'VWAP + ORB + trend blend':lng(agree(o1,trend,vwap(630)),lambda D:max(t1(D) or 0,630) or None),
'first half-hour -> last':lng(lh,930,960),'day so far -> last 30m':lng(lambda D:sg(D.spot(930)/D.f.pc-1),930,960),
'iron condor 1.0 sigma 10:00':cr('both',600),'iron condor 1.0s, stop 2x':cr('both',600,stop=2),'iron condor 0.7s 10:00':cr('both',600,.7),'iron condor 1.0s 12:00':cr('both',720),'iron condor, high IV only':cr('both',600,filt=lambda D:D.f.v>D.f.vmed),'iron condor, low IV only':cr('both',600,filt=lambda D:D.f.v<=D.f.vmed),
'iron butterfly 10:00 w5':cr('both',600,0,5),'iron butterfly, out 15:00':cr('both',600,0,5,900),'put credit spread 0.7s':cr('put',600,.7),'call credit spread 0.7s':cr('call',600,.7),'credit spread with trend':cr('x',600,.5,sig=trend),'credit spread with ORB':cr('x',t1,.5,sig=o1),
'long straddle 9:45':lambda D:trade(D,[(1,'C',atm(D,585)),(1,'P',atm(D,585))],585,945)}
if (OUT/'hybrid.csv.gz').exists():
    h=pd.read_csv(OUT/'hybrid.csv.gz',parse_dates=['date']).set_index('date'); h.index=h.index.date
    for T in(585,630,720,930):
        for k in('equal','stack'):
            z=h[h['T']==T]; pr=dict(zip(z.index,z[k])); 
            def f1(D,pr=pr,a=.55,b=.5 if T<900 else .45): p=pr.get(D.d); return 0 if p is None or np.isnan(p) else 1 if p>=a else -1 if p<b else 0
            R[f'hybrid {k} {T//60}:{T%60:02d} buy']=lng(f1,T,960 if T>900 else 945); R[f'hybrid {k} {T//60}:{T%60:02d} credit']=cr('x',T,.5,sig=f1)
DD=[Day(d) for d in days if f.loc[d].notna().all()]; cut=DD[len(DD)//2].d
print(len(DD),'sessions',DD[0].d,DD[-1].d,'halves split',cut)
print(f'{"rule":30} {"n":>4} {"win":>5} {"$/trade":>8} {"t":>5} {"1st half":>9} {"2nd half":>9} {"ret/risk":>8} {"worst":>7}')
out={}
for n,r in R.items():
    x=[(D.d,)+q for D in DD for q in [r(D)] if q]
    if len(x)<30: print(n,len(x),'too few'); continue
    X=pd.DataFrame(x,columns=['d','p','r']); a,b=X[X.d<cut].p,X[X.d>=cut].p; out[n]=X
    print(f'{n:30} {len(X):4d} {(X.p>0).mean():5.0%} {X.p.mean():8.2f} {X.p.mean()/X.p.std()*len(X)**.5:5.1f} {a.mean():9.2f} {b.mean():9.2f} {X.p.sum()/X.r.sum():8.1%} {X.p.min():7.0f}')
