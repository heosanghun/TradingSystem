"""A small, unlevered sleeve only when the original P61 ensemble is in cash."""
from common8 import *
from policy import latch
def sleeves(c,idx):
    h=c.loc[:idx[-1]].asfreq('h').ffill()
    d=h[h.index.hour==23]
    prev=d.shift()
    above=lambda n:d>d.rolling(n).mean()
    high=lambda n:d>prev.rolling(n).max()
    low=lambda n:d<prev.rolling(n).min()
    up=d.pct_change(1)>0
    def recent(flag,n):return flag.astype(int).rolling(n,min_periods=1).max()>0
    rules={
        'channel':latch(high(20),low(10)),
        'short_break':latch(high(10)&above(50),low(5)|~above(50)),
        'pullback':recent(above(200)&low(5),3),
        'rebound':recent(low(10).shift(1,fill_value=False)&up,3),
        'momentum':above(50)&(d.pct_change(14)>0),
        'reversal':recent((d.pct_change(3)<-.05)&above(200),5),
        'confirmation':recent(high(5)&above(200),5),
        'slow':above(200)&(d.pct_change(60)>0),
    }
    return pd.DataFrame(rules).astype(float).reindex(idx,method='ffill').fillna(0)
def extra(c,idx,base,z,key):
    # A zero baseline can originate from an explicit risk veto; use the untrimmed base for eligibility.
    require(base.index.equals(idx) and z.index.equals(idx),'clock')
    risk=(1+.5*z.rolling(24).mean().clip(-1,0)).fillna(0)
    return (.25*sleeves(c,idx)[key]*risk).where(base==0.,0.)

def before():
    raw=pd.read_csv(ROOT/'data/cache/p05_sources/BTCUSDT_1h.csv',index_col=0,parse_dates=True).close.loc[:'2021-09-30']
    require(raw.index.is_unique and raw.index.is_monotonic_increasing,'bad history')
    c=raw.asfreq('h').ffill()
    p=c.loc['2018-05-01':]
    require(p.index[-1]==pd.Timestamp('2021-09-30 23:00',tz='UTC'),'cutoff')
    idx=p.index
    w=target(c,idx,p*0)
    a=sleeves(c,idx).mul(.25*w.eq(0),axis=0)
    # Independent funded sleeve PnL, fixed quantity until exit. Signals at hour close, fill NEXT hour close.
    rows=[]
    for key,s in a.items():
        mask=s.gt(0).to_numpy()
        enter=np.flatnonzero(mask & ~np.r_[False,mask[:-1]])+1
        leave=np.flatnonzero(~mask & np.r_[False,mask[:-1]])+1
        enter=enter[enter<len(p)-1]
        leave=np.r_[leave[leave<len(p)-1],len(p)-1][:len(enter)]
        require(len(enter)==len(leave) and np.all(enter<leave),'trades')
        ratios=p.to_numpy()[leave]/p.to_numpy()[enter]
        g=np.log(1+.25*(ratios*(1-.0016)-(1+.0016)))
        # Sum log gains after dropping the top trade and charge a penalty for downside.
        score=g.sum()-max(0,g.max(initial=0))-np.sqrt(np.sum(np.minimum(g,0)**2))
        rows.append(dict(rule=key,entries=len(g),net_pct=100*np.expm1(g.sum()),without_best_pct=100*np.expm1(g.sum()-g.max(initial=0)),score=score))
    rank=pd.DataFrame(rows).sort_values(['score','rule'],ascending=[False,True])
    print(rank.round(5).to_string(index=False))
    win=rank.loc[rank.entries>=10].iloc[0]
    freeze=dict(chosen=win.rule,positive=bool(win.score>0),cutoff=str(idx[-1]),hashes={f:sha(HERE/f) for f in ['overlay.py','design.json','infer8.py','evaluate8.py','common8.py']})
    out=RES/'selection.json'
    if out.exists():require(freeze==json.loads(out.read_text()),'selection changed')
    else:out.write_text(json.dumps(freeze,indent=2))
    rank.to_csv(RES/'ranking.csv',index=False)
if __name__=='__main__':before()
