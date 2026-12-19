"""Separate exploratory diversification study. Select on 2018..2021 only.
No use of the 2021-10 onward equity path for choice of signal, threshold or risk.
"""
from base9 import *
from execution9 import engine9
def diversifiers(prices,idx):
    c=prices.loc[:idx[-1]].asfreq('h').ffill()
    d=c[c.index.hour==23]
    a=np.log(d)
    sigma=a.diff().rolling(30).std().shift(1).clip(lower=.005)
    bear=d<d.rolling(200).mean()
    trend=d>d.rolling(50).mean()
    low=d<d.shift().rolling(10).min()
    out={}
    # Fixed family of pullbacks, capitulation, rebound, and positive return shocks.
    for gap in (1,3,7):
        norm=a.diff(gap)/(sigma*np.sqrt(gap))
        for market,regime in [('weak',bear),('strong',~bear)]:
            cases={'fall':norm<-1.5,'turn':(norm.shift(1)<-1.)&(a.diff()>0),
                   'burst':(norm>1.5)&trend,'bounce':low.shift(1,fill_value=False)&(a.diff()>.5*sigma)&(norm<0)}
            for name,event in cases.items():
                for life in [2,5]:
                    out[f'{name}_{gap}_{market}_{life}']=(event&regime).rolling(life,min_periods=1).max()
    return pd.DataFrame(out).reindex(idx,method='ffill').fillna(0)
def choose():
    raw=pd.read_csv(ROOT/'data/cache/p05_sources/BTCUSDT_1h.csv',index_col=0,parse_dates=True).close.loc[:'2021-09-30']
    c=raw.asfreq('h').ffill();p=c.loc['2018-05-01':];idx=p.index
    assert idx[-1]==pd.Timestamp('2021-09-30 23:00',tz='UTC')
    idle=target(c,idx,p*0).eq(0.)
    options=diversifiers(c,idx).mul(idle,axis=0)
    # Reject equivalent signals. Approximate prior at 16bp each way and one-hour delay.
    options=options.T.drop_duplicates().T
    rows=[]
    for name,w in options.items():
        active=w.values>0
        enter=np.flatnonzero(active&~np.r_[False,active[:-1]])+1
        leave=np.flatnonzero(~active&np.r_[False,active[:-1]])+1
        enter=enter[enter<len(p)-1]
        leave=np.r_[leave[leave<len(p)-1],len(p)-1][:len(enter)]
        assert len(enter)==len(leave) and np.all(enter<leave)
        x=np.log1p(.25*(p.values[leave]/p.values[enter]*.9984-1.0016))
        # Assign realized gains at exit for the four separate time subperiods.
        segment=np.bincount(4*leave//len(p),weights=x,minlength=4)
        cut=x.sum()-x.max(initial=0)
        positive=np.maximum(x,0)
        share=positive.max(initial=0)/positive.sum() if positive.sum() else 1.
        score=cut-np.linalg.norm(x.clip(max=0))
        eligible=len(enter)>=12 and (segment>0).sum()>=3 and share<=.4 and score>0
        rows.append(dict(name=name,entries=len(x),segments=int((segment>0).sum()),net=100*np.expm1(x.sum()),without_best=100*np.expm1(cut),score=score,eligible=eligible))
    rank=pd.DataFrame(rows).sort_values(['eligible','score','name'],ascending=[False,False,True])
    first=rank.iloc[0]
    selection=dict(signal=first['name'],eligible=bool(first.eligible),count=len(rank),n_eligible=int(rank.eligible.sum()),through=str(idx[-1]),source=sha(Path(__file__)))
    lock=R/'reserve_choice.json'
    if lock.exists():require(json.loads(lock.read_text())==selection,'selection changed')
    else:lock.write_text(json.dumps(selection,indent=2))
    rank.to_csv(R/'reserve_screen.csv',index=False)
    print(selection,rank.head().round(4).to_string(index=False),flush=True)
    return selection
def evaluate(sel):
    # Top historical signal is always reported. Ineligible signals are negative controls only.
    pred=pd.read_parquet(V8/'results/scores.parquet')
    prices,sets=market();rows=[]
    for period,(f,tape) in sets.items():
        idx=f.index
        base=goal(prices,idx,pred.loc[idx])
        p=pred.loc[idx].filter(like='S3_').mean(axis=1)
        extras=diversifiers(prices,idx)[sel['signal']]
        for n in [len(idx)//3,len(idx)-191]:
            y=diversifiers(prices.loc[:idx[n-1]],idx[:n])[sel['signal']]
            pd.testing.assert_series_equal(y,extras.iloc[:n],check_exact=True)
        w=base+.25*base.eq(0)*extras*(1+.5*p.rolling(24).mean().clip(-1,0)).fillna(0)
        for sc in ('base','standard','stress'):
            x,g,l,costs=engine9(f,tape,w,sc)
            rows.append(dict(period=period,scenario=sc,**metrics(x),**costs,**concentration(x,idx,g,period+'_reserve_'+sc)))
            if sc=='standard':
                pd.DataFrame(dict(target=w,net=x),index=idx).to_parquet(R/f'{period}_reserve.parquet')
    tab=pd.DataFrame(rows)
    tab.to_csv(R/'reserve_report.csv',index=False)
    print(tab[['period','scenario',*SPEC['goal'],'clusters','effective_winners','top_share_pct','without_cluster','without_90d']].round(4).to_string(index=False))
if __name__=='__main__':
    verify()
    evaluate(choose())
