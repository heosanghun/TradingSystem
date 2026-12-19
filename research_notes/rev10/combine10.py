"""Post-hoc sizing check on the least correlated arm. No reoptimization."""
from sources10 import *
def trade_days(log,index,initial):
    if log.empty:return pd.Series(False,index=index)
    delta=log.assign(flow=log.direction*log.units).pivot_table(index='execution_day',columns='asset',values='flow',aggfunc='sum',fill_value=0)
    # Dust below 10 USDT is ignored. Sum close-marked value over each asset.
    quantity=delta.reindex(index,fill_value=0).cumsum()
    assert quantity.min().min()>-1e-6
    return (quantity*initial.loc[index,quantity.columns]).sum(axis=1)>=10
def merged(returns,active):
    labels=episodes(active);z=np.log1p(returns.values)
    items=[]
    for k in np.unique(labels[labels>0]):
        j=np.flatnonzero(labels==k)
        if items and j[0]-items[-1][1]-1<=7:items[-1][1]=j[-1]
        else:items.append([j[0],j[-1]])
    gains=np.array([z[a:b+1].sum() for a,b in items])
    pos=gains.clip(min=0);share=pos/pos.sum() if pos.sum() else pos
    return dict(merged_count=len(items),positive=int((gains>0).sum()),top_group=100*share.max(initial=0),effective_groups=1/(share@share) if share.sum() else 0,
                without_group=100*np.expm1(z.sum()-pos.max(initial=0)))
def main():
    check()
    b,frame,prices=get_data()
    btc=prices.resample('D').last()
    c,vol=inputs();sig=signals(c,btc)
    rows=[];outputs=[]
    xx=hourly_features(pd.concat([b[kd.COLS],frame[kd.COLS]])).loc[frame.index].values
    w=base(prices,frame);pol=load_policy('kd')
    for tag,end in [('long','2026-10'),('short','2024-07')]:
        f=frame.loc[:end];days=f.index[f.index.hour==0]
        for mode,imp in [('normal',.001),('stress',.002)]:
            ac=simulate(f,w.loc[f.index],xx[:len(f)],pol,imp*.6,True,capital=800000.)
            full=simulate(f,w.loc[f.index],xx[:len(f)],pol,imp*.6,True)
            hh=pd.Series(ac['state'][:,0]>0,index=f.index).resample('D').max()
            ref=pd.Series(full['state'][:,0]>0,index=f.index).resample('D').max()
            alts=pd.read_csv(OUT10/f'nav_{tag}_{mode}.csv',index_col=0,parse_dates=True)
            h=daily(pd.Series(ac['r'],index=f.index))
            ref_r=daily(pd.Series(full['r'],index=f.index))
            np.testing.assert_allclose(alts.core,(1+h).cumprod(),rtol=1e-12)
            cover=pd.Series(False,index=days)
            for key in sig:
                n,l=execute(c.loc[days],vol.loc[days],sig[key].loc[days],imp)
                np.testing.assert_allclose(n,alts[key],rtol=1e-12)
                cover|=trade_days(l,days,c)
            pull,l=execute(c.loc[days],vol.loc[days],sig['pullback'].loc[days],imp,capital=200000.)
            outputs.append(l.assign(window=tag,cost=mode))
            exposed=trade_days(l,days,c)
            mixed=.8*alts.core+.2*pull
            stream=pd.DataFrame({'btc':ref_r,'reserved_core':h,'pullback':asret(pull),'combined':asret(alts.combined),'plus':asret(mixed)})
            stream.to_csv(OUT10/f'combined_{tag}_{mode}.csv')
            for key,flag in [('btc',ref),('reserved_core',hh),('pullback',exposed),('combined',hh|cover),('plus',hh|exposed)]:
                r=stream[key]
                rows.append(dict(window=tag,cost=mode,model=key,**daily_stats(r),**merged(r,flag),**tail(r),active_days=int(flag.sum()),
                        **alpha(r,btc.pct_change().loc[days]),corr_btc_strategy=r.corr(ref_r)))
    pd.concat(outputs).to_csv(OUT10/'pullback_ledger.csv',index=False)
    report=pd.DataFrame(rows)
    report.to_csv(OUT10/'merged.csv',index=False)
    print(report.query('cost=="normal"')[['window','model','cum_return_pct','sharpe','sortino','mdd_pct','merged_count','top_group','effective_groups','without_group','no90']].round(3).to_string(index=False))
if __name__=='__main__':main()
