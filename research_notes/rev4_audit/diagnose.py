"""Explain Sharpe conventions and the dead band. No candidate selection on test returns."""
from base import *

def sr(x):
    return float(np.mean(x)/np.std(x,ddof=1)*np.sqrt(8760))
def profile(x):
    return dict(n=len(x),arithmetic_sr=sr(x),log_sr=sr(np.log1p(x)),
                annual_mean_pct=float(x.mean()*876000),volatility_pct=float(x.std(ddof=1)*np.sqrt(8760)*100),
                cumulative_pct=float(100*(np.prod(1+x)-1)))
def benchmark(test):
    m,res=score(test,np.ones(len(test)))
    net=res.bar_net_returns
    np.testing.assert_allclose(net,np.load(RUN/'common/BH_returns.npy'),atol=1e-14,rtol=0)
    assert abs(sr(net)-m['sharpe'])<1e-12
    direct=test.close.to_numpy()/np.r_[test.open.iloc[0],test.close.values[:-1]]-1
    assert np.array_equal(direct[2:],net[2:])
    assert net[0]==0 and net[1]<direct[1]
    p=dict(rev3=profile(net),first_open_no_cost=profile(direct),rev3_gross=profile(res.bar_gross_returns),
      raw_open=float(test.open.iloc[0]),first_close=float(test.close.iloc[0]),last_close=float(test.close.iloc[-1]),
      implied_annual_rf_for_minus008=float((net.mean()+.08*net.std(ddof=1)/np.sqrt(8760))*8760),
      paper=dict(printed_sr=-.08,printed_cumulative_pct=-3.5))
    (OUT/'sharpe.json').write_text(json.dumps(p,indent=2))
    print(p)

def main():
    btc=bars()
    test=btc.loc['2021-10-01':]
    benchmark(test)
    raw=pd.read_parquet(OUT/'scores.parquet')
    folds=list(split_folds(btc.index,CFG))
    report=[]; vals=[]
    for seed,ds in raw.groupby("seed"):
        paths={i:[] for i in [0,.25,.5]}
        for f in folds:
            d=ds.loc[ds.fold.eq(f.number)]
            assert np.array_equal(d.time.to_numpy(),btc.index[np.r_[f.val,f.test]].to_numpy())
            y=d.z.to_numpy()
            ix=f.labeled('val',24)
            for b in paths:
                w=execute(y[:len(ix)],A,b)
                m,_=score(btc.iloc[ix],w)
                vals.append(dict(seed=seed,fold=f.number,band=b,**m))
                paths[b].append(execute(y[len(f.val):],A,b))
        for b,ws in paths.items():
            m,bt=score(test,np.concatenate(ws))
            if b==.5:
                np.testing.assert_allclose(bt.bar_net_returns,np.load(RUN/f'study3/S3_s{seed}_returns.npy'),rtol=0,atol=1e-14)
            report.append(dict(seed=seed,band=b,**m))
    val=pd.DataFrame(vals)
    val.to_csv(OUT/'validation.csv',index=False)
    table=val.pivot(index=['seed','fold'],columns='band',values='sharpe')
    assert table[.5].ge(table.max(axis=1)).all()
    print('strict wins, ties, flat wins',int(table[.5].gt(table[[0,.25]].max(axis=1)).sum()),int(table[.5].eq(table[[0,.25]].max(axis=1)).sum()),len(val.query('band == .5 and cash_pct == 100')))
    data=pd.DataFrame(report)
    data.to_csv(OUT/'bands.csv',index=False)
    print(data.groupby('band')[['cum_return_pct','gross_pct','sharpe','cash_pct','entries','long_hours']].mean())
    t=raw[raw.split.eq('test')]
    summary={}
    for field in ['teacher','z']:
        a=t[field]
        summary[field]=dict(mean=a.mean(),std=a.std(),min=a.min(),max=a.max(),positive=int(sum(a>0)),above_half=int(sum(a>.5)),below_minus_half=int(sum(a<-.5)))
    summary.update(n=len(t),corr=t.teacher.corr(t.z),within_fold_corr_mean=float(np.mean([d.teacher.corr(d.z) for _,d in t.groupby(['seed','fold'])])))
    print(summary)
    (OUT/'diagnosis.json').write_text(json.dumps(summary,indent=2,default=float))
if __name__=='__main__': main()
