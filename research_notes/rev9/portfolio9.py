from execution9 import *
def components(prices,idx):
    c=prices.loc[:idx[-1]].asfreq('h').ffill()
    day=c[c.index.hour==23]
    budget=daily_budget(day).reindex(idx[idx.hour==23])
    log=np.log(c).diff()
    vol=log.rolling(720).std()*np.sqrt(8760)
    down=(log.clip(upper=0).pow(2).rolling(168).mean()*17520)**.5
    exposure=(.55/pd.concat([vol,down],axis=1).max(axis=1).clip(lower=1e-6)).clip(upper=1)
    approved=candidates(prices,idx,pd.Series(0.,index=idx)).votes12.gt(0)
    return budget.reindex(idx).ffill().fillna(0),exposure.loc[idx]*approved
def plans(prices,p):
    idx=p.index
    d,h=components(prices,idx)
    z={k:p.filter(like=k+'_').mean(axis=1) for k in ('S0','S1','S2','S3','S4')}
    z['off']=p.iloc[:,0]*0.
    def attenuation(k):
        return (1+.5*z[k].rolling(24).mean().clip(-1,0)).fillna(0)
    def pair(a,b):
        return (d*attenuation(a).loc[idx.hour==23].reindex(idx).ffill().fillna(0)+h*attenuation(b))/2
    q={'rev8':goal(prices,idx,p),'primary':pair('S2','S3')}
    for k in z:q[k]=pair(k,k)
    return pd.DataFrame(q)
def main():
    plan=verify()
    pred=pd.read_parquet(V8/'results/scores.parquet')
    prices,sets=market()
    results=[];tests=[];prefix=[]
    for period,(f,tape) in sets.items():
        idx=f.index;p=pred.loc[idx]
        signals=plans(prices,p)
        np.testing.assert_allclose(signals.rev8,pd.read_parquet(V8/f'results/{period}_hybrid.parquet').target,atol=1e-12,rtol=0)
        for stop in (len(idx)//4,len(idx)//2,1+int(signals.primary.argmax()),len(idx)-131):
            trunc=plans(prices.loc[:idx[stop-1]],p.iloc[:stop])
            pd.testing.assert_frame_equal(signals.iloc[:stop],trunc,check_exact=True)
            prefix.append([period,stop])
        streams=pd.DataFrame(index=idx)
        for method,fn in [('prev',previous),('lag',engine9)]:
            for scenario in ('base','standard','stress'):
                for name,w in signals.items():
                    if method=='prev' and name not in ('rev8','primary'):continue
                    r,groups,log,costs=fn(f,tape,w,scenario)
                    label=f'{period}_{method}_{scenario}_{name}'
                    if scenario=='base' and method=='prev' and name=='rev8':
                        np.testing.assert_allclose(r,pd.read_parquet(V8/f'results/{period}_hybrid.parquet').net,atol=1e-12,rtol=0)
                    save=name in ('rev8','primary') and method=='lag'
                    if save:log.to_csv(R/(label+'_ledger.csv'),index=False)
                    streams[f'{method}_{scenario}_{name}']=r
                    results.append(dict(period=period,model=name,engine=method,cost=scenario,**metrics(r),**costs,
                                  **concentration(r,idx,groups,label if save else None)))
        tests.append(controls(streams.filter(like='lag_standard_').rename(columns=lambda x:x[13:]),
             [('S3','S0'),('S3','S4'),('S2','S0'),('primary','S0'),('primary','rev8')],'sharpe').assign(period=period))
        streams.to_parquet(R/f'{period}_net.parquet');signals.to_parquet(R/f'{period}_weights.parquet')
        print(period,'done',flush=True)
    summary=pd.DataFrame(results)
    summary.to_csv(R/'portfolio.csv',index=False)
    pd.concat(tests).to_csv(R/'portfolio_tests.csv',index=False)
    a=summary.query("model=='primary'").set_index(['period','engine','cost'])
    base=summary.query("model=='rev8'").set_index(['period','engine','cost'])
    diff=a[list(SPEC['goal'])]-base[list(SPEC['goal'])]
    diff.to_csv(R/'changes.csv')
    print(a[['cum_return_pct','cagr_pct','sharpe','sortino','mdd_pct','clusters','effective_winners','top_share_pct','without_cluster','without_90d']].round(4).to_string())
    (R/'portfolio_audit.json').write_text(json.dumps(dict(design=plan,prefix=prefix,all_better=bool((diff>0).all().all()),concentration=bool(a.diversified.all())),indent=2))
if __name__=='__main__':main()
