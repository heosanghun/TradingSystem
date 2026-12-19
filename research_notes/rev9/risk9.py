from base9 import *
def hourly(frame,w):
    # Signal i-1 known after close. Fill at end of i with a pre-set 1h delay.
    # Cap aggregate size using previous hour volume. Assumes execution at close +/- impact.
    assert w.index.equals(frame.index)
    c=frame.close.to_numpy()
    vol=frame.volume.to_numpy()
    a=w.to_numpy().copy()
    a[-2:]=0.
    cash=1e6;btc=0.;eq=np.zeros(len(c));exposed=np.zeros(len(c),bool)
    eq[0]=cash;fees=impact=0.
    for i in range(1,len(c)):
        x=a[i-1]; prior=c[i-1];v=cash+btc*prior
        if x==0 or abs(x-btc*prior/v)>=.05:
            change=x*v/prior-btc
            side=np.sign(change)
            px=c[i]*(1+side*.0006)
            budget=cash/(px*1.001) if side>0 else btc
            q=np.floor(min(abs(change),.025*vol[i-1],budget,1500000/prior)*1e5)*1e-5
            if q*px>=10:
                cash-=q*px*(side+.001);btc+=q*side
                fees+=.001*q*px;impact+=q*abs(px-c[i])
        assert cash>=-1e-6 and btc>=-1e-8
        eq[i]=cash+btc*c[i]
        exposed[i]=btc*c[i]>=10
    return eq/np.r_[1e6,eq[:-1]]-1,episodes(exposed),dict(fees=fees,impact=impact,terminal_btc_usdt=btc*c[-1])
def main():
    kd.torch.set_num_threads(2)
    plan=verify()
    b,later,prices=get_data()
    kd.checkbars(later)
    meta=json.loads((V6/'results/fit.json').read_text())
    for name,digest in meta['models'].items():require(sha(V6/'models'/name)==digest,'model mismatch')
    for name,digest in meta['inputs'].items():require(sha(RUN/name)==digest,'training record')
    cut=meta['threshold']
    h=pd.concat([b[kd.COLS],later[kd.COLS]])
    ix=later.index
    assert b.index[-1]+pd.Timedelta(hours=1)==ix[0]
    x=kd.design(h,cut).loc[ix]
    scores=kd.predict(x)
    for k in (241,len(ix)//2,len(ix)-25):
        t=ix[k]
        truncated=kd.design(h.loc[:t],cut).loc[ix[:k+1]]
        pd.testing.assert_frame_equal(x.iloc[:k+1],truncated,check_exact=True)
        np.testing.assert_allclose(kd.predict(truncated),scores.iloc[:k+1],rtol=0,atol=1e-6)
    y=kd.target(later).dropna()
    assert y.index.equals(ix[:-24])
    event=y.ge(cut).astype(float)
    loss=scores.loc[y.index].sub(event,axis=0).pow(2)
    # Secondary validation of the old daily time convention.
    old=pd.read_csv(V6/'results/replay/daily.csv',index_col=0,parse_dates=True)
    np.testing.assert_allclose(old[kd.ARMS],scores.loc[old.index],atol=1e-6)
    np.testing.assert_array_equal(event.loc[old.index],old.event)
    null=later.close*0
    unscaled=target(prices,ix,null)
    net=pd.DataFrame(index=ix)
    rows=[]
    for name in [*kd.ARMS,'unscaled']:
        prob=scores[name] if name!='unscaled' else null
        mult=1-prob.loc[ix.hour==23].reindex(ix).ffill().fillna(0)
        r,groups,fees=hourly(later,unscaled*mult)
        net[name]=r
        rows.append(dict(model=name,brier=loss[name].mean() if name in loss else None,**metrics(r),**fees,
                    **concentration(r,ix,groups,'long_'+name)))
    tests=pd.concat([controls(loss,kd.P['comparisons'],'brier'),controls(net,kd.P['comparisons'],'sharpe')],ignore_index=True)
    tests.to_csv(R/'risk_tests.csv',index=False)
    df=pd.DataFrame(rows)
    df.to_csv(R/'risk_metrics.csv',index=False)
    scores.assign(event=event).to_parquet(R/'risk_scores.parquet')
    net.to_parquet(R/'risk_returns.parquet')
    (R/'risk_audit.json').write_text(json.dumps(dict(design=plan,n=len(event),days=len(event)//24,events=int(event.sum()),cut=cut,
        start=str(y.index[0]),end=str(y.index[-1]),end_training=str(b.index[-1]),day_replay_verified=len(old),
        cluster_prefix_checks=3,verified_models=len(meta['models']),verified_sources=len(meta['inputs'])),indent=2))
    print(df[['model','brier','cum_return_pct','sharpe','mdd_pct','without_cluster','without_90d']].round(6).to_string(index=False))
    print(tests.query('block==30').round(6).to_string(index=False))
if __name__=='__main__':main()
