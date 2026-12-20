"""Secondary experiment only: nonoverlapping, flat-to-flat fixed-notional trades.
Not added to the portfolio, never used to select it. Failed liquidations abort."""
from stats21 import *
def roundtrip(i,u,m):
    lag,rate,impact=(1,.05,.0003) if m=='standard' else (5,.025,.0006)
    cash=10000.;lots=0;avg=0.;logs=[]
    for j,t in [(i+1,.75),(i+24,0.)]:
        px=u['spot'][j-1]
        lots,avg,cash=e.spot_step(j,u['tape'],t,cash+lots*1e-5*px,px,lots,avg,cash,lag,rate,impact,logs)
    if lots*1e-5*u['spot'][j]>=10:raise ValueError('unclosed secondary trade')
    # Ignore any sub-minimum dust in the flat-to-flat valuation; retain all fees.
    return cash-10000.,sum(a[7] for a in logs),sum(a[8] for a in logs),len(logs)
def evaluate(ix,u,out):
    s=signals(ix,u)
    rows=[];unit=[];tests=[]
    for m in MODES:
        # A fixed one-day opportunity every midnight, including flat regimes.
        ids=np.arange(23,len(ix)-24,24)
        payoff,fees,slip,fills=np.array([roundtrip(i,u,m) for i in ids]).T
        if not np.isfinite(payoff).all():raise ValueError('incomplete 24h round trip')
        # Same 75% exposure of 10,000 USDT, all-in fill model; abstention returns zero.
        dates=ix[ids]+pd.Timedelta(hours=1)
        p=s.iloc[ids].copy();p.index=dates
        pnl=p.gt(0).mul(payoff,axis=0)
        z=pd.concat([p.add_suffix('_score'),pnl.add_suffix('_bp')],axis=1)
        z['fees']=fees;z['impact']=slip;z['fills']=fills;z['mode']=m;z['trade_bp']=payoff;unit.append(z)
        delta=pnl.kd-pnl.direct
        q=(delta.abs()>1e-10)
        rows.append([m,len(ids),int((p.kd>0).sum()),int((p.direct>0).sum()),q.sum(),(delta>0).sum(),(delta<0).sum(),pnl.kd.sum(),pnl.direct.sum(),delta.sum(),delta.sum()-delta.nlargest(5).sum(),*concentration(delta.values)])
        n=len(ids)
        if n<60:continue
        # Paired resampling, fixed capital so aggregate basis points are additive.
        rng=np.random.default_rng(2153)
        sizes=np.minimum(30,n-np.arange(0,n,30))
        cs=np.vstack([np.zeros(4),np.tile(pnl.values,(2,1)).cumsum(0)])
        j=rng.integers(n,size=(10000,len(sizes)))
        sample=(cs[j+sizes]-cs[j]).sum(1)
        for k,a in enumerate(ARMS[1:4],1):
            v=sample[:,0]-sample[:,k]
            x=pnl.kd-pnl[a];gap=x.sum()
            lo,hi=np.quantile(v,[.025,.975])
            pv=(1+(abs(v-gap)>=abs(gap)).sum())/10001
            tests.append([m,a,gap,lo,hi,pv,gap-x.nlargest(5).sum()])
    table=pd.DataFrame(rows,columns='mode days kd direct differing wins losses total_kd_bp total_direct_bp gap_bp ex5_bp top1 top5 effective'.split())
    t=pd.DataFrame(tests,columns='mode control gap_bp low high p ex5_bp'.split())
    if len(t):t['holm']=stats20.holm(t.p)
    pd.concat(unit).to_csv(out/'isolated_orders.csv',index_label='decision_utc')
    table.to_csv(out/'isolated.csv',index=False);t.to_csv(out/'isolated_tests.csv',index=False)
    print(out.name,table.round(2).to_string(index=False),flush=True)
if __name__=='__main__':
    if (H/'seal.json').exists():raise RuntimeError('sealed')
    for name in old.cfg['historical']:evaluate(*e.load_data(name),R/name)

