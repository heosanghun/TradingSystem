"""Reconcile accounts, identify first gate divergence, and test same-hedge reference alone."""
from study16 import *
def main():
    verify16()
    rows=[];changes=[];effect=[];conc=[];times=[]
    for sample in ['paper','check','extra','proxy','nov']:
        folder=P/sample;ix,u=load_data(sample)
        for mode in ['standard','stress']:
            s=pd.read_csv(folder/'summary.csv').query('cost==@mode').set_index('arm')
            f=pd.read_parquet(folder/(mode+'_net.parquet'))
            for arm in f:
                for k,val in metric(f[arm].values).items():
                    assert abs(s.loc[arm,k]-val)<1e-8
            for arm in ['kd','no_kd','hard','stable45','shifted','permuted','off','single','kd_delay']:
                b=pd.read_parquet(folder/f'{mode}_{arm}_ledger.parquet')
                np.testing.assert_allclose(1e6*(1+f[arm]).cumprod(),b.nav,rtol=0,atol=1e-6)
                np.testing.assert_allclose(1e6+(b.directional_net+b.basis_net+b.funding).cumsum(),b.nav,rtol=0,atol=1e-5)
                t=pd.read_csv(folder/f'{mode}_{arm}_fills.csv')
                assert ((t.qty<=t.requested+1e-8)&(t.fee>=0)).all()
                if len(t):assert (pd.to_datetime(t.settled_at,utc=True)>pd.to_datetime(t.signal_cutoff,utc=True)).all()
                rows.append(dict(sample=sample,cost=mode,arm=arm,n=len(t),hours=len(ix),ok=True))
            if sample=='paper':
                x,y=[pd.read_csv(folder/f'{mode}_{arm}_review.csv').set_index('i') for arm in ['rev15','kd']]
                cols='decision student accepted trailing weight status'.split()
                q=x[cols].join(y[cols[1:]].add_prefix('isolated_'))
                z=q[q.accepted!=q.isolated_accepted].copy()
                assert z.iloc[0].student==z.iloc[0].isolated_student and z.iloc[0].isolated_trailing<-.005<=z.iloc[0].trailing
                z['cost']=mode;changes.append(z.reset_index())
                q=u.copy();q[mode+'_net']=f.early45.values
                alt=simulate(ix,q,policy15(ix,q,'kd',False),mode,sleeve='early')
                ar=alt['reviews'].set_index('i').accepted
                effect.append(dict(cost=mode,**report(alt),changed_vs_base=int((ar!=y.accepted).sum()),changed_vs_coupled=int((ar!=x.accepted).sum())))
                for arm in ['kd','hard','rev15','no_kd','single']:
                    g=np.log1p(f[arm]);w=g.rolling(2160).sum()
                    days=g.resample('D').sum().values
                    pos=np.maximum(days,0)
                    conc.append(dict(cost=mode,arm=arm,end_best90=w.idxmax(),without_best90=100*np.expm1(g.sum()-w.max()),
                        best10_positive_share=100*np.sort(pos)[-10:].sum()/pos.sum(),ex_10_days_pct=100*np.expm1(g.sum()-np.sort(pos)[-10:].sum())))
                # Frozen execution decisions with and without the last 5000h of observations.
                j=len(ix)-5000;w={k:a[:j] for k,a in u.items()}
                shadow0=shadow(ix[:j],w,sample,mode,'kd',terminal=False)
                for weight in [.65,.75]:
                    a=execution(ix[:j],w,None,mode,terminal=False,source=shadow0,weight=weight)
                    full=pd.read_parquet(folder/(mode+('_kd_ledger.parquet' if weight==.65 else '_w75.parquet')))
                    np.testing.assert_array_equal(full.nav.values[:j],a['balances'][:,-1])
                    times.append(dict(cost=mode,end=ix[j-1],hours=j,weight=weight,passed=True))
                for sleeve in ['fund','fund21']:
                    w[mode+'_parent']=np.zeros(j)
                    a=execution(ix[:j],w,None,mode,terminal=False,sleeve=sleeve)
                    b=pd.read_parquet(P/'income'/f'paper_{mode}_{sleeve}.parquet')
                    np.testing.assert_array_equal(b.nav.values[:j],a['balances'][:,-1])
    for folder in ['alts','alts_risk']:
        g=pd.read_csv(P/folder/'orders.csv')
        assert ((pd.to_datetime(g.settled,utc=True)-pd.to_datetime(g.decision,utc=True))==pd.Timedelta(hours=2)).all()
        tt=pd.read_csv(P/folder/'folds.csv')
        assert (pd.to_datetime(tt.last_settlement,utc=True)<=pd.to_datetime(tt.cut,utc=True)).all()
        for mode in ['standard','stress']:
            f=pd.read_parquet(P/folder/(mode+'_net.parquet'))
            groups=pd.read_csv(P/folder/'episodes.csv').query('cost==@mode').groupby('arm').pnl.sum()
            for tag,val in groups.items():
                assert abs(val-50000*np.expm1(np.log1p(f[tag]).sum()))<1e-6
    for k,data in [('reconciliation',rows),('gate_changes',pd.concat(changes)),('gate_only',effect),('tail',conc),('extra_prefix',times)]:
        pd.DataFrame(data).to_csv(P/(k+'.csv'),index=False)
    print('Verified',len(rows),'ledgers, plus panel trades and timing checks.')
if __name__=='__main__':main()
