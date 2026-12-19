from btc17 import *
import engine17,stress16,itertools
def run():
    verify17()
    ix,u=load_data('paper')
    a=pd.read_csv(R17/'depth_alignment.csv')
    times=pd.to_datetime(a.loc[a.sweep_bp.isna(),'at'],utc=True)
    bad={(ix.get_loc(t.floor('h')),t.minute) for t in times}
    assert len(bad)==8
    stress16.exclude=bad;engine17.spot_step=stress16.limited
    data=[];proof=[];tail=[];cases=[]
    for mode in ['standard','stress']:
        for arm in ['rev16','kd','both']:
            s=signal(ix,u,'paper',mode,'kd',arm=='kd')
            z=replay17(ix,u,None,mode,source=s,dynamic=arm!='rev16',buffer=arm=='both',reuse=arm=='both',blocked=bad)
            assert not any((q.hour,q.minute) in bad for q in z['orders'].itertuples())
            account(ix,u,z)
            data.append(dict(cost=mode,arm=arm,**metric(z['net'])))
    for name in ['paper','check','extra','proxy','nov']:
        for mode in ['standard','stress']:
            out=R17/name
            f=pd.read_parquet(out/(mode+'_net.parquet'))
            f['both']=pd.read_parquet(out/(mode+'_economic.parquet')).both
            for arm in f:
                b=pd.read_parquet(out/(mode+'_'+arm+'_ledger.parquet'))
                np.testing.assert_allclose(1e6*(1+f[arm]).cumprod(),b.nav,rtol=0,atol=1e-6)
                np.testing.assert_allclose(1e6+(b.directional_net+b.basis_net+b.funding).cumsum(),b.nav,rtol=0,atol=1e-5)
                proof.append(dict(sample=name,cost=mode,arm=arm,hours=len(f),ok=True))
                if name=='paper':
                    g=np.log1p(f[arm]);d=g.resample('D').sum()
                    pos=d.clip(lower=0.)
                    tail.append(dict(cost=mode,arm=arm,ex90=100*np.expm1(g.sum()-g.rolling(2160).sum().max()),
                        top10=100*pos.nlargest(10).sum()/pos.sum(),ex10=100*np.expm1(g.sum()-pos.nlargest(10).sum())))
    for k in ['paper/episodes','both_episodes','panel/calendar']:
        g=pd.read_csv(R17/(k+'.csv'))
        if 'sample' in g:g=g.query("sample=='paper'")
        if 'step' not in g:g['step']=0
        for (mode,step),x in g.groupby(['cost','step']):
            for ctl in ['hard','shifted','permuted','long' if step else 'no_kd']:
                y=x[ctl].to_numpy()
                times=pd.to_datetime(x.time if step else x.start,utc=True)
                sel=np.abs(y)>1e-8
                q=y[sel]
                groups=(times[sel]-pd.Timestamp('2021-10-01',tz='UTC')).dt.days//30
                blocks=groups.nunique()
                if len(q)<18:
                    dist=np.array(list(itertools.product([-1,1],repeat=len(q))))@q
                    p=float((abs(dist)>=abs(q.sum())-1e-9).mean())
                else:p=None
                cases.append(dict(sample=k,cost=mode,step=step,control=ctl,n=len(y),diff=len(q),wins=sum(q>0),
                         blocks=blocks,gap=sum(y),ex_best=sum(y)-max(0.,max(y)),sign_p=p))
    for name,t in [('skip_thin',data),('reconciliation',proof),('concentration',tail),('grouped',cases)]:
        pd.DataFrame(t).to_csv(R17/(name+'.csv'),index=False)
    print(len(proof),'ledgers verified')
if __name__=='__main__':run()
