"""Independent from the fitting routine. Verify all ledgers, fees, trial accounting and time guards."""
from stats21 import *
import forward21
import tempfile
def verify_all():
    old.check()
    if (H/'seal.json').exists():forward21.verify()
    train=pd.read_csv(R/'fit.csv')
    assert (pd.to_datetime(train.latest_label,utc=True)<pd.to_datetime(train.cut,utc=True)).all()
    y=pd.read_csv(R/'labels.csv')
    assert (pd.to_datetime(y.mature,utc=True)-pd.to_datetime(y.observed,utc=True)).eq(pd.Timedelta('24h')).all()
    assert np.allclose(y.target,np.tanh(y[['standard','stress']].min(axis=1)/160))
    assert forward21.ready(V,'2026-12-19') is None
    assert signp(4,2)==.6875 and signp(0,0)==1.
    combined=[];paths=0
    for n in old.cfg['historical']:
        root=R/n
        ix,u=e.load_data(n)
        net=pd.read_parquet(root/'net.parquet')
        assert ix.equals(net.index)
        a=pd.read_csv(root/'metrics.csv').set_index(['mode','arm'])
        s=signals(ix,u)
        np.testing.assert_allclose(pd.read_parquet(root/'scores.parquet'),s,rtol=0,atol=1e-12)
        # Keep history fixed but corrupt all later inputs, including the parent policy.
        for cut in [len(ix)//3,2*len(ix)//3]:
            sub={k:v.copy() for k,v in u.items() if k in ('spot','mark','rates','standard_parent','stress_parent')}
            for arr in sub.values():arr[cut:]=.01
            ss=signals(ix,sub)
            np.testing.assert_allclose(ss.iloc[:cut],s.iloc[:cut],rtol=0,atol=1e-12)
            for m in MODES:
                for arm in ['kd','direct']:
                    np.testing.assert_allclose(targets(ix,sub,m,ss,arm,**DESIGN)[:cut],targets(ix,u,m,s,arm,**DESIGN)[:cut],rtol=0,atol=1e-12)
        for m in MODES:
            for arm in ARMS:
                k=m+'_'+arm
                o=pd.read_csv(root/(k+'_fills.csv'))
                b=pd.read_parquet(root/(k+'_ledger.parquet'))
                assert b.index.equals(ix)
                assert (pd.to_datetime(o.settled_at,utc=True)>pd.to_datetime(o.signal_cutoff,utc=True)).all()
                assert (o.minute>=(1 if m=='standard' else 5)).all()
                assert not o.duplicated(['hour','minute']).any()
                np.testing.assert_allclose(o.fee,(.001*o.price+.0005*o.future)*o.qty,atol=1e-7,rtol=0)
                h=o.hour.to_numpy(int)
                def agg(x):return np.bincount(h,weights=x,minlength=len(ix))
                signed=o.side*o.qty
                long=agg(signed*(o.leg!='transfer')).cumsum()
                short=agg(signed*(o.leg!='btc')).cumsum()
                np.testing.assert_allclose(short,b.pair,rtol=0,atol=1e-8)
                np.testing.assert_allclose(long,b.btc+b.pair,rtol=0,atol=1e-8)
                funding=np.r_[0,short[:-1]]*u['mark_open']*u['rates']
                np.testing.assert_allclose(funding,b.funding,rtol=0,atol=1e-7)
                cash=1e6+(agg(signed*(o.future-o.price)-o.fee)+funding).cumsum()-short*u['mark']
                nav=cash+long*u['spot']
                np.testing.assert_allclose(nav,b.nav,atol=1e-4,rtol=0)
                np.testing.assert_allclose(nav,1e6*np.cumprod(1+net[k]),atol=1e-4,rtol=0)
                ret=np.diff(np.r_[1e6,nav])/np.r_[1e6,nav[:-1]]
                mu=ret.mean()*np.sqrt(8760)
                result=[100*(nav[-1]/1e6-1),100*((nav[-1]/1e6)**(8760/len(ix))-1),mu/ret.std(ddof=1),mu/(np.mean(np.minimum(0,ret)**2)**.5),100*(nav/np.maximum.accumulate(np.r_[1e6,nav])[1:]-1).min()]
                np.testing.assert_allclose(result,a.loc[(m,arm)].iloc[1:6].values.astype(float),atol=1e-6,rtol=0)
                paths+=1
        assert not json.loads((root/'verdict.json').read_text())['confirmed']
        tests=pd.read_csv(root/'tests.csv').query("block==30").copy()
        if len(tests):
            tests['sample']=n;combined.append(tests)
        print('PASS',n,paths,flush=True)
    t=pd.concat(combined);t['holm48']=stats20.holm(t.p)
    assert len(t)==48
    if not (H/'seal.json').exists():t.to_csv(R/'primary.csv',index=False)
    else:np.testing.assert_allclose(t.holm48,pd.read_csv(R/'primary.csv').holm48)
    print('Holm',int((t.holm48<.05).sum()),'/',len(t),'NAV, fees, inventory, metrics, prefix, cutoffs PASS')
if __name__=='__main__':verify_all()

