from student21 import *
import stats20
DESIGN=dict(rule='blend',beta=.15,gamma=.25,amplitude=.10,center=True)
def metrics(x):
    v=np.r_[1.,np.cumprod(1+x)]
    d=np.log1p(x).reshape(-1,24).sum(1)
    y=100*np.expm1(d.sum()-np.sort(d)[-5:].sum())
    z=100*np.expm1(d.sum()-pd.Series(d).rolling(90).sum().max())
    m=x.mean()*np.sqrt(8760)
    return [100*(v[-1]-1),100*np.expm1(365*d.mean()),m/np.std(x,ddof=1),m/np.sqrt(np.mean(x.clip(max=0)**2)),100*(v/np.maximum.accumulate(v)-1).min(),y,z]
def one(ix,u,name,mode,scores,arm,terminal=True,**kw):
    if arm=='rev20':return old.one(ix,u,name,mode,'kd',terminal)[4]
    v=u.copy()
    if arm!='parent':v[mode+'_parent']=targets(ix,u,mode,scores,arm,**(kw or DESIGN))
    # Reserve three hours for liquidation on a known end date, without using end prices.
    if terminal and name=='paper' and arm!='parent':
        v[mode+'_parent']=v[mode+'_parent'].copy()
        v[mode+'_parent'][-4:]=0.
    end=24 if name in ('future','check')else e.last_hours(name)
    return e.replay17(ix,v,None,mode,terminal=terminal,exit_hours=end)
def audit(ix,u,z,mode):
    ledger=e.account(ix,u,z);o=z['orders']
    np.testing.assert_allclose(ledger.nav,1e6*(1+z['net']).cumprod(),atol=1e-5,rtol=0)
    np.testing.assert_allclose(o.fee,o.qty*(o.price*.001+o.future*.0005),rtol=0,atol=1e-7)
    assert (o.signal_cutoff<o.settled_at).all() and (o.minute>=(1 if mode=='standard' else 5)).all()
    assert (o.slippage>=0).all()
    return ledger
def run(ix,u,name,out,terminal=True):
    assert ix.equals(pd.date_range(ix[0],periods=len(ix),freq='h')) and ix[0].hour==0 and len(ix)%24==0
    out.mkdir(exist_ok=True,parents=True)
    net={};rows=[];scores=signals(ix,u)
    cut=len(ix)//2;v={k:a[:cut] for k,a in u.items()}
    short=signals(ix[:cut],v)
    np.testing.assert_allclose(short,scores.iloc[:cut],rtol=0,atol=1e-12)
    scores.to_parquet(out/'scores.parquet')
    if name!='future':ref=pd.read_parquet(V/'results'/name/'net.parquet')
    for mode in MODES:
        for arm in ARMS:
            key=mode+'_'+arm
            z=one(ix,u,name,mode,scores,arm,terminal)
            led=audit(ix,u,z,mode);o=z['orders']
            if arm in ['direct','kd']:
                sub=one(ix[:cut],v,name,mode,short,arm,False)
                for a in ('target','net'):np.testing.assert_allclose(z[a][:cut],sub[a],atol=1e-12,rtol=0)
            if arm in ['parent','rev20'] and name!='future':
                np.testing.assert_allclose(z['net'],ref[mode+('_parent' if arm=='parent' else '_kd')],atol=1e-12,rtol=0)
            if name=='paper' and arm in ['parent','rev20']:
                # Also evaluate the legacy targets with identical pre-announced wind down.
                q=dict(u);q[mode+'_parent']=z['target'].copy()
                q[mode+'_parent'][-4:]=0.
                source=None
                if arm=='rev20':
                    source=old.e.simulate(ix,u,old.policy(ix,u,'kd'),mode,sleeve='base',exit_hours=e.last_hours(name))
                    source['target']=q[mode+'_parent']
                zz=e.replay17(ix,q,None,mode,source=source,exit_hours=e.last_hours(name))
                audit(ix,u,zz,mode)
                rows.append([name,mode,arm+'_matched',*metrics(zz['net']),len(zz['orders']),zz['orders'].fee.sum(),zz['orders'].slippage.sum(),zz['funding'].sum()])
                net[key+'_matched']=zz['net']
            net[key]=z['net']
            led.to_parquet(out/(key+'_ledger.parquet'))
            o.to_csv(out/(key+'_fills.csv'),index=False)
            m=metrics(z['net'])
            rows.append([name,mode,arm,*m,len(o),o.fee.sum(),o.slippage.sum(),z['funding'].sum()])
            if arm in ['kd','direct','risk','rev20']:print(name,mode,arm,np.round(m,3),flush=True)
    pd.DataFrame(net,index=ix).to_parquet(out/'net.parquet')
    pd.DataFrame(rows,columns='sample mode arm cum cagr sharpe sortino mdd ex_top5 ex_top90 fills fees impact funding'.split()).to_csv(out/'metrics.csv',index=False)
if __name__=='__main__':
    old.check()
    if (H/'seal.json').exists():raise RuntimeError('sealed, use verify21')
    for n in sys.argv[1:] or old.cfg['historical']:
        assert n in old.cfg['historical']
        run(*e.load_data(n),n,R/n)

