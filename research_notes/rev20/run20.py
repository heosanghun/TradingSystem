"""Runner only for locally available files, no network or broker API."""
from student20 import *
from basis20 import basis
sys.path.insert(0,str(D/'rev17'))
import engine17 as e
import prepare14
def check():
    if not __debug__:raise RuntimeError('Assertions required')
    e.verify17()
    for p,v in json.loads((D/'rev17/lock17.json').read_text()).items():assert e.sha(D/'rev17'/p)==v,p
    for p,v in json.loads((D/'rev19/freeze.json').read_text()).items():assert e.sha(D/'rev19'/p)==v,p
    if (H/'lock.json').exists():
        for p,v in json.loads((H/'lock.json').read_text()).items():assert e.sha(H/p)==v,p
def one(ix,u,sample,mode,arm,terminal):
    n=24 if sample in ('future','check') else e.last_hours(sample)
    if arm=='basis':
        r,o,f=basis(ix,u,mode,terminal);return r,o,pd.DataFrame(),f,None
    if arm=='carry':
        flat=dict(u);flat[mode+'_parent']=np.zeros(len(ix))
        z=e.replay17(ix,flat,None,mode,sleeve='fund',exit_hours=24,terminal=terminal)
        return z['net'],z['orders'],pd.DataFrame(),z['funding'].sum(),z
    if arm=='rev19':s=e.signal(ix,u,sample,mode,arm='kd',terminal=terminal)
    elif arm=='parent':s=None
    else:s=e.simulate(ix,u,policy(ix,u,arm),mode,sleeve='base',exit_hours=e.last_hours(sample),terminal=terminal)
    z=e.replay17(ix,u,None,mode,source=s,exit_hours=n,terminal=terminal)
    return z['net'],z['orders'],s['reviews'] if s else pd.DataFrame(),z['funding'].sum(),z
def run(name,ix,u,out,terminal=True):
    out.mkdir(exist_ok=True,parents=True)
    assert ix.equals(pd.date_range(ix[0],periods=len(ix),freq='h')) and ix.tz is not None
    tbl={};audit=[]
    for mode in cfg['modes']:
        if name!='future':ref=pd.read_parquet(D/'rev17/results'/name/(mode+'_net.parquet'))
        for arm in cfg['arms']+['basis','carry']:
            k=mode+'_'+arm
            net,o,r,f,z=one(ix,u,name,mode,arm,terminal)
            if name!='future' and arm in ['parent','rev19','carry']:
                np.testing.assert_allclose(net,ref[{'parent':'no_kd','rev19':'kd','carry':'carry'}[arm]],rtol=0,atol=1e-12)
            assert np.isfinite(net).all() and net.min()>-1
            if len(o) and arm!='basis':
                np.testing.assert_allclose(o.fee,o.qty*(.001*o.price+.0005*o.future),atol=1e-7,rtol=0)
                assert (o.signal_cutoff<o.settled_at).all()
            if name!='future' and arm in ('basis','kd','direct'):
                cut=len(ix)//2;sub={k:v[:cut] for k,v in u.items()}
                rr=one(ix[:cut],sub,name,mode,arm,False)
                np.testing.assert_allclose(rr[0],net[:cut],atol=1e-12,rtol=0)
                if z:np.testing.assert_allclose(rr[4]['target'],z['target'][:cut],atol=1e-12,rtol=0)
            if arm in ['kd','direct','basis'] or name=='future':
                o.to_csv(out/(k+'_fills.csv'),index=False)
                if len(r):r.to_csv(out/(k+'_reviews.csv'),index=False)
                if z:e.account(ix,u,z).to_parquet(out/(k+'_ledger.parquet'))
            if len(r):
                sold=o.query("leg=='btc' and side<0")
                sold_n=int((r.activated & (r.due+1).isin(sold.hour)).sum())
            else:sold_n=0
            tbl[k]=net;audit.append([name,k,len(o),o.fee.sum(),f,len(r),sold_n])
        print(name,mode,len(ix),flush=True)
    pd.DataFrame(tbl,index=ix).to_parquet(out/'net.parquet')
    pd.DataFrame(audit,columns='sample arm fills fees funding reviews sells'.split()).to_csv(out/'audit.csv',index=False)
if __name__=='__main__':
    check()
    for sample in sys.argv[1:] or cfg['historical']:
        if sample not in cfg['historical']:raise ValueError('history only')
        run(sample,*e.load_data(sample),R/sample)

