"""Local offline reconstruction. No orders or network. Requires sibling revisions and data."""
from analysis19 import *
import hashlib,sys,datetime as dt
D=H.parent;R=H/'results';R.mkdir(exist_ok=True)
sys.path.insert(0,str(D/'rev17'))
import engine17 as e,forward17 as fw,prepare14
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify():
    if not __debug__:raise RuntimeError('Assertions required')
    e.verify17()
    for k,v in json.loads((D/'rev17/lock17.json').read_text()).items():assert sha(D/'rev17'/k)==v,k
    for k,v in json.loads((H/'freeze.json').read_text()).items():assert sha(H/k)==v,k
    t=pd.read_csv(D/'rev15/results/training.csv')
    assert (pd.to_datetime(t.latest,utc=True)<=pd.to_datetime(t.cut,utc=True)).all()
def run(sample,ix,u,out,archive=True):
    print(sample,len(ix),flush=True)
    ret={};checks=[]
    assert ix[0].hour==0 and ix[-1].hour==23
    for mode in cfg['costs']:
        if archive:ref=pd.read_parquet(D/'rev17/results'/sample/(mode+'_net.parquet'))
        for arm in cfg['arms']:
            def source(i,v,terminal):
                return None if arm=='no_kd' else e.signal(i,v,sample,mode,arm,terminal=terminal)
            src=source(ix,u,True)
            length=24 if sample in ('check','future') else e.last_hours(sample)
            cut=len(ix)//2
            sub={k:v[:cut] for k,v in u.items()};prefix=source(ix[:cut],sub,False)
            for h in ('early','none'):
                key=mode+'_'+h+'_'+arm
                z=e.replay17(ix,u,None,mode,source=src,sleeve=h,exit_hours=length)
                zz=e.replay17(ix[:cut],sub,None,mode,source=prefix,sleeve=h,terminal=False)
                for field in ('target','net','sizing'):
                    np.testing.assert_allclose(zz[field],z[field][:cut],atol=1e-12,rtol=0)
                if archive and h=='early':np.testing.assert_allclose(ref[arm],z['net'],rtol=0,atol=1e-12)
                o=z['orders']
                if len(o):
                    assert (o.signal_cutoff<o.settled_at).all()
                    np.testing.assert_allclose(o.fee,o.qty*(.001*o.price+.0005*o.future),rtol=0,atol=1e-8)
                if sample=='future':
                    o.to_csv(out/(key+'_fills.csv'),index=False)
                    e.account(ix,u,z).to_parquet(out/(key+'_ledger.parquet'))
                checks.append([sample,key,cut,len(o),o.fee.sum(),o.slippage.sum(),z['funding'].sum(),float(z['balances'][-1,1]),float(z['balances'][-1,2])])
                ret[key]=z['net']
    panel=pd.DataFrame(ret,index=ix);panel.to_parquet(out/(sample+'.parquet'))
    m,t=analyze(sample,panel)
    c=pd.DataFrame(checks,columns='sample strategy prefix_hours fills fees slippage funding end_btc end_pair'.split())
    return m,t,c
def checksources():
    from data12 import A12
    begin,end=map(pd.Timestamp,cfg['prospective_utc'])
    months=pd.date_range(begin.replace(day=1)-pd.DateOffset(months=13),end,freq='MS')
    lines=[]
    for m in months:
        for kind in (['spot'] if m<begin.replace(day=1) else ['spot','minute','mark','rate','second']):
            file=A12/(kind+'-'+m.strftime('%Y-%m')+'.zip')
            state='missing'
            if file.is_file() and file.with_suffix('.sha256').is_file():
                state='ok' if sha(file)==file.with_suffix('.sha256').read_text().strip() else 'invalid'
            lines.append([file.name,state])
    return pd.DataFrame(lines,columns=['file','status'])
def write(reports,out):
    for i,stem in enumerate(['metrics','tests','checks']):
        pd.concat([r[i] for r in reports]).to_csv(out/(stem+'.csv'),index=False)
def main():
    verify()
    flag=sys.argv[1]
    if flag=='history':
        write([run(s,*e.load_data(s),R) for s in cfg['historical_only']],R)
    elif flag=='dry':
        fw.R17=H/'scratch'
        ix,u=fw.package('nov',*fw.build('2026-11-01','2026-12-01'))
        out=H/'dry';out.mkdir(exist_ok=True)
        write([run('nov',ix,u,out)],out)
        np.testing.assert_allclose(pd.read_parquet(R/'nov.parquet'),pd.read_parquet(out/'nov.parquet'),atol=1e-12,rtol=0)
    elif flag=='future':
        a=checksources();a.to_csv(R/'future_inputs.csv',index=False)
        b,end=cfg['prospective_utc']
        today=dt.datetime.now(dt.timezone.utc).date().isoformat()
        if today<end or not a.status.eq('ok').all():
            print('PENDING',b,end,a.status.value_counts().to_dict());return
        out=H/'forward_final'
        if out.exists():raise FileExistsError(out)
        fw.R17=H/'forward_scratch'
        ix,u=fw.package('future',*fw.build(b,end))
        assert len(ix)==365*24
        out.mkdir()
        v=run('future',ix,u,out,False);write([v],out)
        ok=decision(v[1]) and (v[2].end_pair==0).all() and (abs(v[2].end_btc)*u['spot'][-1]<10).all()
        (out/'decision.json').write_text(json.dumps({'accepted':bool(ok),'scope':'modeled fills only'}))
    else:raise ValueError(flag)
    print(flag,'verified')
if __name__=='__main__':main()

