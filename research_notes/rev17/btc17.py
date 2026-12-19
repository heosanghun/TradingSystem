from engine17 import *
def evaluate(name,inputs=None):
    out=R17/name;out.mkdir(exist_ok=True)
    ix,u=inputs or load_data(name)
    n=24 if name=='check' else last_hours(name)
    summary=[];dates=[];tests=[];win=[];gates={};cuts=[]
    for mode in ['standard','stress']:
        print(name,mode,flush=True)
        panel={}
        def add(arm,z,s=None):
            panel[arm]=z['net'];p=mode+'_'+arm
            m=report(z)
            b=account(ix,u,z)
            b[['past30','hedge_target','upper']]=z['sizing']
            if s is not None and len(s['reviews']):
                t=s['reviews'].copy()
                sells=z['orders'].query('leg=="btc" and side<0')
                t['exec_sale']=t.activated&(t.due+1).isin(sells.hour)
                m['trims']=t.exec_sale.sum()
                if 'original' in t:m['screened']=((t.original>0)&(t.student==0)).sum()
                t.to_csv(out/(p+'_review.csv'),index=False)
            share=b.cash/b.nav
            summary.append(dict(cost=mode,arm=arm,**m,directional=b.directional_net.sum(),basis=b.basis_net.sum(),
                min_cash_paired=share[b.pair>0].min(),hedge_hours=(b.pair>0).sum()))
            b.to_parquet(out/(p+'_ledger.parquet'))
            if arm in ['kd','hard','carry','cycle28','no_kd','rev16']:
                z['orders'].to_csv(out/(p+'_fills.csv'),index=False)
                z['requests'].to_csv(out/(p+'_requests.csv'),index=False)
            for w in windows(ix,z['net'],z['held']):win.append(dict(cost=mode,arm=arm,**w))
        old=signal(ix,u,name,mode,conditional=False)
        prior=replay17(ix,u,None,mode,exit_hours=n,source=old,dynamic=False)
        if inputs is None:np.testing.assert_array_equal(prior['balances'][:,-1],pd.read_parquet(P/name/(mode+'_w75.parquet')).nav)
        add('rev16',prior,old)
        add('dynamic_only',replay17(ix,u,None,mode,exit_hours=n,source=old),old)
        add('no_kd',replay17(ix,u,None,mode,exit_hours=n))
        for arm in ['kd','hard','permuted','shifted','teacher']:
            s=signal(ix,u,name,mode,arm)
            z=replay17(ix,u,None,mode,exit_hours=n,source=s)
            add(arm,z,s)
            if arm=='kd':
                add('filter_only',replay17(ix,u,None,mode,exit_hours=n,source=s,dynamic=False),s)
                add('direction',replay17(ix,u,None,mode,exit_hours=n,source=s,sleeve='none'),s)
                for j in ([3634,11807,13248,19500] if name=='paper' else [len(ix)//2]):
                    w={k:a[:j] for k,a in u.items()}
                    ss=signal(ix[:j],w,name,mode,terminal=False)
                    zz=replay17(ix[:j],w,None,mode,terminal=False,source=ss)
                    for key in ('net','target','sizing'):np.testing.assert_array_equal(zz[key],z[key][:j])
                    cuts.append(dict(end=ix[j-1],hours=j,cost=mode,exact=True))
        flat=u.copy();flat[mode+'_parent']=np.zeros(len(ix))
        for arm,sleeve in [('carry','fund'),('cycle28','cycle28')]:
            z=replay17(ix,flat,None,mode,sleeve=sleeve,exit_hours=24)
            assert not z['balances'][:,1].any()
            add(arm,z)
        f=pd.DataFrame(panel,index=ix);f.to_parquet(out/(mode+'_net.parquet'))
        ctrl=['hard','shifted','permuted','no_kd']
        t=statistics(f,[('kd',ctrl),('kd',['rev16','dynamic_only','filter_only','direction'])])
        t['cost']=mode;tests.append(t)
        subset=t[(t.block==30)&t.control.isin(ctrl)]
        diff=pd.Series(metric(panel['kd']))-pd.Series(metric(panel['rev16']))
        ws=[z['diversified'] for z in win if z['cost']==mode and z['arm']=='kd']
        gates[mode]=dict(gaps=diff.to_dict(),all5=bool((diff>0).all()),stat=bool(len(subset)==8 and ((subset.low>0)&(subset.holm<.05)).all()),
                         diversified=int(sum(ws)),windows=len(ws))
        group=episodes((u[mode+'_parent']>0))
        ed=np.unique(np.r_[0,(np.flatnonzero(np.diff(group,prepend=0)>0)+1),len(ix)])
        for i,j in zip(ed,ed[1:]):
            g=100*np.log1p(f.iloc[i:j]).sum()
            dates.append(dict(cost=mode,start=ix[i],end=ix[j-1],**{c:g.kd-g[c] for c in ctrl}))
    for k,a in [('summary',summary),('windows',win),('tests',pd.concat(tests)),('episodes',dates),('prefix',cuts)]:
        if len(a):pd.DataFrame(a).to_csv(out/(k+'.csv'),index=False)
    (out/'verdict.json').write_text(json.dumps(gates,indent=2))
    print('verified',name)
if __name__=='__main__':
    verify17()
    for name in sys.argv[1:] or ['paper','check','extra','proxy','nov']:
        assert name in ('paper','check','extra','proxy','nov')
        evaluate(name)
