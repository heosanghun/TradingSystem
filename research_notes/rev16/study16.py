from engine16 import *
def shadow(ix,u,name,mode,arm,repeat=True,terminal=True):
    policy=policy15(ix,u,arm,False)
    prev=-100
    def choose(i,x):
        nonlocal prev
        opt=policy(i,x)
        if not repeat and i-prev<=24:opt['student']=0
        if opt['student']:prev=i
        return opt
    return simulate(ix,u,choose,mode,sleeve='base',exit_hours=last_hours(name),terminal=terminal)
def account(ix,u,a):
    # Cash transfer of hedged inventory to the directional book at the previous close.
    orders=a['orders'];cash,btc,pair,nav=a['balances'].T
    prev=np.r_[u['spot'][0],u['spot'][:-1]]
    def add(v):return np.bincount(orders.hour,weights=v,minlength=len(ix))
    qty=orders.side*orders.qty
    turn=add(qty*(orders.leg=='btc')*orders.price)
    moved=-add(qty*(orders.leg=='transfer'))
    signed=add(qty*(orders.leg!='btc')*(orders.future-orders.price))
    fees_b=add(orders.fee*(orders.leg=='btc'));fees_h=add(orders.fee*(orders.leg!='btc'))
    direction=np.diff(btc*u['spot'],prepend=0)-turn-moved*prev-fees_b
    basis=np.diff(pair*(u['spot']-u['mark']),prepend=0)+signed+moved*prev-fees_h
    np.testing.assert_allclose(direction+basis+a['funding'],np.diff(nav,prepend=1e6),atol=1e-6,rtol=0)
    return pd.DataFrame(dict(cash=cash,btc=btc,pair=pair,nav=nav,directional_net=direction,basis_net=basis,
         funding=a['funding'],spot_fees=fees_b,hedge_fees=fees_h,target=a['target'],held=a['held']),index=ix)
def windows(ix,a,held):
    for start in pd.date_range(ix[0],ix[-1],freq='MS'):
        end=start+pd.DateOffset(months=7)
        if end>ix[-1]+pd.Timedelta(hours=1):break
        sel=(ix>=start)&(ix<end)
        yield dict(start=start,**concentration(a[sel],ix[sel],episodes(held[sel]),''))
def statistics(frame,contrasts):
    out=[]
    for treat,ctrls in contrasts:
        for block in [7,30,60]:
            out.extend(paired_daily(frame[[treat,*ctrls]],[(treat,c) for c in ctrls],block))
    return pd.DataFrame(out)
def study(name,inputs=None):
    ix,u=inputs or load_data(name)
    out=P/name;out.mkdir(exist_ok=True)
    sums=[];wins=[];tests=[];interactions=[];program=[];audit=[];verdict={}
    for mode in ['standard','stress']:
        print(name,mode,flush=True)
        n=24 if name=="check" else last_hours(name)
        prior=pd.read_parquet(OUT/name/(mode+'_net.parquet')) if inputs is None else None
        base=simulate(ix,u,None,mode,sleeve='base',exit_hours=n)
        if name!='check':np.testing.assert_array_equal(base['net'],u[mode+'_net'])
        panel={};masks={}
        def log(tag,z,s=None):
            p=mode+'_'+tag
            panel[tag]=z['net'];masks[tag]=z['held']
            b=account(ix,u,z);m=report(z)
            if s is not None:
                q=s['reviews'].copy()
                if len(q):
                    sold=set(z['orders'].query('leg=="btc" and side<0').hour)
                    q['actual_sale_hour']=q.activated & (q.due+1).isin(sold)
                    q.to_csv(out/(p+'_review.csv'),index=False)
                    m['trims']=int(q.actual_sale_hour.sum())
                    m['adjacent']=int(q[q.actual_sale_hour].i.diff().eq(24).sum())
                    m['approved']=int((q.accepted>0).sum())
            sums.append(dict(cost=mode,arm=tag,**m,direction=b.directional_net.sum(),basis=b.basis_net.sum(),hedge_hours=int((b.pair>0).sum())))
            if tag in ['kd','no_kd','hard','off','kd_delay','permuted','shifted','single','stable45']:
                b.to_parquet(out/(p+'_ledger.parquet'))
                z['orders'].to_csv(out/(p+'_fills.csv'),index=False)
                z['requests'].to_csv(out/(p+'_requests.csv'),index=False)
            for w in windows(ix,z['net'],z['held']):wins.append(dict(cost=mode,arm=tag,**w))
        def execute(s=None,sleeve='early',boost=True):
            return execution(ix,u,None,mode,source=s,sleeve=sleeve,boost=boost,exit_hours=n)
        log('parent',base)
        log('off',execute(None,'none'))
        log('no_kd',execute())
        log('no_kd_delay',execute(None,'base'))
        early=execute(None,'early',False)
        log('early45',early)
        coupled=simulate(ix,u,policy15(ix,u,'kd',False),mode,sleeve='early',exit_hours=n)
        log('rev15',coupled,coupled)
        for arm in ['kd','hard','shifted','permuted','teacher','single']:
            s=shadow(ix,u,name,mode,'kd' if arm=='single' else arm,arm!='single')
            z=execute(s)
            log(arm,z,s)
            if arm=='kd':
                
                old=execute(s,'base',False)
                log('kd_base45',old,s)
                if name!='check':np.testing.assert_array_equal(old['net'],s['net'])
                log('stable45',execute(s,'early',False),s)
                log('kd_delay',execute(s,'base'),s)
                log('kd_off',execute(s,'none'),s)
                if prior is not None and name!='check':
                    for tag,col in [('rev15','kd'),('kd_base45','kd_base'),('early45','early'),('off','none')]:
                        np.testing.assert_array_equal(panel[tag],prior[col].values)
                for t in ([3650,11866,13256,19100] if name=='paper' else [len(ix)//2]):
                    w={k:v[:t] for k,v in u.items()}
                    ss=shadow(ix[:t],w,name,mode,'kd',terminal=False)
                    zz=execution(ix[:t],w,None,mode,source=ss,terminal=False)
                    np.testing.assert_array_equal(ss['target'],s['target'][:t])
                    np.testing.assert_array_equal(zz['net'],z['net'][:t])
                    audit.append(dict(mode=mode,end=ix[t-1],count=t,exact=True))
        frame=pd.DataFrame(panel,index=ix)
        frame.to_parquet(out/(mode+'_net.parquet'))
        test=statistics(frame,[('kd',['hard','shifted','permuted']),('kd',['rev15','no_kd','single','kd_off']),('no_kd',['off']),('stable45',['rev15'])])
        test['cost']=mode;tests.append(test)
        v=100*np.expm1(np.log1p(frame).sum())
        for typ,a,b,c,e in [('coupled45','rev15','kd_base45','early45','parent'),('isolated45','stable45','kd_base45','early45','parent'),('isolated65','kd','kd_delay','no_kd','no_kd_delay')]:
            interactions.append(dict(cost=mode,kind=typ,early_effect=v[a]-v[b],plain_effect=v[c]-v[e],interaction=v[a]-v[b]-v[c]+v[e]))
        group=episodes((u[mode+'_parent']>0))
        k=np.flatnonzero(np.diff(group,prepend=0)>0)+1
        edges=np.unique(np.r_[0,k[k<len(ix)],len(ix)])
        for i,j in zip(edges,edges[1:]):
            g=100*np.log1p(frame.iloc[i:j]).sum()
            program.append(dict(cost=mode,start=ix[i],end=ix[j-1],**{c:g.kd-g[c] for c in ['hard','shifted','permuted','no_kd','single']}))
        metrics=list(metric(z['net']))
        hist=pd.read_csv(OUT/name/'summary.csv').query('cost==@mode')[metrics].max() if inputs is None and name!='check' else None
        current=pd.Series(metric(panel['kd']))
        gap=current-pd.Series(metric(panel['rev15']))
        pos=test.query('block==30 and treatment=="kd" and control in ["hard","permuted","shifted"]')
        div=[a['diversified'] for a in wins if a['arm']=='kd' and a['cost']==mode]
        verdict[mode]=dict(delta=gap.to_dict(),all5=bool((gap>0).all()),vs_best=(current-hist).to_dict() if hist is not None else None,
                stat=bool(len(pos)==6 and ((pos.low>0)&(pos.holm<.05)).all()),windows=len(div),diverse=int(sum(div)))
    for file,t in [('summary',sums),('windows',wins),('interaction',interactions),('prefix',audit),('episode_gaps',program)]:
        if t:pd.DataFrame(t).to_csv(out/(file+'.csv'),index=False)
    pd.concat(tests).to_csv(out/'tests.csv',index=False)
    (out/'verdict.json').write_text(json.dumps(verdict,indent=2))
    print('done',name,flush=True)
if __name__=='__main__':
    verify16()
    for q in sys.argv[1:] or ['paper','check','extra','proxy','nov']:
        assert q in ['paper','check','extra','proxy','nov']
        study(q)
