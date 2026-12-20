"""Evaluate fixed student, direct and placebo arms under common samples and budgets."""
from policy23 import *
from archives22 import sha
import market22,datetime as dt,os
def panel(win):
    if win in ('dev','new'):return (*data(window=win),ASSETS)
    future=win=='future'
    start,stop=('2026-10-01','2027-12-20') if future else ('2023-11-01','2026-12-01')
    months=pd.date_range(start,stop,freq='MS',inclusive='left').strftime('%Y-%m')
    ix=pd.date_range(start,stop,tz='UTC',freq='h',inclusive='left')
    gaps=[];all_data=[]
    old=market22.H
    try:
        market22.H=P
        for a in NEW:
            d=pd.concat([market22.load_archive(a,m) for m in months])
            assert d.index.is_unique and d.index.is_monotonic_increasing
            d=d.reindex(ix);missing=d.close.isna()
            if missing.sum()>12 or missing.iloc[0]:raise ValueError('missing '+a+str(missing.sum()))
            gaps.extend((a,j)for j in ix[missing]);all_data.append(d)
    finally:market22.H=old
    u={k:np.column_stack([d[k].ffill() if k=='close' else d[k].fillna(0) for d in all_data]) for k in ('close','volume','quote_volume','taker_buy_quote_vol')}
    assert np.isfinite(np.stack(list(u.values()))).all()
    return ix,u,gaps,NEW
def stats(out,z,ts,assets):
    tests=[];details=[];summary=[];by=[];coh=[];verdict={}
    for m in MODES:
        def pnl(a):return z[m+'_'+a]
        for arm in ARMS+['old']:
            y=pnl(arm).sum(1);r=ts[(ts['mode']==m)&(ts.arm==arm)&(ts.paid>0)]
            assert abs(y.sum()-r.net_usdt.sum())<1e-5
            fees=r.fees.sum();impact=r.impact.sum()
            summary.append([m,arm,len(r),(y!=0).sum(),y.sum()+fees+impact,fees,impact,y.sum(),*b.spread(y)])
            for j,a in enumerate(assets):by.append([m,arm,a,pnl(arm)[:,j].sum(),np.count_nonzero(pnl(arm)[:,j])])
        d=pnl('kd')-pnl('direct');x=d.sum(1);blocks=np.add.reduceat(x,np.arange(0,len(x),10))
        details.append([m,np.count_nonzero(abs(d)>1e-8),*b.sign(x),*b.sign(blocks),*b.spread(x),x.sum()-max(d.sum(0).max(),0),x.sum()-max(blocks.max(),0)])
        for i,t in enumerate(z['clock']):coh.append([m,pd.to_datetime(t,unit='ns',utc=True),*[pnl(a)[i].sum() for a in ARMS+['old']],x[i]])
        gaps=np.stack([(pnl('kd')-pnl(a)).sum(1) for a in ARMS[1:]],axis=1)
        for n in [3,10,20]:
            for a,row in zip(ARMS[1:],b.interval(gaps,n)):tests.append([m,a,n*3,*row])
    s=pd.DataFrame(summary,columns='mode arm trades groups gross fees impact net top effective trim5'.split())
    t=pd.DataFrame(tests,columns='mode control days gap lower upper p'.split())
    t['holm']=t.groupby('days').p.transform(b.holm)
    c=pd.DataFrame(details,columns='mode changes wins losses p wins30 losses30 p30 top effective trim5 ex_asset ex_block'.split());c['holm30']=b.holm(c.p30)
    for name,d in [('test',t),('summary',s),('contrast',c),('cohorts',pd.DataFrame(coh,columns=['mode','start',*ARMS,'old','delta'])),('asset',pd.DataFrame(by,columns='mode arm asset net trades'.split()))]:d.to_csv(out/(name+'.csv'),index=False)
    q=t[t.days==30];kd=s[s.arm=='kd']
    ok=(q.lower>0)&(q.holm<.05)
    verdict.update(significant=int(ok.sum()),total=len(q),primary=bool(ok[q.control=='direct'].all()),all_controls=bool(ok.all()),
        sign_test=bool(((c.wins30+c.losses30>=10)&(c.wins30>c.losses30)&(c.holm30<.05)).all()),
        concentrated_ok=bool(all(((v.top<=40)&(v.effective>=4)&(v.trim5>0)).all() for v in (kd,c)) and (c.ex_asset>0).all() and (c.ex_block>0).all()))
    return verdict
def evaluate(win,out):
    ix,u,gaps,assets=panel(win)
    start={'dev':'2021-10-01','new':'2024-01-01','blind':'2024-01-01','future':'2026-12-20'}[win]
    begin=ix.get_loc(pd.Timestamp(start,tz='UTC'));ids=np.arange(begin-1,len(ix)-PERIOD,PERIOD)
    cfg=json.loads((P/'policy.json').read_text())
    obs=signals(ix,u,ids)
    _,old=b.orders(ix,u,assets,ids,b.MIX)
    for cut in [len(ids)//3,len(ids)*2//3]:
        k=ids[cut]+1
        sub={a:x[:k] for a,x in u.items()}
        pre=signals(ix[:k],sub,ids[:cut+1])
        for arm in ARMS:
            for x,y in zip(policy(pre,arm,cfg),policy(obs,arm,cfg)):
                np.testing.assert_allclose(x,y[:cut+1],rtol=0,atol=1e-10)
        np.testing.assert_array_equal(b.orders(ix[:k],sub,assets,ids[:cut+1],b.MIX)[1]['kd'],old['kd'][:cut+1])
    scores=[];events=[];logs=[];nav={};z={}
    for m in MODES:
        v,p,ev,g=b.replay(ix,u,assets,ids,old['kd'],m,'old',begin)
        nav[m+'_old']=v;z[m+'_old']=p
        events.extend([row[:6]+[None,5000]+row[6:] for row in ev])
        for arm in ARMS:
            v,p,ev,f,acts,sc=simulate(ix,u,ids,assets,obs,arm,cfg,m,True)
            nav[m+'_'+arm]=v;z[m+'_'+arm]=p;events.extend(ev)
            if m=='standard':
                for t,i in enumerate(ids):
                    for j,a in enumerate(assets):scores.append([arm,t,ix[i+1],a,sc[t,j],acts[t,j],obs[1][t,j],obs[2][t,j]])
            for row in f:logs.append([m,arm,ix[row[2]]+pd.Timedelta(hours=1),ix[row[3]]+pd.Timedelta(hours=1),*row])
    pd.DataFrame(scores,columns='arm cohort decision symbol predicted_net_bp proposed_action residual vol'.split()).to_csv(out/'decisions.csv',index=False)
    ts=pd.DataFrame(events,columns='mode arm cohort start symbol action predicted_net_bp budget paid fees impact dust net_usdt last_offset'.split())
    ts.to_csv(out/'trades.csv',index=False)
    fl=pd.DataFrame(logs,columns='mode arm observed settled symbol signal_index order_index execution_index side requested filled reference mid price fee impact cash units'.split())
    if len(fl):
        assert (fl.observed<fl.settled).all() and (fl.requested+1e-8>=fl.filled).all() and (fl.cash>=-1e-6).all()
        np.testing.assert_allclose(fl.fee,fl.price*fl.filled*.001,atol=1e-7)
        np.testing.assert_allclose(fl.impact,abs(fl.price-fl.mid)*fl.filled,atol=1e-7)
        for (m,arm),g in fl.groupby(['mode','arm']):
            amt=(-g.side*g.price*g.filled-g.fee).sum()
            assert abs(amt-z[m+'_'+arm].sum())<1e-5
    fl.to_parquet(out/'fills.parquet')
    pd.DataFrame(gaps,columns=['symbol','hour']).to_csv(out/'missing.csv',index=False)
    ret=np.log(u['close'][ids+PERIOD]/u['close'][ids])
    z.update(clock=ix[ids+1].as_unit('ns').asi8,assets=assets,market=ret.mean(1))
    np.savez_compressed(out/'paired.npz',**z)
    nav=pd.DataFrame(nav,index=ix[begin:]);nav.to_parquet(out/'nav.parquet')
    verdict=stats(out,z,ts,assets)
    c=np.corrcoef(ret.T);verdict.update(corr=float(c[np.triu_indices(8,1)].mean()),groups=len(ids),gaps=len(gaps),fills=len(fl))
    period='new' if win=='blind' else win
    src=U/'results'
    old=pd.read_parquet(src/('btc_'+period)/'net.parquet')
    f=pd.read_parquet(R/('btc_'+period)/'net.parquet')
    ref=pd.read_parquet(src/period/'fund_returns.parquet')
    assert all(v.index.as_unit('ns').equals(f.index.as_unit('ns')) for v in [nav,ref,old])
    nav.index=f.index;old.index=f.index
    rows=[];paths={};blocks=[]
    for m in MODES:
        versions={'rev22':970000*(1+old[m+'_kd']).cumprod()+nav[m+'_old']}
        for a in ARMS+['all_direct','btc_change_only']:
            k='direct' if a=='all_direct' else 'kd'
            alt='old' if a=='btc_change_only' else 'direct' if a=='all_direct' else a
            versions[a]=970000*(1+f[m+'_'+k]).cumprod()+nav[m+'_'+alt]
        for a,eq in versions.items():
            r=eq.values/np.r_[1e6,eq.values[:-1]]-1
            if a=='rev22' and win in ('dev','new'):np.testing.assert_allclose(r,ref[m+'_kd'],atol=1e-11,rtol=0)
            paths[m+'_'+a]=r;rows.append([m,a,*b.c.old.metrics(r)])
            changes=np.diff(np.r_[1e6,eq.values]);blocks.append([m,a,*b.spread(np.add.reduceat(changes,np.arange(0,len(changes),720)))])
    b.residual(out,{m:f[m+'_kd'] for m in MODES})
    pd.DataFrame(paths,index=f.index).to_parquet(out/'fund_returns.parquet')
    pd.DataFrame(blocks,columns='mode arm top30 effective30 ex5blocks'.split()).to_csv(out/'fund_spread.csv',index=False)
    t=pd.DataFrame(rows,columns='mode arm cum cagr sharpe sortino mdd ex5 ex90'.split())
    t.to_csv(out/'portfolio.csv',index=False)
    verdict.update(alpha=bool((pd.read_csv(out/'factor.csv').low>0).all()),prospective=win=='future',
        better7=all((g.set_index('arm').loc['kd',t.columns[2:]]>g.set_index('arm').loc['rev22',t.columns[2:]]).all() for _,g in t.groupby('mode')))
    verdict['supported']=all(verdict[k] for k in ['primary','all_controls','sign_test','concentrated_ok','alpha'])
    (out/'verdict.json').write_text(json.dumps(verdict,indent=2))
    print(win,verdict,flush=True)
    print(t[t.arm.isin(['kd','rev22','all_direct'])].round(4).to_string(index=False))
if __name__=='__main__':
    if (P/'seal.json').exists():raise ValueError('locked')
    for w in ['dev','new']:
        (R/w).mkdir(exist_ok=True);evaluate(w,R/w)

