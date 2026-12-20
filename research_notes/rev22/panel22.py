from fit22 import *
START={'dev':'2021-10-01','new':'2024-01-01','future':'2026-12-20'}
NAV=30000.
def orders(ix,u,assets,ids,variant=None):
    p=u['close'];s=scores(ix,u,ids)
    trend=p[ids]/p[ids-168]-1
    long=p[ids]/p[ids-720]-1
    # Breadth and momentum are measured at the decision, never in the trade window.
    eligible=(np.median(long,axis=1)>0)&(np.median(trend,axis=1)>-.04)
    s['rule']=np.stack([trend,trend],axis=-1)
    s['cash']=np.zeros_like(s['rule'])
    acts={}
    for arm,v in s.items():
        best=v.max(-1)
        if variant:
            length,alpha=variant
            # Same prior trend for all students. Only the choice of target differs.
            prior=np.log(p[ids]/p[ids-length])
            if arm!='cash':best=prior+(alpha*best if arm!='rule' else 0.)
        rank=(-best).argsort(axis=1,kind='stable').argsort(axis=1)
        acts[arm]=np.where(eligible[:,None]&(best>0)&(rank<3),1+v.argmax(-1),0)
    return s,acts
def replay(ix,u,assets,ids,acts,mode,arm,begin):
    nav=np.full(len(ix)-begin,NAV);eq=NAV
    pnl=np.zeros(acts.shape);events=[];fills=[]
    for t,i in enumerate(ids):
        left=i+1-begin
        assert left==PERIOD*t
        total=np.zeros(PERIOD)
        if eq<3*5000:
            nav[left:left+PERIOD]=eq;continue
        for j in np.flatnonzero(acts[t]):
            a=assets[j];act=int(acts[t,j])
            path,amt,fee,slip,last,dust=trade(u,i,j,a,act,5000,mode,fills)
            total+=path
            pnl[t,j]=path[-1]
            events.append([mode,arm,t,ix[i+1],a,act,amt,fee,slip,dust,path[-1],last])
        nav[left:left+PERIOD]=eq+total;eq=nav[left+PERIOD-1]
    nav[len(ids)*PERIOD:]=eq
    assert nav.min()>0 and abs(eq-NAV-pnl.sum())<1e-6
    g=pd.DataFrame(fills,columns='symbol signal_index order_index execution_index side requested filled reference mid price fee impact cash units'.split())
    g['mode']=mode;g['arm']=arm
    for lab,src in [('observed','order_index'),('settled','execution_index')]:
        g[lab]=ix[g[src].astype(int)]+pd.Timedelta(hours=1)
    if len(g):
        assert (g.observed<g.settled).all()
        assert (g.filled<=g.requested+1e-9).all()
        assert ((g.execution_index-g.signal_index)<=PERIOD).all()
        assert (g.units>=-1e-7).all()
    return nav,pnl,events,g
def run(window,out,assets=ASSETS,variant=None):
    ix,u,gaps=data(assets,window)
    begin=ix.get_loc(pd.Timestamp(START[window],tz='UTC'))
    ids=np.arange(begin-1,len(ix)-PERIOD,PERIOD)
    s,actions=orders(ix,u,assets,ids,variant)
    for k in [len(ids)//3,2*len(ids)//3]:
        stop=ids[k]+1
        part={a:v[:stop] for a,v in u.items()}
        s0,act0=orders(ix[:stop],part,assets,ids[:k+1],variant)
        for arm in ARMS:
            np.testing.assert_allclose(s0[arm],s[arm][:k+1],rtol=0,atol=1e-11)
            np.testing.assert_array_equal(act0[arm],actions[arm][:k+1])
    out.mkdir(exist_ok=True,parents=True)
    fees=[];logs=[];table={};results={}
    for mode in MODES:
        for arm in ARMS:
            k=mode+'_'+arm
            nav,pnl,events,g=replay(ix,u,assets,ids,actions[arm],mode,arm,begin)
            fees.extend(events)
            if len(g):logs.append(g)
            table[k]=nav;results[k]=pnl
    pd.DataFrame(gaps,columns=['symbol','hour']).to_csv(out/'missing.csv',index=False)
    pd.DataFrame(table,index=ix[begin:]).to_parquet(out/'nav.parquet')
    pd.DataFrame(fees,columns='mode arm cohort start symbol action paid fees impact dust net_usdt last_offset'.split()).to_csv(out/'trades.csv',index=False)
    if logs:pd.concat(logs,ignore_index=True).to_parquet(out/'fills.parquet')
    np.savez_compressed(out/'paired.npz',**results,**{'actions_'+a:x for a,x in actions.items()},**{'score_'+a:x for a,x in s.items()},clock=ix[ids+1].as_unit('ns').asi8,assets=assets,
        market=np.log(u['close'][ids+PERIOD]/u['close'][ids]).mean(axis=1))
    print(window,len(ids),len(gaps),len(fees),flush=True)
if __name__=='__main__':
    if (H/'seal.json').exists():raise RuntimeError('sealed')
    run('dev',R/'initial')
    run('dev',R/'initial_auxiliary',AUX)

