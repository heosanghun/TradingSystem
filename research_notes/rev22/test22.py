"""Predefined economic and inference guards. Cluster every contemporaneous asset together."""
from panel22 import *
from math import comb
def holm(p):
    order=np.argsort(p);out=np.empty(len(p))
    out[order]=np.minimum(1,np.maximum.accumulate(np.asarray(p)[order]*np.arange(len(p),0,-1)))
    return out
def spread(x):
    p=np.sort(np.maximum(x,0))[::-1]
    return [100*p[0]/p.sum() if p.sum()>0 else np.nan,p.sum()**2/(p@p) if p.sum()>0 else 0,x.sum()-p[:5].sum()]
def interval(a,L):
    n=len(a);cs=np.vstack([np.zeros(a.shape[1]),np.tile(a,(2,1)).cumsum(0)])
    lengths=np.minimum(L,n-np.arange(0,n,L))
    rng=np.random.default_rng(22000+L)
    total=a.sum(0)
    sam=[]
    for _ in range(20):
        ids=rng.integers(n,size=(500,len(lengths)))
        sam.append((cs[ids+lengths]-cs[ids]).sum(1))
    b=np.vstack(sam);lo,hi=np.quantile(b,[.025,.975],axis=0)
    prob=(1+(np.abs(b-total)>=np.abs(total)).sum(0))/10001
    return np.column_stack([total,lo,hi,prob])
def sign(x):
    w=int((x>1e-8).sum());l=int((x< -1e-8).sum());n=w+l
    p=min(1.,2*sum(comb(n,i) for i in range(min(w,l)+1))/2**n)
    return [w,l,p]
def stats(out):
    with np.load(out/'paired.npz') as f:z=dict(f)
    tests=[];summary=[];paired=[];assets=[];clocks=[]
    t=pd.read_csv(out/'trades.csv')
    for m in MODES:
        def amt(a):return z[m+'_'+a]
        for a in ARMS:
            pnl=amt(a);x=pnl.sum(1);v=t[(t['mode']==m)&(t.arm==a)&(t.paid>0)]
            assert abs(x.sum()-v.net_usdt.sum())<1e-5
            blocks=np.add.reduceat(x,np.arange(0,len(x),10))
            summary.append([m,a,len(v),v.cohort.nunique(),len(x),x.sum(),v.fees.sum(),v.impact.sum(),*spread(x),*spread(blocks)])
            for j,sym in enumerate(z['assets']):assets.append([m,a,sym,pnl[:,j].sum(),(pnl[:,j]!=0).sum()])
        d=amt('kd')-amt('direct');ds=d.sum(1);blocks=np.add.reduceat(ds,np.arange(0,len(ds),10))
        paired.append([m,int((abs(d)>1e-8).sum()),*sign(ds),*sign(blocks),*spread(ds),ds.sum()-max(0,d.sum(0).max()),ds.sum()-max(0,blocks.max())])
        for i,ts in enumerate(z['clock']):
            clocks.append([m,pd.to_datetime(ts,unit='ns',utc=True),*[amt(a)[i].sum() for a in ARMS],ds[i]])
        controls=ARMS[1:]
        values=np.stack([(amt('kd')-amt(a)).sum(1) for a in controls],axis=1)
        for length in [3,10,20]:
            for a,res in zip(controls,interval(values,length)):tests.append([m,a,length*3,*res])
    q=pd.DataFrame(paired,columns='mode changed_cells wins losses sign_p wins30 losses30 sign30_p top_share effective trim5 ex_asset ex_block'.split())
    q['holm30']=holm(q.sign30_p)
    s=pd.DataFrame(summary,columns='mode arm completed active cohorts net fees impact top_share effective trim5 top30 effective30 trim150'.split())
    t=pd.DataFrame(tests,columns='mode control days gap lower upper p'.split())
    t['holm']=t.groupby('days').p.transform(holm)
    for name,df in [('test',t),('contrast',q),('summary',s),('asset',pd.DataFrame(assets,columns='mode arm asset net n'.split())),('cohorts',pd.DataFrame(clocks,columns=['mode','start',*ARMS,'delta']))]:
        df.to_csv(out/(name+'.csv'),index=False)
    base=t.query('days==30');kd=s[s.arm=='kd']
    verdict=dict(positive_corrected=int(((base.holm<.05)&(base.lower>0)).sum()),total=len(base),
      all_contrasts=bool(len(base)==10 and (base.lower>0).all() and (base.holm<.05).all()),
      paired=bool(((q.wins30+q.losses30)>=10).all() and (q.wins30>q.losses30).all() and (q.holm30<.05).all()),
      stable=bool((q.top_share<=40).all() and (q.effective>=4).all() and (q.trim5>0).all() and (q.ex_asset>0).all() and (q.ex_block>0).all()),
      profitable_spread=bool((kd.top_share<=40).all() and (kd.effective>=4).all() and (kd.trim5>0).all()))
    verdict['supported']=all(verdict[k] for k in ['all_contrasts','paired','stable','profitable_spread'])
    (out/'verdict.json').write_text(json.dumps(verdict,indent=2))
    print(out.name,verdict,flush=True)
def residual(out,market):
    # Diagnostic alpha, realized regressors are never inputs to signals or orders.
    rows=[]
    with np.load(out/'paired.npz') as f:
        n=len(f['clock'])
        for mode in MODES:
            x=market[mode].values[:PERIOD*n].reshape(n,PERIOD)
            btc=np.log1p(x).sum(1)
            X=np.column_stack([np.ones(n),btc,f['market']])
            y=f[mode+'_kd'].sum(1)/NAV
            beta=np.linalg.lstsq(X,y,rcond=None)[0]
            uw=X*(y-X@beta)[:,None]
            B=np.linalg.inv(X.T@X);S=uw.T@uw
            for k in range(1,11):
                M=uw[k:].T@uw[:-k];S+=(1-k/11)*(M+M.T)
            err=np.sqrt(max(0,(B@S@B)[0,0]))
            rows.append([mode,np.corrcoef(btc,y)[0,1],beta[0]*1e4,(beta[0]-1.96*err)*1e4,(beta[0]+1.96*err)*1e4])
    pd.DataFrame(rows,columns='mode btc_corr intercept_bp low high'.split()).to_csv(out/'factor.csv',index=False)

