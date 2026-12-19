"""Statistics from returns only. No access to fitting or execution modules."""
import numpy as np,pandas as pd,json
from pathlib import Path
H=Path(__file__).resolve().parent
cfg=json.loads((H/'protocol.json').read_text(encoding='utf-8-sig'))
def holm(p):
    i=np.argsort(p);z=np.empty(len(p))
    z[i]=np.minimum(1,np.maximum.accumulate(np.asarray(p)[i]*np.arange(len(p),0,-1)))
    return z
def analyze(sample,f):
    assert f.index.equals(pd.date_range(f.index[0],periods=len(f),freq='h')) and np.isfinite(f.values).all() and f.min().min()>-1
    m=[];tests=[];factor=[]
    d=np.log1p(f).resample('D').sum();n=len(d);assert n*24==len(f)
    ret=lambda v:100*np.expm1(v)
    for k in f:
        x=f[k];u=d[k];nav=np.r_[1,(1+x).cumprod()]
        dn=np.sqrt(np.mean(np.minimum(x,0)**2));m0=np.sqrt(8760)*x.mean()
        m.append([sample,k,ret(u.sum()),ret(u.mean()*365),m0/x.std() if x.std() else np.nan,m0/dn if dn else np.nan,100*(nav/np.maximum.accumulate(nav)-1).min(),ret(u.sum()-u.nlargest(5).sum()),ret(u.sum()-u.rolling(90).sum().max()) if n>=90 else None])
    for mode in cfg['modes']:
        y=d[mode+'_basis'].values
        a=d[mode+'_parent'].values;b=d[mode+'_carry'].values
        X=np.column_stack([np.ones(n),a,b])
        # HAC(30) standard error of intercept, daily log returns, diagnostic only.
        if n>=90 and np.linalg.matrix_rank(X)==3 and np.std(y)>1e-12:
            param=np.linalg.lstsq(X,y,rcond=None)[0];v=X*(y-X@param)[:,None]
            B=np.linalg.inv(X.T@X);S=v.T@v
            for lag in range(1,31):
                auto=v[lag:].T@v[:-lag];S+=(1-lag/31)*(auto+auto.T)
            se=np.sqrt(max(0,(B@S@B)[0,0]))
            factor.append([sample,mode,np.corrcoef(y,a)[0,1],np.corrcoef(y,b)[0,1],*(1e4*np.array([param[0],param[0]-1.96*se,param[0]+1.96*se]))])
    cs=np.vstack([np.zeros(f.shape[1]),np.cumsum(np.tile(d.values,(2,1)),axis=0)])
    value=ret(d.sum())
    for L in [7,30,60]:
        if n<2*L:continue
        rng=np.random.default_rng(20000+L);sizes=np.minimum(L,n-np.arange(0,n,L));v=[]
        for _ in range(40):
            s=rng.integers(n,size=(250,len(sizes)));v.append(ret((cs[s+sizes]-cs[s]).sum(axis=1)))
        sims=pd.DataFrame(np.vstack(v),columns=f.columns)
        rows=[]
        for mode in cfg['modes']:
            a=mode+'_kd'
            for ctrl in cfg['arms'][1:]:
                b=mode+'_'+ctrl;dif=d[a]-d[b]
                bad=dif.nlargest(5).index
                trimmed=ret(d[a].drop(bad).sum())-ret(d[b].drop(bad).sum())
                active=int((dif.groupby(np.arange(n)//30).sum().abs()>1e-10).sum())
                gap=value[a]-value[b];delta=sims[a]-sims[b]
                lo,hi=delta.quantile([.025,.975]);p=(1+sum((delta-gap).abs()>=abs(gap)))/10001
                rows.append([sample,mode,ctrl,L,gap,lo,hi,p,active,trimmed])
        t=pd.DataFrame(rows,columns='sample mode control days gap low high p active_blocks trim_gap'.split())
        t['holm']=holm(t.p);tests.append(t)
    return pd.DataFrame(m,columns='sample arm cum cagr sharpe sortino mdd ex_top5 ex_top90'.split()),pd.concat(tests),pd.DataFrame(factor,columns='sample mode parent_corr carry_corr alpha_bp_day low high'.split())
def save(root,panels):
    ans=[analyze(k,x) for k,x in panels.items()]
    m,t,g=[pd.concat([r[i] for r in ans],ignore_index=True) for i in range(3)]
    t['holm_across_samples']=t.groupby('days').p.transform(holm)
    for name,table in [('metrics',m),('tests',t),('factors',g)]:table.to_csv(root/(name+'.csv'),index=False)
    a=t[t.days==30]
    verdict={'prospective':list(panels)==['future'],'primary_tests':len(a),'primary_significant':int((a.holm<.05).sum())}
    verdict['confirmed']=bool(verdict['prospective'] and len(a)==12 and len(t)==36 and (a.low>0).all() and (a.holm<.05).all() and (a.active_blocks>=10).all() and (a.trim_gap>0).all() and (t.gap>0).all())
    verdict['independent_source_supported']=bool(verdict['prospective'] and len(g)==2 and (g.low>0).all() and (m[m.arm.str.endswith('_basis')].cum>0).all())
    (root/'verdict.json').write_text(json.dumps(verdict,indent=2))
    print(verdict)
if __name__=='__main__':save(H/'results',{n:pd.read_parquet(H/'results'/n/'net.parquet') for n in cfg['historical']})

