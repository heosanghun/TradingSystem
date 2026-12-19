"""Outcome-blind procedure. Rates are fractions, reported gains are percentage points."""
import numpy as np,pandas as pd,json
from pathlib import Path
H=Path(__file__).resolve().parent
cfg=json.loads((H/'protocol.json').read_text(encoding='utf-8-sig'))
def holm(p):
    i=np.argsort(p);x=np.empty(len(p));x[i]=np.minimum(1,np.maximum.accumulate(np.asarray(p)[i]*np.arange(len(i),0,-1)))
    return x
def analyze(name,f):
    assert f.index.is_unique and f.index.equals(pd.date_range(f.index[0],periods=len(f),freq='h')) and np.isfinite(f.values).all() and f.min().min()>-1
    d=np.log1p(f).resample('D').sum();n=len(d);assert 24*n==len(f)
    ret=lambda a:100*np.expm1(a)
    rows=[];tests=[];months=[]
    for k in f:
        v=d[k];x=f[k];eq=np.r_[1,(1+x).cumprod()];ann=np.sqrt(8760)*x.mean()
        r=dict(sample=name,strategy=k,cum=ret(v.sum()),sharpe=ann/x.std() if x.std()>0 else np.nan,dd=100*(eq/np.maximum.accumulate(eq)-1).min(),positive_days=(v>1e-12).sum(),active_days=(abs(v)>1e-12).sum())
        for m in (1,5,10):r['without_top'+str(m)]=ret(v.sum()-v.nlargest(m).sum())
        if n>=90:r['without_90d']=ret(v.sum()-v.rolling(90).sum().max())
        rows.append(r)
    cs=np.vstack([np.zeros(len(d.columns)),np.cumsum(np.tile(d.to_numpy(),(2,1)),axis=0)])
    vals=ret(d.sum())
    for b in (7,30,60):
        if n<2*b:continue
        rng=np.random.default_rng(19000+b);sizes=np.minimum(b,n-np.arange(0,n,b))
        rep=[]
        for _ in range(40):
            s=rng.integers(n,size=(250,len(sizes)))
            rep.append(ret((cs[s+sizes]-cs[s]).sum(axis=1)))
        draws=pd.DataFrame(np.vstack(rep),columns=d.columns)
        tests_b=[]
        for cost in cfg['costs']:
            for hedge in ['early','none']:
                a=cost+'_'+hedge+'_kd'
                for c in cfg['arms'][1:]:
                    k=cost+'_'+hedge+'_'+c
                    x=draws[a]-draws[k];gap=vals[a]-vals[k]
                    lo,hi=x.quantile([.025,.975]);delta=d[a]-d[k]
                    bad=delta.nlargest(5).index
                    trim=ret(d[a].drop(bad).sum())-ret(d[k].drop(bad).sum())
                    counts=delta.groupby(np.arange(n)//30).sum()
                    live=int((counts.abs()>1e-10).sum())
                    tests_b.append(dict(sample=name,block=b,cost=cost,hedge=hedge,control=c,gap=gap,lo=lo,hi=hi,p=(1+(abs(x-gap)>=abs(gap)).sum())/10001,active_blocks=live,without_best5_gap=trim))
        t=pd.DataFrame(tests_b);t['holm']=holm(t.p)
        tests.append(t)
    return pd.DataFrame(rows),pd.concat(tests,ignore_index=True)
def decision(t):
    a=t.query("block==30")
    return bool(len(a)==16 and len(t)==48 and (t.gap>0).all() and (a.lo>0).all() and (a.holm<.05).all() and (a.active_blocks>=10).all() and (a.without_best5_gap>0).all())

