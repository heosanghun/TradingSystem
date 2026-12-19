"""Exploratory simultaneous Sortino bands using the public weekly block convention."""
from pathlib import Path
import numpy as np,pandas as pd,json
def estimate(df,base,target,group,days=7):
    x=df.to_numpy()
    n=len(x);m=len(df.columns)
    L=days*24;zero=np.zeros(m,dtype=int)
    data=np.column_stack([x,np.minimum(x,0)**2])
    def sortino(z):
        r=z/n
        den=np.sqrt(np.maximum(0,r[...,m:]))
        zero[:]+=np.atleast_2d(den==0).sum(axis=0)
        return np.sqrt(8760)*np.divide(r[...,:m],den,out=np.zeros_like(den),where=den>0)
    t=sortino(data.sum(axis=0))
    q,rem=divmod(n,L)
    cs=np.vstack([np.zeros(2*m),np.cumsum(np.r_[data,data[:L]],axis=0)])
    full=cs[L:n+L]-cs[:n];part=cs[rem:n+rem]-cs[:n]
    rg=np.random.default_rng(42)
    reps=[]
    for i in range(100):
        sums=full[rg.integers(n,size=(50,q))].sum(axis=1)+part[rg.integers(n,size=50)]
        reps.append(sortino(sums))
    z=np.vstack(reps)
    b=df.columns.get_loc(base);j=df.columns.get_loc(target)
    out=[]
    for diff in [False,True]:
        u=t-t[b] if diff else t
        v=z-z[:,[b]] if diff else z
        sd=v.std(axis=0,ddof=1)
        include=sd>1e-12
        if group=='P31_P62':include[b]=False
        crit=np.quantile((np.abs(v[:,include]-u[include])/sd[include]).max(axis=1),.95)
        assert include[j] and np.isfinite(crit)
        out.append([group,days,zero.sum(),zero[j],int(include.sum()),target,base if diff else 'zero',u[j],u[j]-crit*sd[j],u[j]+crit*sd[j]])
    return out
def bands(root):
    p=pd.read_parquet(root/'p_paths.parquet')
    grid=pd.read_parquet(root/'results/paper_standard_net.parquet')
    rows=estimate(p[['P28',*p.columns[30:]]],'P28','P61','P31_P62')
    ref=json.loads((root/'bands.json').read_text())['32']
    np.testing.assert_allclose([v[-2:] for v in rows],list(ref.values()),atol=1e-9,rtol=0)
    rows+=estimate(p,'P28','P61','P01_P62')
    for days in [7,30,60]:rows+=estimate(grid,'0000','1111','Rev18',days)
    return pd.DataFrame(rows,columns=['family','days','zero_den_draw_cells','zero_den_target','n','target','vs','sortino_or_gap','lo','hi'])
if __name__=='__main__':
    x=bands(Path('.'));x.to_csv('bands.csv',index=False)
    print(x.round(6).to_string(index=False))

