"""Simultaneous, centered bootstrap screening diagnostic for the archived paper-period streams.
Not an independent test. No adjustment can undo adaptive creation of the strategies.
"""
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent/'results'
P=R.parent.parent/'rev7/results'
def main():
    old=pd.concat([pd.read_parquet(p) for p in sorted(P.glob('paper*returns.parquet'))],axis=1)
    old=old.drop(columns=['no_s3','s0','s1','s2'])
    assert old.shape==(19728,119) and old.columns.is_unique
    new=pd.read_parquet(R/'paper_returns.parquet').drop(columns=['rev7_S3'])
    q=pd.concat([old,new,pd.read_parquet(R/'paper_hybrid.parquet').net.rename('hybrid')],axis=1)
    assert q.shape==(19728,131) and np.isfinite(q.values).all()
    r=q.values;n=len(r);d=n//24;j=q.columns.get_loc('reference')
    a=r.reshape(d,24,-1).sum(1)
    b=(r*r).reshape(d,24,-1).sum(1)
    sr=r.mean(0)*np.sqrt(8760)/r.std(0,ddof=1)
    diff=sr-sr[j]
    rows=[]
    for k in [7,30,60]:
        rng=np.random.default_rng(876000+k)
        samples=[]
        for _ in range(20):
            x=(rng.integers(0,d,(250,int(np.ceil(d/k)),1))+np.arange(k))%d
            x=x.reshape(250,-1)[:,:d]
            counts=np.zeros((250,d))
            np.add.at(counts,(np.arange(250)[:,None],x),1)
            mean=(counts@a)/n
            sd=np.sqrt(np.maximum(0.,(counts@b-n*mean**2)/(n-1)))
            samples.append(mean*np.sqrt(8760)/np.where(sd>1e-12,sd,np.nan))
        s=np.vstack(samples)
        s=s[np.isfinite(s).all(axis=1)]
        e=s-s[:,j,None]-diff
        radius=np.quantile(np.abs(e).max(axis=1),.95)
        for h,label in enumerate(q.columns):
            if h==j:continue
            rows.append(dict(block_days=k,valid=len(s),strategies=len(sr),model=label,sharpe=sr[h],gap=diff[h],
                simultaneous_low=diff[h]-radius,simultaneous_high=diff[h]+radius,
                sharpe_p025=np.quantile(s[:,h],.025),sharpe_p975=np.quantile(s[:,h],.975)))
    report=pd.DataFrame(rows)
    report.to_csv(R/'uncertainty.csv',index=False)
    print(report.query('block_days==30 and model in ["half_s3","hybrid","rev7_S2"]').round(4).to_string(index=False))
if __name__=='__main__':main()
