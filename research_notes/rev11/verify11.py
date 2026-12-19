"""Check paired holding groups and final release criteria without importing the training stack."""
import json,hashlib,math
from pathlib import Path
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent
R=D/'results'
def sha(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()
def groups(h,log):
    # Same timeline in both arms, including entry and liquidation expenses.
    pos=np.flatnonzero(h.any(axis=1).values | (log!=0).any(axis=1).values)
    if not len(pos):return []
    return np.split(pos,np.where(np.diff(pos)>7*24+1)[0]+1)
def check():
    assert sha(D/'protocol.json')==(D/'protocol.sha256').read_text().strip()
    folds=pd.read_csv(R/'folds.csv')
    hot=folds[folds.key!='off']
    assert (pd.to_datetime(hot['last'],utc=True)<pd.to_datetime(hot.start,utc=True)).all()
    assert len(json.loads((R/'prefix_checks.json').read_text()))==12
    rows=[];summary=[]
    for period,first,end in [('paper','2021-10-01','2024-01-01'),('check','2024-01-01','2024-08-01')]:
        root=R/period
        net=pd.read_parquet(root/'net.parquet')
        held=pd.read_parquet(root/'held.parquet')
        assert net.index.equals(held.index) and net.index.equals(pd.date_range(first,end,freq='h',inclusive='left',tz='UTC'))
        assert np.isfinite(net.values).all() and net.min().min()>-1
        met=pd.read_csv(root/'metrics.csv')
        for m in met.itertuples():
            col=m.mode+'_'+m.arm+('_mix' if m.mix else '')
            np.testing.assert_allclose(100*np.expm1(np.log1p(net[col]).sum()),m.cum_return_pct,atol=1e-8)
            assert m.residual<10*5
        for cost in ('standard','stress'):
            for suffix in ('','_mix'):
                names=[cost+'_'+a+suffix for a in ('kd','hard')]
                log=np.log1p(net[names])
                g=groups(held[names],log)
                ds=[]
                for ix in g:
                    a,b=log.iloc[ix[0]:ix[-1]+1].sum().values
                    ds.append(a-b)
                    rows.append([period,cost,'kd'+suffix,net.index[ix[0]],net.index[ix[-1]],100*np.expm1(a),100*np.expm1(b),1e4*(a-b)])
                np.testing.assert_allclose(sum(ds),log.sum().iloc[0]-log.sum().iloc[1],atol=1e-12)
                # Ignore sub-0.000001 bp ties from dust. Exact two-sided sign test is descriptive only.
                d=np.asarray(ds);n=int((abs(d)>1e-10).sum());w=int((d>1e-10).sum())
                p=min(1.,2*sum(math.comb(n,i) for i in range(min(w,n-w)+1))/2**n)
                summary.append([period,cost,'kd'+suffix,len(g),w,n-w,len(g)-n,p])
    pd.DataFrame(rows,columns='period cost model first_utc last_utc kd_pct hard_pct log_gap_bp'.split()).to_csv(R/'groups.csv',index=False)
    s=pd.DataFrame(summary,columns='period cost model groups wins losses ties sign_p'.split())
    s.to_csv(R/'group_tests.csv',index=False)
    print(s.to_string(index=False))
    verdict=json.loads((R/'verdict.json').read_text())
    assert verdict['passed']==all(verdict['criteria'].values())
    assert not verdict['live'] and not verdict['new_holdout']
    print('checks passed, joint research criteria',verdict['passed'])
    dest=R/'manifest11.json'
    manifests={str(p.relative_to(D).as_posix()):sha(p) for p in sorted(D.rglob('*')) if p.is_file() and p!=dest and '__pycache__' not in p.parts}
    dest.write_text(json.dumps(manifests,indent=2))
    print('files hashed',len(manifests))
if __name__=='__main__':check()
