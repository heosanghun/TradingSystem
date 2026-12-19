"""Recompute the stored metrics from packaged paths, independently of local engine."""
import offline
from analysis19 import *
from families19 import analyze_book
import hashlib
R=H/'results'
def verify():
    if not __debug__:raise RuntimeError("Do not use -O")
    if (H/'MANIFEST.txt').exists():
        for line in (H/'MANIFEST.txt').read_text(encoding='utf-8').splitlines():
            v,p=line.split('  ',1);assert hashlib.sha256((H/p).read_bytes()).hexdigest()==v,p
    path=pd.read_parquet(R/'legacy_recovered.parquet')
    for row in pd.read_csv(R/'legacy_runs.csv',dtype={'run':str}).itertuples():
        z=path[row.run+'_P'+str(row.phase)]
        np.testing.assert_allclose(100*((1+z).prod()-1),row.cum,rtol=0,atol=1e-8)
        if row.phase==2:np.testing.assert_allclose(z,path[row.run+'_archived_net'],atol=1e-12,rtol=0)
    for row in pd.read_csv(R/'gate.csv',dtype={'run':str}).itertuples():
        z=path[row.run+'_'+row.rule+'_decision']
        assert np.count_nonzero(np.diff(np.r_[0,z]))==row.changes
        np.testing.assert_allclose(100*((1+path[row.run+'_'+row.rule+'_net']).prod()-1),row.net_pct,atol=1e-8,rtol=0)
    for row in pd.read_csv(R/'depth_summary.csv').itertuples():
        d=pd.read_csv(H/'depth_rows.csv')
        a=d[(d.cost==row.mode)&(d.arm==row.arm)];s=a[a.status=='covered']
        assert len(a)==row.total and len(s)==row.used and s.age_ms.between(0,2000).all()
        np.testing.assert_allclose(((s.price25-s.price)*(s.side+.001)*s.qty).sum(),row.net_extra,atol=1e-6,rtol=0)
    metrics=[];tests=[]
    for n in cfg['historical_only']:
        x=pd.read_parquet((H/'dry' if n=='nov' else R)/(n+'.parquet'))
        m,t=analyze(n,x);metrics.append(m);tests.append(t)
    m=pd.concat(metrics,ignore_index=True);t=pd.concat(tests,ignore_index=True)
    t['holm_all']=t.groupby('block').p.transform(holm)
    for key,u in [('tests',t),('metrics',m),('selection',analyze_book(pd.read_parquet(R/'selection_daily.parquet')))]:
        d=pd.read_csv(R/(key+'.csv'))
        pd.testing.assert_frame_equal(d,u,check_dtype=False,check_exact=False,atol=1e-8,rtol=1e-10)
        print(key,len(d),'OK')
    print('PASS. Historical only.')
if __name__=='__main__':verify()

