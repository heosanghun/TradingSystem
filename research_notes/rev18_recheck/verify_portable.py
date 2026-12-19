"""Read-only verification of packaged research outputs. Run without -O."""
from pathlib import Path
import numpy as np,pandas as pd,sys,json,hashlib,tempfile,contextlib,io
from months_check import detail
from bands_check import bands
import attribute18 as a
H=Path(__file__).resolve().parent
R=H/'results'
if not __debug__:raise RuntimeError('Disable Python optimization')
def check(x,y,tol=1e-8):
    np.testing.assert_allclose(x,y,atol=tol,rtol=0)
def frame(x,y):
    pd.testing.assert_frame_equal(x,y,check_dtype=False,check_exact=False,atol=1e-8,rtol=1e-11)
def hashed():
    if (H/'MANIFEST.txt').exists():
        for line in (H/'MANIFEST.txt').read_text().splitlines():
            sha,path=line.split('  ',1)
            assert hashlib.sha256((H/path).read_bytes()).hexdigest()==sha,path
def bridge():
    w=pd.read_parquet(H/'bridge_weights.parquet')
    check(w.rule.mul(2).round()/2,w.daily,0)
    check((w.daily+w['rolling'])/2,w.blend,0)
    check(w.blend,pd.read_parquet(R/'paper_standard_0000_ledger.parquet').target,0)
    x=pd.read_parquet(H/'bridge_paths.parquet')
    check(x.public_student.dropna(),pd.read_parquet(H/'p_paths.parquet').P61)
    for row in pd.read_csv(H/'bridge.csv',dtype={'name':str}).itertuples():
        n=x[row.engine+'_'+row.name].dropna()
        check(a.measure(n),[getattr(row,c) for c in a.fields])
        check(100*((1+n.loc['2022']).prod()-1),row.y2022)
def costs():
    u=json.loads((H/'inputs.json').read_text())
    x=u['first'];p=x['open'];c=x['close']
    def fee(atr,vol):return .0005+.1*atr/p+min(.02,.05*(1e6/p)/vol)
    old=fee(x['high']-x['low'],x['volume'])
    altered=fee(1.2*x['high']-x['low'],x['volume']*.2)
    lag=fee(u['previous_atr'],u['previous_volume'])
    book=pd.read_parquet(R/'legacy_paths.parquet')
    for k,f in [('hold_original',old),('hold_repaired',lag)]:
        check(c/p-1-f,book[k].iloc[0])
        check((c/p-f)*u['last_close']/c,(1+book[k]).prod())
    print('Entry costs (bp), original / synthetic / lagged:',np.array([old,altered,lag])*10000)
def ledgers():
    t=pd.read_csv(R/'ledger_checks.csv',dtype={'tag':str})
    cnt=0
    for row in t.itertuples():
        f=R/f'{row.sample}_{row.cost}_{row.tag}'
        b=pd.read_parquet(str(f)+'_ledger.parquet')
        o=pd.read_csv(str(f)+'_fills.csv')
        ret=pd.read_parquet(R/f'{row.sample}_{row.cost}_net.parquet')[row.tag]
        assert len(o)==row.orders and b.index.equals(ret.index)
        cnt+=len(o)
        check(b.nav,1e6*(1+ret).cumprod(),1e-5)
        check(b.nav,1e6+(b.directional_net+b.basis_net+b.funding).cumsum(),1e-5)
        check(o.fee,o.qty*(.001*o.price+.0005*o.future),1e-7)
        check(o.fee.sum(),b.spot_fees.sum()+b.hedge_fees.sum(),1e-5)
    print('Ledger count and fill rows:',len(t),cnt)
def rerun():
    # Keep originals read only. Recompute all tables under a temporary path.
    import shutil
    with tempfile.TemporaryDirectory() as temp:
        d=Path(temp)
        for pattern in ['*_net.parquet','*_grid.csv']:
            for f in R.glob(pattern):shutil.copyfile(f,d/f.name)
        a.R=d
        with contextlib.redirect_stdout(io.StringIO()):a.analyze()
        for f in ['all','attribution','steps','tests','interaction','months']:
            read=lambda p:pd.read_csv(p/(f+'.csv'),dtype={'control':str,'tag':str,'origin':str,'before':str,'after':str})
            frame(read(d),read(R))
        a.R=R
    frame(detail(H),pd.read_csv(H/'monthly.csv'))
    frame(bands(H),pd.read_csv(H/'bands.csv',dtype={'vs':str,'target':str}))
    print('Metrics and paired tests:',len(pd.read_csv(R/'all.csv')),len(pd.read_csv(R/'tests.csv')))
if __name__=='__main__':
    hashed();bridge();costs();ledgers();rerun()
    print('PASS - arithmetic and ledger checks only. Source-market replay requires local archives.')

