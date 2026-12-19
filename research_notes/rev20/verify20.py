"""Offline re-audit. Requires numpy, pandas and pyarrow only."""
import math,tempfile,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
import stats20
H=Path(__file__).resolve().parent;R=H/'results'
def clusters(s,m,f):
    nav=[]
    for arm in ['kd','direct']:
        k=m+'_'+arm
        b=pd.read_parquet(R/s/(k+'_ledger.parquet'))
        t=pd.read_csv(R/s/(k+'_fills.csv'))
        assert b.index.equals(f.index)
        np.testing.assert_allclose(b.nav,1e6*(1+f[k]).cumprod(),rtol=0,atol=1e-5)
        np.testing.assert_allclose(b.nav,1e6+(b.directional_net+b.basis_net+b.funding).cumsum(),rtol=0,atol=1e-5)
        np.testing.assert_allclose(t.fee,t.qty*(t.price*.001+t.future*.0005),rtol=0,atol=1e-7)
        assert (pd.to_datetime(t.signal_cutoff,utc=True)<pd.to_datetime(t.settled_at,utc=True)).all()
        assert (t.minute>=(1 if m=='standard' else 5)).all()
        nav.append(b)
    active=np.logical_or.reduce([(b.target>0)|(b.btc>=.0001) for b in nav])
    indices=np.flatnonzero(active)
    if len(indices)==0:return []
    rows=[]
    for group in np.split(indices,np.flatnonzero(np.diff(indices)>169)+1):
        start=group[0];end=min(len(f),group[-1]+2)
        amt=[]
        for b in nav:
            denom=b.nav.iloc[start-1] if start else 1e6
            amt.append(100*b.directional_net.iloc[start:end].sum()/denom)
        rows.append([s,m,str(f.index[start]),str(f.index[end-1]),*amt,amt[0]-amt[1]])
    return rows
def measure():
    allrows=[];ss=[];panels={}
    for s in stats20.cfg['historical']:
        f=pd.read_parquet(R/s/'net.parquet');panels[s]=f
        for m in stats20.cfg['modes']:
            x=clusters(s,m,f);allrows+=x
            vals=np.array([y[-1] for y in x]);wins=sum(vals>1e-8);loss=sum(vals< -1e-8)
            n=int(wins+loss)
            p=min(1,2*sum(math.comb(n,k) for k in range(int(min(wins,loss))+1))/2**n) if n else np.nan
            ss.append([s,m,len(x),wins,loss,p])
    a=pd.DataFrame(allrows,columns='sample mode start end kd_direction_pct direct_direction_pct gap'.split())
    b=pd.DataFrame(ss,columns='sample mode groups wins losses sign_p'.split())
    return panels,a,b
def run():
    if not __debug__:raise RuntimeError('Enable assertions')
    if (H/'MANIFEST.txt').exists():
        for line in (H/'MANIFEST.txt').read_text(encoding='utf-8').splitlines():
            digest,name=line.split('  ',1)
            assert hashlib.sha256((H/name).read_bytes()).hexdigest()==digest,name
    for key in ['teachers','training']:
        t=pd.read_csv(R/(key+'.csv'))
        assert (pd.to_datetime(t.last_label,utc=True)<pd.to_datetime(t.cutoff,utc=True)).all()
    with np.load(R/'labels.npz') as l,np.load(R/'teacher_predictions.npz') as t:
        a=l['A'];v=l['valid']
        c=np.where(v,a[...,1:].sum(-1).mean(axis=0),0)
        g=np.where(v,a[...,0].mean(axis=0).clip(-100,100),-20)
        np.testing.assert_allclose(t['cost'][:,1:],c);np.testing.assert_allclose(t['net'][:,1:],g-c)
    panels,a,b=measure()
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        stats20.save(d,panels)
        for key in ('metrics','tests','factors'):
            pd.testing.assert_frame_equal(pd.read_csv(R/(key+'.csv')),pd.read_csv(d/(key+'.csv')),rtol=1e-9,atol=1e-9)
        for key,o in [('groups',a),('paired',b)]:
            pd.testing.assert_frame_equal(pd.read_csv(R/(key+'.csv')),o,check_dtype=False,rtol=1e-9,atol=1e-9)
        assert json.loads((d/'verdict.json').read_text())==json.loads((R/'verdict.json').read_text())
    print('PASS: stored path metrics, tests, fees, risk attribution, training dates and grouped returns')
if __name__=='__main__':run()

