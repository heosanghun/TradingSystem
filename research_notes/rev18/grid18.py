"""Frozen historical factorial diagnostic. Run with project Python -B. Local inputs only."""
import sys,json,hashlib,itertools,math
from pathlib import Path
import numpy as np,pandas as pd
H=Path(__file__).resolve().parent; R=H/'results';R.mkdir(exist_ok=True)
D=H.parent
sys.path.insert(0,str(D/'rev17'))
import engine17 as e
import prepare14 as src
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check():
    if not __debug__:raise RuntimeError("Assertions required")
    assert digest(H/'design.json')==(H/'design.sha256').read_text().strip().lower()
    e.verify17()
    for p,h in json.loads((D/'rev17/lock17.json').read_text()).items():assert e.sha(D/'rev17'/p)==h,p
def inputs(name):
    ix,u=e.load_data(name)
    _,_,prices=src.get_data()
    if name in ('check','extra'):
        folder=D/'rev7/market' if name=='check' else D/'rev14/results'
        x=[]
        for month in ix.strftime('%Y-%m').unique():
            with np.load(folder/f'{month}.npz') as a:x.append(a['windows'])
        score=src.scores(np.concatenate(x),ix)
    else:score=pd.read_parquet(D/'rev8/results/scores.parquet').loc[ix].copy()
    clock=ix.as_unit(prices.index.unit)
    score.index=score.index.as_unit(clock.unit)
    assert score.index.equals(clock)
    targets=[]
    for a in range(3):
        p=score.copy()
        if a!=1:
            for k,j in itertools.product([2,3],range(3)):p[f'S{k}_s{j}']=0. if a==0 else p[f'S0_s{j}']
        w=src.goal(prices.loc[:clock[-1]],clock,p).values.copy()
        if name=='extra':w[-25:]=0
        if a==1:np.testing.assert_allclose(w,u['archived'],rtol=0,atol=1e-11)
        targets.append(w)
    keys=pd.read_csv(src.RES12/'folds.csv')
    pos=pd.to_datetime(keys.start,utc=True).searchsorted(ix,side='right')-1
    assert pos.min()>=0
    return ix,u,targets,keys.key.values[pos]
def run(name):
    ix,u,targets,keys=inputs(name)
    prior=json.loads((src.RES12/'past_rate.json').read_text())
    for mode in ['standard','stress']:
        archived=pd.read_parquet(e.R17/name/(mode+'_net.parquet'))
        assert archived.index.equals(ix)
        panel={};rows=[]
        def add(tag,z):
            b=e.account(ix,u,z)
            o=z['orders']
            a=e.metric(z['net'])
            np.testing.assert_allclose(b.nav,1e6*np.cumprod(1+z['net']),atol=1e-6,rtol=0)
            assert b.nav.min()>0 and b.cash.min()>-1e-6
            if tag in {'1111','1101','1121','1110'}:
                base={'1111':'kd','1101':'no_kd','1121':'hard','1110':'direction'}[tag]
                np.testing.assert_allclose(z['net'],archived[base],rtol=0,atol=1e-12)
            panel[tag]=z['net']
            rows.append(dict(sample=name,cost=mode,tag=tag,**a,fees=o.fee.sum(),impact=o.slippage.sum(),
                funding=b.funding.sum(),direction=b.directional_net.sum(),basis=b.basis_net.sum(),fills=len(o),
                directional_hours=int((b.btc*u['spot']>=10).sum()),hedged_hours=int((b.pair>0).sum())))
            if tag in ('0000','1111','2121','1101'):
                b.to_parquet(R/f'{name}_{mode}_{tag}_ledger.parquet')
                o.to_csv(R/f'{name}_{mode}_{tag}_fills.csv',index=False)
        for a,b in itertools.product([1,0,2],[1,0]):
            pack=dict(u,archived=targets[a],keys=keys)
            parent=src.run12(ix,pack,'hard' if b else 'archive',True,mode,prior=prior,netting=True,exit_hours=e.last_hours(name))
            if (a,b)==(1,1):
                np.testing.assert_allclose(parent['target'],u[mode+'_parent'],rtol=0,atol=1e-10)
                np.testing.assert_allclose(parent['net'],u[mode+'_net'],rtol=0,atol=1e-10)
            pack[mode+'_parent']=parent['target'];pack[mode+'_net']=parent['net']
            for c in [0,1,2]:
                s=e.signal(ix,pack,name,mode,'kd' if c==1 else 'hard') if c else None
                for d in [0,1]:
                    tag=f'{a}{b}{c}{d}'
                    z=e.replay17(ix,pack,None,mode,source=s,sleeve='early' if d else 'none',exit_hours=24 if name=='check' else e.last_hours(name))
                    add(tag,z)
            print(name,mode,a,b,len(rows),flush=True)
        assert len(panel)==36
        pd.DataFrame(panel,index=ix).to_parquet(R/f'{name}_{mode}_net.parquet')
        pd.DataFrame(rows).to_csv(R/f'{name}_{mode}_grid.csv',index=False)
if __name__=='__main__':
    check()
    for sample in sys.argv[1:] or ['paper','check','extra']: run(sample)
    print('GRID OK')
