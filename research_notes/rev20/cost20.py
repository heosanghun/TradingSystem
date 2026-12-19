"""Reconstruct exactly the signed incremental gross P&L and costs of 4 actions vs hold."""
import sys
from pathlib import Path
import numpy as np,pandas as pd
H=Path(__file__).resolve().parent;D=H.parent;R=H/'results';R.mkdir(exist_ok=True)
sys.path.insert(0,str(D/'rev19'))
import offline
sys.path.insert(0,str(D/'rev14'))
import engine14 as e
from labels14 import observed
def branch(u,b,i,act,mode):
    lag,rate,impact=(1,.05,.0003) if mode=='standard' else (5,.025,.0006)
    cash,lots,pair,nav=b[i];lots=round(lots*1e5)
    assert not pair
    avg=0.;on=True;logs=[];sold=False
    for h in range(25):
        j=i+h+1;px=u['spot'][j-1];w=u[mode+'_parent'][j-1]
        val=cash+lots*1e-5*px;weight=lots*1e-5*px/val;band=.05
        if w<=0 or lots*1e-5*px<10:on=False
        if on and act and e.DELAY[act]<=h<24:
            if h==e.DELAY[act]:
                cap=min(weight,w)*(1-e.SIZE[act]);band=e.threshold(weight,cap)
            w=min(w*(1-e.SIZE[act]),cap)
        before=lots
        lots,avg,cash=e.spot_step(j,u['tape'],w,val,px,lots,avg,cash,lag,rate,impact,logs,band)
        if on and h==e.DELAY[act] and lots<before:sold=True
    fee=sum(a[7] for a in logs)/nav*1e4
    slip=sum(a[8] for a in logs)/nav*1e4
    return np.array([(cash+lots*1e-5*u['spot'][j]-nav)/nav*1e4+fee+slip,fee,slip]),sold
def build():
    ix,u=e.load_data('paper')
    with np.load(D/'rev15/results/target.npz') as f:X,L,V=[f[k] for k in ('x','loc','branches')]
    assert (np.diff(L)>0).all() and np.isfinite(X).all()
    A=np.zeros((*V.shape[:3],3))
    for m,mode in enumerate(['standard','stress']):
        z=e.replay(ix,u,None,mode);np.testing.assert_array_equal(z['net'],u[mode+'_net'])
        for r,i in enumerate(L):
            if m==0:np.testing.assert_array_equal(X[r],observed(u,i,np.r_[u['obs'][i],z['states'][i]]))
            if z['states'][i,0]==0:continue
            hold,_=branch(u,z['balances'],i,0,mode)
            for a in range(1,5):
                v,ok=branch(u,z['balances'],i,a,mode);A[m,r,a-1]=v-hold
                assert ok==V[m,r,a-1,2]
        print(mode,len(L))
    delta=A[...,0]-A[...,1]-A[...,2]
    np.testing.assert_allclose(delta,V[...,0],rtol=0,atol=1e-7)
    np.savez_compressed(R/'labels.npz',X=X,hour=L,A=A,valid=V[...,2].min(axis=0),clock=ix.as_unit('ns').asi8)
    print('cost decomposition max error',abs(delta-V[...,0]).max())
if __name__=='__main__':build()

