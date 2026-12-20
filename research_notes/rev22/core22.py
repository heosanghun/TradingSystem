"""Previously used BTC period only. Shared core for every incremental cross-asset arm."""
from archives22 import H,sha
import sys,itertools,json
sys.path.insert(0,str(H.parent/'rev21'))
import forward21 as lock
import run21 as old
from funded22 import replay22
import numpy as np,pandas as pd
R=H/'results'
MODES=['standard','stress']
BUDGET=960000.
def get(ix,u,s,mode,params,period,terminal=True,budget=BUDGET):
    n,beta,gamma,slow,*more=params
    w=u[mode+'_parent']
    p=pd.Series(u['spot'])
    def trend(l):return np.tanh(np.log(p/p.shift(l)).fillna(0).values/(.005*np.sqrt(l)))
    # Compress exposure during short rallies. Preserve slow positive momentum.
    base=1+beta*np.sign(w-.5)-gamma*trend(n)+slow*trend(168)
    if more:
        horizon,coef=more[:2]
        base=base+coef*trend(horizon)
    if len(more)==3:base=base*more[2]
    score=s.kd-s.kd.shift(1).rolling(720,min_periods=24).mean().fillna(0)
    size=base*(1+.10*np.tanh(score.to_numpy()/.15))
    ind=np.maximum.accumulate(np.where((ix.hour==23)|((w>0)&(np.r_[0,w[:-1]]<=0)),np.arange(len(w)),0))
    target=(w*size[ind]).clip(0,.90)
    if terminal and period=='paper':target[-4:]=0.
    v=dict(u);v[mode+'_parent']=target
    z=replay22(budget,ix,v,None,mode,terminal=terminal,exit_hours=24 if period in ('check','future') else old.e.last_hours(period))
    np.testing.assert_allclose(z['balances'][:,3],budget*(1+z['net']).cumprod(),rtol=0,atol=1e-5)
    return z
def grid(extra=False):
    if (H/'seal.json').exists():raise RuntimeError('sealed')
    R.mkdir(exist_ok=True)
    lock.verify()
    ix,u=old.e.load_data('paper');s=old.signals(ix,u);rows=[];curves={}
    spec=itertools.product([48,72,96,120],[.15,.22],[.25,.36],[0.,.12])
    if extra:spec=itertools.product([72,96],[.18,.24],[.28],[0.],[24,336,720,1440],[-.12,.12])
    tag='trend' if extra else 'core'
    if 'budget' in sys.argv:
        spec=itertools.product([72],[.18,.24],[.28],[0.],[336,720],[-.12],[1.04,1.08,1.12,1.16])
        extra=True;tag='budget'
    for j,params in enumerate(spec):
        for mode in MODES:
            a=get(ix,u,s,mode,params,'paper')
            m=old.metrics(a['net']);rows.append([j,*params,mode,*m])
            curves[str(j)+'_'+mode]=a['net']
        print(j,params,np.round(rows[-2][-7:-2],3),np.round(m[:5],3),flush=True)
        pd.DataFrame(rows,columns=('id n beta gamma slow '+('horizon coef factor ' if tag=='budget' else 'horizon coef ' if extra else '')+'mode cum cagr sharpe sortino mdd ex5 ex90').split()).to_csv(R/(tag+'_candidates.csv'),index=False)
    np.savez_compressed(R/(tag+'_curves.npz'),**curves)
if __name__=='__main__':grid('extra' in sys.argv)

