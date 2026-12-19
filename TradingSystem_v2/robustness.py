"""Sensitivity of teacher to the revised gate, drift costs and dependent observations."""
import numpy as np
import pandas as pd
from timeline import groups,metrics,FIRST
from policy import load,target
from revision_alpha import OUT,banded,costs,pnl
from audit import interval

def drift_net(idx,r,w,c):
    first,last=groups(idx)
    gross=w*r
    after=w*(1+r)/(1+gross)
    prev=np.r_[0.,after[:-1]]
    prev[first]=0
    return gross-c*(abs(w-prev)+last*abs(w)*(1+r))

def main():
    z=load().loc[FIRST:].copy()
    a=pd.read_csv(OUT/'alpha.csv',index_col='utc',parse_dates=True)
    assert a.index.equals(z.index)
    z['new_alpha']=a.selected/1e4
    z['new_risk']=z.XGB_graph_risk
    rows=[]
    for seed in (7,42,97):
        p=pd.concat([pd.read_csv(f,index_col='utc',parse_dates=True,dtype={'arm':str}) for f in sorted(OUT.glob(f'ppo_{seed}_*.csv.gz'))])
        p=p.loc[p.arm=='11']
        assert z.index.equals(p.index)
        for signal in ['hard_score','adjusted_score','soft']:
            z['signal']=p[signal]
            for kind in ['XGB_graph','new']:
                for width in (0,5):
                    w=banded(z.index,target(z,kind,'signal').to_numpy(),width/100)
                    for name,c in costs(z).items():
                        dr=metrics(drift_net(z.index,z.r.to_numpy(),w,c))
                        rows.append(dict(seed=seed,signal=signal,kind=kind,band=width,cost=name,drift=dr['pnl_pct'],**pnl(z,w,c)))
    pd.DataFrame(rows).to_csv(OUT/'integrated.csv',index=False)
    rows=[]
    for name,w in pd.read_csv(OUT/'weights.csv',index_col='utc').items():
        for mode,c in costs(z).items():
            dr=metrics(drift_net(z.index,z.r.to_numpy(),w.to_numpy(),c))
            rows.append(dict(model=name,cost=mode,**dr))
    pd.DataFrame(rows).to_csv(OUT/'drift.csv',index=False)
    rows=[]
    for name,x in dict(alpha_mean=abs(a.selected-a.actual)-abs(a['mean']-a.actual),
                       alpha_zero=abs(a.selected-a.actual)-abs(a.actual),
                       risk_mean=1e4*(abs(z.XGB_graph_risk-z.loss)-abs(z.Mean_risk-z.loss)),
                       risk_raw=1e4*(abs(z.XGB_graph_risk-z.loss)-abs(z.XGB_raw_risk-z.loss))).items():
        for length in (1,7,28):
            v=x.copy()
            v.index=v.index.floor(f'{length}D')
            rows.append([name,length,*interval(v)])
    pd.DataFrame(rows,columns='test days avg lo hi'.split()).to_csv(OUT/'blocks.csv',index=False)

if __name__=='__main__':main()
