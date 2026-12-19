"""Aggregate paired PPO results, evaluate identical spot exposures and audit training budgets."""
import json
import numpy as np
import pandas as pd
from revision_ppo import OUT, ARMS,SEEDS, gates
from revision_alpha import pnl,costs
from policy import load
from timeline import FIRST,net
from audit import interval
from pathlib import Path

def read_run(seed,fold):
    df=pd.read_csv(OUT/f'ppo_{seed}_{fold}.csv.gz',parse_dates=['utc'],dtype={'arm':str})
    assert set(df.arm)==set(ARMS) and df.seed.eq(seed).all() and df.fold.eq(fold).all()
    return df.set_index('utc')

def check(z,b):
    assert z.index.equals(b.index) and np.array_equal(z.truth,b.label)
    probs=z[['bull','bear','flat']].to_numpy()
    s=z[['u','d','s']].to_numpy()
    assert np.allclose(probs.sum(1),1) and np.all(probs>=0) and np.max(np.abs(s))<=1.00001
    assert np.allclose((probs*s).sum(1),z.soft,atol=1e-7)
    for k in ('hard','argmax','adjusted'):
        assert np.allclose(s[np.arange(len(s)),z[k]],z[k+'_score'])

def main():
    base=load().loc[FIRST:]
    logs=[]; perf=[]; diag=[]; matrix=[]; pairs=[]
    for seed in SEEDS:
        parts=[]
        for fold,b in base.groupby('fold'):
            f=read_run(seed,fold)
            for arm,z in f.groupby('arm'):
                check(z,b)
                path=Path('artifacts/revision')/f'{fold}_{seed}_{arm}'
                ll=list(path.glob('fold*.json'))
                assert len(ll)==15
                for file in ll:
                    obj=json.loads(file.read_text(encoding='utf8'))
                    h=obj['rollout_logs']
                    assert [x['rollout'] for x in h]==list(range(1,9))
                    logs.append([seed,fold,arm,obj['regime_id'],obj['seed'],obj['matched_regime_bars'],
                                 len(h),h[0]['policy_entropy'],h[-1]['policy_entropy'],h[-1]['value_loss']])
            parts.append(f)
        raw=pd.concat(parts)
        for arm,g in raw.groupby('arm'):
            for key,z in [('all',g),*g.groupby('fold')]:
                b=base.loc[z.index]
                for mode in ('soft','hard','adjusted','argmax'):
                    if mode=='soft':
                        alloc=z[['bull','bear','flat']].mean().to_numpy()
                        ba=np.nan
                    else:
                        m=np.zeros((3,3),int)
                        np.add.at(m,(z.truth,z[mode]),1)
                        alloc=m.sum(0)/len(z)
                        ba=np.diag(m/m.sum(1,keepdims=True)).mean()
                        matrix.append([seed,arm,key,mode,*m.flatten()])
                    diag.append([seed,arm,key,mode,len(z),z.ce.mean(),*alloc,ba,
                                 (z[['bull','bear','flat']].max(axis=1)>=.60).mean()])
                    w=(z['soft' if mode=='soft' else mode+'_score'].to_numpy()+1)/2
                    for name,c in costs(b).items():
                        perf.append(dict(seed=seed,arm=arm,fold=key,mode=mode,cost=name,**pnl(b,w,c)))
                    if key=='all' and mode=='soft':
                        pairs.append(pd.DataFrame(dict(ce=z.ce,seed=seed,arm=arm,
                            bp=1e4*net(z.index,b.r.to_numpy(),w,.0005))))
    for key,b in [('all',base),*base.groupby('fold')]:
        for w in [0,.5,1]:
            for name,c in costs(b).items():
                perf.append(dict(seed=0,arm='base',fold=key,mode=str(w),cost=name,**pnl(b,np.full(len(b),w),c)))
    for name,data,cols in [('training',logs,'seed fold arm regime expert n rollouts start_entropy end_entropy value_loss'),
          ('gates',diag,'seed arm fold mode n ce bull bear flat balanced pass60'),
          ('matrix',matrix,'seed arm fold mode n00 n01 n02 n10 n11 n12 n20 n21 n22')]:
        pd.DataFrame(data,columns=cols.split()).to_csv(OUT/(name+'.csv'),index=False)
    pd.DataFrame(perf).to_csv(OUT/'policies.csv',index=False)
    frame=pd.concat(pairs)
    rows=[]
    for metric in ('ce','bp'):
        x=frame.pivot_table(index='utc',columns='arm',values=metric)
        for name,diff in dict(news=x['10']-x['00'],attention=x['01']-x['00'],both=x['11']-x['00'],
                interaction=x['11']-x['10']-x['01']+x['00']).items():
            rows.append([metric,name,*interval(diff)])
    pd.DataFrame(rows,columns='metric effect avg lo hi'.split()).to_csv(OUT/'contrasts.csv',index=False)
    print(len(logs),'experts',len(perf),'policies')
if __name__=='__main__': main()
