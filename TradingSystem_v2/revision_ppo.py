"""Run one paired seed. No action or return of future rows enters the gate."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from study1 import train_arm, DEV, causal_pool, DynamicRegimeEnsemble, XGBoostRegimeClassifier, ACTION_WEIGHTS
from timeline import btc, targets, folds, H

ARMS = ('00','10','01','11')
SEEDS = (7,42,97)
OUT = Path('results/revision')

def gates(probs, prior):
    if np.any(prior <= 0):
        raise ValueError('missing training class')
    return dict(hard=XGBoostRegimeClassifier.apply_hysteresis_gate(probs, threshold=.60,initial_regime=2,confirm_bars=1),
                argmax=probs.argmax(1), adjusted=(probs/prior).argmax(1))

def run(seed):
    assert seed in SEEDS
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    OUT.mkdir(exist_ok=True)
    d=btc()
    r=targets(d)
    valid=r.notna() & np.isfinite(pd.read_parquet("artifacts/inputs.parquet")).all(axis=1)
    inputs=[torch.from_numpy(np.load("artifacts/"+s+".npy",mmap_mode="c")).to(DEV)
            for s in ("chart","tech","news")]
    for i,(a,tr,va,te) in enumerate(folds(d.index,valid),2):
        key=a.strftime("%Y%m")
        band=np.quantile(np.abs(r.iloc[tr]),.4)
        labels=np.where(r>band,0,np.where(r< -band,1,2)).astype("int64")
        prior=np.bincount(labels[tr],minlength=3)/len(tr)
        reg=labels[tr].copy()
        reg[1:][(d.index[tr][1:]-d.index[tr][:-1])!=H]=-1
        if min((reg==k).sum() for k in range(3))<32: raise ValueError(key)
        rows=[]
        for arm in ARMS:
            tag=f'{key}_{seed}_{arm}'
            root=Path('artifacts/revision')/tag
            root.mkdir(parents=True,exist_ok=True)
            ce,correct,x,y,best=train_arm(inputs,labels,tr,va,te,arm,seed+i)
            clf=XGBoostRegimeClassifier(n_estimators=100,max_depth=3,balance_classes=False).fit(x,labels[tr])
            probs=clf.predict_proba(y)
            pool=DynamicRegimeEnsemble(128,5,base_seed=seed+1000*i,
                ppo_kwargs=dict(device=torch.device('cpu'),ppo_epochs=2,respect_segment_boundaries=True))
            pool.train_all_pools(x,reg,r.to_numpy()[tr],np.full(len(tr),.0005),total_rollouts=8,
                                 log_dir=root,fold_id=i)
            torch.save({'fusion':best[2],'actors':{f"{k}_{j}":e.actor.state_dict()
                       for k,g in pool.pools.items() for j,e in enumerate(g)}},root/'models.pt')
            clf.model.save_model(root/'gate.json')
            signals=causal_pool(pool,y,None,r.to_numpy()[te],d.index[te])@ACTION_WEIGHTS
            z=pd.DataFrame(dict(fold=key,seed=seed,arm=arm,truth=labels[te],ce=ce,epoch=best[1],
                                val_ce=best[0],soft=(signals*probs).sum(1)),index=d.index[te])
            z[['bull','bear','flat']]=probs
            z[['u','d','s']]=signals
            for name,g in gates(probs,prior).items():
                z[name]=g
                z[name+'_score']=signals[np.arange(len(te)),g]
            rows.append(z)
            print(tag,flush=True)
        pd.concat(rows).to_csv(OUT/f'ppo_{seed}_{key}.csv.gz',index_label='utc',
                               compression={'method':'gzip','mtime':0},float_format='%.10g')

if __name__=='__main__':
    run(int(sys.argv[1]))
