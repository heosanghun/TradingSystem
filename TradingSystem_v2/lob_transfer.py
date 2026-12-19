"""Historical allocation distillation on true teacher rows, then frozen 2026 student inference."""
import numpy as np
import pandas as pd
import torch
from revision_student import train
from student import dataset,DEV,SEEDS
from lob_quotes import ROOT,DEST,OUT
from local_archives import CACHE
from timeline import H


def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    x,m = dataset()
    x,m = x[m.hourly],m[m.hourly]
    assert m.index.is_unique and (m.index+H==m.end).all()
    dates = pd.read_csv(OUT/'days.csv').day
    ext = np.concatenate([np.load(CACHE/(d+'.npy')) for d in dates])
    f = pd.read_csv(OUT/'windows.csv',parse_dates=['utc'])
    assert len(f)==len(ext)
    hourly = f.cut_ms%3600000==0
    ext = ext[hourly]
    f = f.loc[hourly,['utc','last_ms','cut_ms','split','r3600']].reset_index(drop=True)
    assert (f.last_ms<f.cut_ms).all() and f.utc.is_unique
    border = pd.Timestamp('2023-10-01',tz='UTC')
    tr = np.flatnonzero(m.index+2*H<border)
    va = np.flatnonzero(m.index>=border)
    te = np.arange(len(m),len(m)+len(f))
    assert m.index[tr].max()+2*H<m.index[va].min() and m.index[va].max()+2*H<f.utc.min()
    xx = torch.tensor(np.concatenate([x,ext]),device=DEV)
    # Only historical targets exist, test indices cannot access them.
    weights = torch.tensor(m.w.to_numpy(),dtype=torch.float32,device=DEV)
    yy = torch.tensor(np.where(m.r>.0005,2,np.where(m.r<-.0005,0,1)),device=DEV)
    rows = []
    for seed in SEEDS:
        for scalar in [True,False]:
            alloc,pred,ep = train(seed,xx,yy,weights,tr,va,te,scalar)
            rows.append(f.assign(seed=seed,arm='scalar' if scalar else 'dist',epoch=ep,
                allocation=alloc,pred=pred,train_hours=len(tr),val_hours=len(va)))
    a = pd.concat(rows)
    a.to_csv(DEST/'transfer_predictions.csv',index=False)
    z = a.dropna(subset=['r3600']).copy()
    z['correct'] = z.pred==np.where(z.r3600>.0005,2,np.where(z.r3600<-.0005,0,1))
    prior = int(torch.bincount(yy[tr]).argmax())
    z['prior_correct'] = prior==np.where(z.r3600>.0005,2,np.where(z.r3600<-.0005,0,1))
    s = z.groupby(['split','arm']).agg(hours=('utc','nunique'),acc=('correct','mean'),
                prior=('prior_correct','mean'),allocation=('allocation','mean'))
    s.to_csv(DEST/'transfer_scores.csv')
    # Same timestamp and availability required. Do not use returns to fabricate teacher allocations.
    target = ROOT/'data/teacher_2026.csv'
    expected = f[['utc','split']].copy()
    expected['teacher_weight'] = np.nan
    if target.is_file():
        w = pd.read_csv(target,parse_dates=['utc','available_at','trained_through'])
        assert w.utc.is_unique and (w.available_at<=w.utc).all() and (w.trained_through<w.utc).all()
        assert w.teacher_weight.between(0,1).all()
        expected['teacher_weight'] = expected.utc.map(w.set_index('utc').teacher_weight)
        a['teacher'] = a.utc.map(w.set_index('utc').teacher_weight)
        a['mae_pp'] = (a.teacher-a.allocation).abs()*100
        a.dropna(subset=['teacher']).groupby(['arm','split']).agg(
            n=('utc','nunique'),mae_pp=('mae_pp','mean')).to_csv(DEST/'transfer_mae.csv')
    expected.to_csv(DEST/'teacher_alignment.csv',index=False)
    print('train/validation/2026/paired',len(tr),len(va),len(f),expected.teacher_weight.notna().sum())
    print(s)


if __name__=='__main__':
    main()

