"""Hour-aligned, raw allocation student. Keep the base checkpoints unchanged."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from student import dataset,Student,DEV,SEEDS
from timeline import folds,H
from audit import interval
from pathlib import Path

OUT=Path('results/revision')

def train(seed,x,y,w,tr,va,te,scalar):
    torch.manual_seed(seed)
    model=Student(split=True)
    if scalar:
        model.policy_head=nn.Linear(32,1)
    model=model.to(DEV)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    anchor=x.new_tensor([0.,.5,1.])
    def forward(idx):
        logits,_,p=model(x[idx])
        if scalar:
            alloc=p.sigmoid().flatten()
            loss=(alloc-w[idx]).abs().mean()
        else:
            alloc=p.softmax(1)@anchor
            q=(-(w[idx,None]-anchor)**2/.25).softmax(1)
            loss=F.kl_div(p.log_softmax(1),q,reduction="batchmean")
        return logits,alloc,loss
    best=float('inf')
    for ep in range(8):
        model.train()
        for j in torch.as_tensor(tr,device=DEV)[torch.randperm(len(tr),device=DEV)].split(48):
            logits,_,loss=forward(j)
            obj=.5*F.cross_entropy(logits,y[j])+.5*loss
            opt.zero_grad()
            obj.backward()
            nn.utils.clip_grad_norm_(model.parameters(),.5)
            opt.step()
        model.eval()
        with torch.no_grad():
            _,a,_=forward(va)
            score=(a-w[va]).abs().mean().item()
            if score<best:
                best=score
                chosen=ep+1
                params={k:v.clone() for k,v in model.state_dict().items()}
    model.load_state_dict(params)
    with torch.no_grad():
        # Inference must work without a teacher allocation for the test period.
        logits,_,p=model(x[te])
        a=p.sigmoid().flatten() if scalar else p.softmax(1)@anchor
        return a.cpu().numpy(),logits.argmax(1).cpu().numpy(),chosen

def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    X,m=dataset()
    x=torch.tensor(X[m.hourly],device=DEV)
    m=m[m.hourly]
    assert m.index.is_unique and (m.end==m.index+H).all()
    w=torch.tensor(m.w.to_numpy(),device=DEV,dtype=torch.float32)
    y=torch.tensor(np.where(m.r>.0005,2,np.where(m.r<-.0005,0,1)),device=DEV)
    out=[]
    for a,tr,va,te in folds(m.index,np.ones(len(m),bool)):
        assert m.index[tr].max()+2*H<m.index[va].min() and m.index[va].max()+2*H<m.index[te].min()
        for seed in SEEDS:
            for scalar in (False,True):
                alloc,pred,ep=train(seed,x,y,w,tr,va,te,scalar)
                out.append(pd.DataFrame(dict(utc=m.index[te],fold=a.strftime('%Y%m'),seed=seed,
                        arm='scalar' if scalar else 'dist',epoch=ep,w=alloc,teacher=m.w.to_numpy()[te],
                        correct=pred==y[te].cpu().numpy(),median=m.w.iloc[tr].median(),n_train=len(tr))))
    new=pd.concat(out)
    new['distance']=abs(new.w-new.teacher)
    new.to_csv(OUT/'hourly_students.csv',index=False)
    base=pd.read_csv('results/student_predictions.csv',parse_dates=['utc'])
    allp=pd.concat([base,new])
    c=pd.read_csv('results/student_constant.csv',parse_dates=['utc']).set_index('utc')
    assert np.allclose(new['median'],c.allocation.loc[new.utc])
    stats=[]
    for arm,group in allp.groupby('arm'):
        s=group.groupby('utc')[['distance','correct']].mean()
        assert s.index.equals(c.index) and group.groupby('utc').size().eq(3).all()
        stats.append([arm,len(s),s.correct.mean(),s.distance.mean(),*interval(s.distance-c.distance)])
    df=pd.DataFrame(stats,columns='arm n accuracy mae delta lo hi'.split())
    df.to_csv(OUT/'students.csv',index=False)
    print(df,c.mean())

if __name__=='__main__': main()
