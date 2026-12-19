"""Chapter V. Sparse actual L2 snapshots. No interpolation across unobserved days."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from policy import load,target
from timeline import H,FIRST,folds

SEEDS=(7,42,97)
ARMS={"task":(1.,0.,0.),"policy":(.5,.5,0.),"full":(.4,.4,.2),
      "higher":(.3,.3,.4),"2d":(.4,.4,.2),"split":(.4,.4,.2)}
DEV="cuda" if torch.cuda.is_available() else "cpu"


class Student(nn.Module):
    def __init__(self,two=False,split=False):
        super().__init__()
        self.two=two
        if two:
            self.body=nn.Sequential(nn.Conv2d(1,16,(5,3),padding=(2,1),stride=(2,2)),nn.GELU(),
                            nn.Conv2d(16,32,(3,3),padding=1,stride=(2,2)),nn.GELU(),nn.AdaptiveAvgPool2d(1))
        else:
            self.body=nn.Sequential(nn.Conv1d(40,32,5,padding=2),nn.GELU(),
                            nn.Conv1d(32,32,3,padding=1),nn.GELU(),nn.AdaptiveAvgPool1d(1))
        self.head=nn.Linear(32,3)
        self.aux=nn.Linear(32,4)
        self.policy_head=nn.Linear(32,3) if split else None

    def forward(self,x):
        h=self.body(x.transpose(1,2).unsqueeze(1) if self.two else x).flatten(1)
        logits=self.head(h)
        return logits,self.aux(h),self.policy_head(h) if self.policy_head is not None else logits


def dataset():
    records=[np.load(f"artifacts/{d}.npz") for d in pd.read_csv("results/lob_days.csv").day]
    t=pd.to_datetime(np.concatenate([r["t"] for r in records]),unit="us",utc=True)
    idx=t.ceil("h")-H
    if not (t.is_monotonic_increasing and t.is_unique): raise ValueError("L2 chronology")
    X=np.concatenate([r["X"] for r in records])
    z=load()
    keep=idx.isin(z.index)
    meta=z.loc[idx[keep]].copy()
    meta["end"]=t[keep]
    meta["hourly"]=(meta.end==meta.index+H)
    meta["w"]=target(meta)
    return X[keep],meta


def fit(arm,seed,pack,train,val,test):
    torch.manual_seed(seed)
    model=Student(arm=="2d",arm=="split").to(DEV)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    x,y,teacher,raw=pack
    mu=raw[train].mean(0); sd=raw[train].std(0).clamp_min(.00001)
    aux=(raw-mu)/sd
    a,b,c=ARMS[arm]
    best=float("inf")
    for epoch in range(8):
        model.train()
        for i in train[torch.randperm(len(train),device=DEV)].split(192):
            logits,recon,policy=model(x[i])
            loss=(a*F.cross_entropy(logits,y[i])+b*F.kl_div(F.log_softmax(policy,1),teacher[i],reduction="batchmean")
                  +c*F.smooth_l1_loss(recon,aux[i]))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),.5)
            opt.step()
        with torch.no_grad():
            model.eval()
            val_loss=F.cross_entropy(model(x[val])[0],y[val]).item()
            if val_loss<best:
                best=val_loss
                chosen=epoch+1
                state={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state)
    with torch.no_grad():
        logits,_,policy=model(x[test])
        return (F.cross_entropy(logits,y[test],reduction="none").cpu().numpy(),
                logits.softmax(1).cpu().numpy(),policy.softmax(1).cpu().numpy(),chosen,state)


def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    X,z=dataset()
    horizon=z.r.to_numpy()
    # Class 2 = up, 1 = within +/-5bp, 0 = down. Output maps to cash, half, full spot.
    labels=np.where(horizon>.0005,2,np.where(horizon<-.0005,0,1))
    tensors=lambda x: torch.tensor(x,device=DEV)
    alloc=tensors(np.array([0.,.5,1.],dtype="float32"))
    q=tensors(z.w.to_numpy("float32"))[:,None]
    teacher=F.softmax(-(q-alloc)**2/(2*.25**2*2),dim=1)
    raw=z[["XGB_graph_alpha","XGB_graph_risk","r1","hg_mean"]].to_numpy("float32")
    pack=tensors(X),tensors(labels),teacher,tensors(raw)
    out=[]; boundaries=[]
    for date,tr,va,te in folds(z.index,np.ones(len(z),bool)):
        va=va[z.hourly.to_numpy()[va]]
        te=te[z.hourly.to_numpy()[te]]
        assert z.index[tr].max()+2*H<z.index[va].min() and z.index[va].max()+2*H<z.index[te].min()
        key=date.strftime("%Y%m")
        boundaries.append([key,len(tr),z.index[tr].nunique(),len(va),len(te)])
        for seed in SEEDS:
            for arm in ARMS:
                ce,p,action,ep,state=fit(arm,seed,pack,tensors(tr),tensors(va),tensors(te))
                if arm in ("full","split") and seed==42:
                    torch.save(state,f"artifacts/{key}_{arm}_student.pt")
                out.append(pd.DataFrame(dict(utc=z.index[te],fold=key,arm=arm,seed=seed,epoch=ep,ce=ce,
                              label=labels[te],pred=p.argmax(1),p0=p[:,0],p1=p[:,1],p2=p[:,2],
                              w=action[:,2]+.5*action[:,1],teacher=z.w.to_numpy()[te],r=horizon[te])))
        print(boundaries[-1],flush=True)
    pd.DataFrame(boundaries,columns=["fold","train_windows","train_hours","val","test"]).to_csv("results/student_folds.csv",index=False)
    pred=pd.concat(out,ignore_index=True)
    pred["correct"]=pred.label.eq(pred.pred)
    pred["distance"]=abs(pred.teacher-pred.w)
    pred.to_csv("results/student_predictions.csv",index=False)
    group=pred.groupby(["arm","seed"]).agg(n=("utc","size"),ce=("ce","mean"),accuracy=("correct","mean"),
                                           teacher_mae=("distance","mean"))
    group.to_csv("results/student_scores.csv")
    print(group.groupby(level=0).mean())


if __name__=="__main__": main()
