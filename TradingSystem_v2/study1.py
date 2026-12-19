"""Chapter III: factorial encoder experiment and full-arm regime PPO path."""
import copy
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from prior.encoders import CBAMBlock
from prior.regime_classifier import XGBoostRegimeClassifier
from prior.ensemble import DynamicRegimeEnsemble
from prior.ppo_expert import ACTION_WEIGHTS
from timeline import btc,folds,FIRST,H,targets

DEV="cuda" if torch.cuda.is_available() else "cpu"
SEED=42
ROLLOUTS=int(os.getenv("V2_ROLLOUTS","2"))


class Fusion(nn.Module):
    """Price/volume query. No-news uses visual and technical tokens, no learned news placeholder."""
    def __init__(self,news,attention):
        super().__init__()
        self.news=news; self.attention=attention
        self.cbam=CBAMBlock()
        def projection(n):
            return nn.Sequential(nn.Linear(n,64),nn.GELU(),nn.LayerNorm(64))
        self.image=projection(512)
        self.tech=projection(16)
        self.text=projection(768)
        self.attn=nn.MultiheadAttention(64,4,batch_first=True)
        self.classifier=nn.Linear(128,3)

    def forward(self,images,tech,news):
        v=self.image(self.cbam(images.float()).mean((2,3)))
        q=self.tech(tech)
        tokens=[q,v]
        if self.news: tokens.append(self.text(news))
        kv=torch.stack(tokens,dim=1)
        pooled=self.attn(q[:,None],kv,kv,need_weights=False)[0][:,0] if self.attention else kv.mean(1)
        state=torch.cat([q,pooled],1)
        return self.classifier(state),state


def train_arm(inputs,labels,tr,va,te,arm,seed):
    torch.manual_seed(seed)
    model=Fusion(*map(int,arm)).to(DEV)
    opt=torch.optim.AdamW(model.parameters(),lr=.0005)
    truth=torch.tensor(labels,device=DEV)
    def call(idx):
        return model(*(a[idx] for a in inputs))
    best=None
    for epoch in range(4):
        model.train()
        indices=torch.tensor(tr,device=DEV)[torch.randperm(len(tr),device=DEV)]
        for batch in indices.split(256):
            opt.zero_grad()
            loss=F.cross_entropy(call(batch)[0],truth[batch])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            score=F.cross_entropy(call(va)[0],truth[va]).item()
        if best is None or score<best[0]:
            best=(score,epoch+1,copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    with torch.no_grad():
        logits,state=call(te)
        ce=F.cross_entropy(logits,truth[te],reduction="none").cpu().numpy()
        correct=(logits.argmax(1)==truth[te]).cpu().numpy()
        train_state=torch.cat([call(i)[1] for i in np.array_split(tr,8)]).cpu().numpy()
    return ce,correct,train_state,state.cpu().numpy(),best


def causal_pool(pool,states,regimes,r,index):
    # Counterfactual expert performance is available only after the outcome is observed.
    # At row i we deliberately exclude both i and i-1.
    combined=np.zeros((len(r),3,5))
    for reg,experts in pool.pools.items():
        prob=np.stack([e.predict_probs(states) for e in experts],axis=1)
        w=ACTION_WEIGHTS[prob.argmax(2)]
        profit=w*r[:,None]-.0005*np.abs(np.diff(w,axis=0,prepend=0.))
        hist=pd.DataFrame(profit).shift(2).rolling(720,min_periods=24)
        sr=(hist.mean()/hist.std().replace(0,np.nan)*np.sqrt(8760)).fillna(0).to_numpy()
        weights=np.stack([pool.compute_boltzmann_weights(z,10.) for z in sr])
        combined[:,reg]=(weights[:,:,None]*prob).sum(1)
    return combined


def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    d=btc()
    r=targets(d)
    feats=pd.read_parquet("artifacts/inputs.parquet")
    valid=r.notna() & np.isfinite(feats).all(axis=1)
    inputs=[torch.from_numpy(np.load("artifacts/"+s+".npy",mmap_mode="c")).to(DEV)
            for s in ["chart","tech","news"]]
    out=[]; rows=[]
    for fold,(a,tr,va,te) in enumerate(folds(d.index,valid,burn=True)):
        key=a.strftime("%Y%m")
        # Future one-hour realized direction, with a training-only absolute-return threshold.
        band=np.quantile(np.abs(r.iloc[tr]),.4)
        labels=np.where(r>band,0,np.where(r< -band,1,2)).astype("int64")
        z=pd.DataFrame({"fold":key,"label":labels[te]},index=d.index[te])
        for arm in ("00","10","01","11"):
            ce,correct,x,y,best=train_arm(inputs,labels,tr,va,te,arm,SEED+fold)
            z["ce_"+arm]=ce;z["acc_"+arm]=correct.astype(int)
            rows.append([key,arm,len(te),band,best[1],best[0],ce.mean(),correct.mean()])
        torch.save(best[2],f"artifacts/{key}_fusion.pt")
        clf=XGBoostRegimeClassifier(n_estimators=100,max_depth=3,balance_classes=False).fit(x,labels[tr])
        regimes,regprobs=clf.predict_regimes_causal(y)
        clf.model.save_model(f"artifacts/{key}_regime.json")
        # Use distinct training segments at a gap rather than joining across missing hours.
        label_train=labels[tr].copy()
        label_train[1:][(d.index[tr][1:]-d.index[tr][:-1])!=H]=-1
        if min((label_train==k).sum() for k in range(3))<32: raise ValueError("insufficient regime")
        pool=DynamicRegimeEnsemble(128,5,base_seed=SEED+1000*fold,
            ppo_kwargs=dict(device=torch.device("cpu"),ppo_epochs=2,respect_segment_boundaries=True))
        pool.train_all_pools(x,label_train,r.to_numpy()[tr],np.full(len(tr),.0005),
                             total_rollouts=ROLLOUTS,log_dir="artifacts/ppo",fold_id=fold)
        torch.save({f"{k}_{i}":e.actor.state_dict() for k,g in pool.pools.items() for i,e in enumerate(g)},
                   f"artifacts/{key}_actors.pt")
        by_regime=causal_pool(pool,y,regimes,r.to_numpy()[te],d.index[te])
        p=by_regime[np.arange(len(te)),regimes]
        z["soft_r1"]=(by_regime*regprobs[:,:,None]).sum(1)@ACTION_WEIGHTS
        z[["bull","bear","sideways"]]=regprobs
        z["regime"]=regimes
        z["r1"]=p@ACTION_WEIGHTS
        z[[f"p{i}" for i in range(5)]]=p
        out.append(z)
        print(key,z["ce_11"].mean(),flush=True)
    pd.DataFrame(rows,columns="fold arm n band epoch val_ce test_ce accuracy".split()).to_csv("results/factorial.csv",index=False)
    signals=pd.concat(out)
    signals.to_csv("results/r1.csv",index_label="utc")
    print(signals.loc[FIRST:].filter(regex="^(ce|acc)_").mean())


if __name__=="__main__": main()
