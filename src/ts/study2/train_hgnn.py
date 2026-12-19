from copy import deepcopy
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score,roc_auc_score,brier_score_loss
from ts.study2.hgnn import HGNN
from ts.study2.tabular_baselines import fit_xgb


def classification(alpha,risk,y,rows):
    a,d=(label[rows] for label in y)
    if np.any(a<0) or np.any(d<0) or len(np.unique(d))!=2:
        raise ValueError("undefined labels or AUC")
    pred=alpha[rows].argmax(1)
    return dict(f1=f1_score(a,pred,average="macro",labels=[0,1,2],zero_division=0),
                balanced_acc=balanced_accuracy_score(a,pred),
                auc=roc_auc_score(d,risk[rows]),brier=brier_score_loss(d,risk[rows]))


def combine(alpha,risk,k,short=True):
    w=alpha[:,2]-alpha[:,0]
    pos=w.clip(min=0)
    return (w if short else pos)-k*risk*pos


def train(inputs,y,train,val,settings,variant,seed,device):
    if variant=="XGBoost":
        return fit_xgb(inputs,y,train,seed)
    cfg=settings["train"]
    def batch(ids):
        return [torch.as_tensor(x[ids],device=device,dtype=torch.float32) for x in inputs]
    def batches(rows):
        for start in range(0,len(rows),cfg["batch"]):
            yield rows[start:start+cfg["batch"]]
    def weights(labels,n):
        count=np.bincount(labels[train],minlength=n)
        if np.any(count==0):
            raise ValueError("empty training class")
        return torch.tensor(len(train)/(n*count),dtype=torch.float32,device=device)
    wa,wr=weights(y[0],3),weights(y[1],2)
    a,d=[torch.as_tensor(t,dtype=torch.long,device=device) for t in y]
    def loss(ids):
        la,lr,_=net(*batch(ids))
        return (F.cross_entropy(la,a[ids],reduction="none")*wa[a[ids]]).mean()+lam*(
            F.binary_cross_entropy_with_logits(lr,d[ids].float(),reduction="none")*wr[d[ids]]).mean()
    best=None
    for lam in cfg["lambda_risk"]:
        rng=np.random.default_rng(seed)
        torch.manual_seed(seed)
        net=HGNN(inputs[0].shape[1],inputs[2].shape[1],settings["model"]["dropout"],variant).to(device)
        optimizer=torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
        low=float("inf")
        failures=0
        for epoch in range(cfg["max_epochs"]):
            net.train()
            for ids in batches(rng.permutation(train)):
                optimizer.zero_grad(set_to_none=True)
                loss(ids).backward()
                optimizer.step()
            net.eval()
            with torch.inference_mode():
                score=sum(loss(ids).item()*len(ids) for ids in batches(val))/len(val)
            if not np.isfinite(score):
                raise ValueError("nonfinite validation loss")
            if score<low:
                failures=0
                low=score
                if best is None or score<best[0]:
                    best=(score,lam,epoch+1,deepcopy(net.state_dict()))
            else:
                failures+=1
                if failures>=cfg["patience"]:
                    break
    net.load_state_dict(best[3])
    net.eval()
    with torch.inference_mode():
        outputs=[net(*batch(ids)) for ids in batches(np.arange(len(inputs[0])))]
        logits,q,h=[torch.cat(seq) for seq in zip(*outputs)]
        return (logits.softmax(1).cpu().numpy(),q.sigmoid().cpu().numpy(),h.cpu().numpy(),
                dict(loss=best[0],lambda_risk=best[1],epoch=best[2],weights=best[3]))


def learned_risk_coefficient(alpha,risk,labels,short=True):
    """Optional least-squares risk attenuation using training labels only."""
    w=alpha[:,2]-alpha[:,0]
    y=np.asarray(labels,float)-1
    if not short:
        w=w.clip(min=0)
        y=y.clip(min=0)
    slope=np.maximum(w,0)*risk
    return float(np.clip(slope@(w-y)/max(float(slope@slope),1e-12),0,1))
