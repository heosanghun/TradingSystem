from engine13 import *
from sklearn.ensemble import ExtraTreesRegressor
import torch
from torch import nn
from functools import lru_cache
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
ARMS=['kd','hard','permuted','shifted']
M=R/'models';M.mkdir(exist_ok=True)
def value(p):
    z=p.reshape(-1,2,3)
    return z[:,:,0]-1.25*z[:,:,1]+.2*z[:,:,2]
def teacher(x,priv,y,at,last):
    # Teacher predictions for a month can depend only on labels fully resolved before it.
    rich=np.c_[x,priv]
    pred=np.full(y.shape,np.nan)
    rows=[]
    for cutoff in pd.date_range('2021-10-01','2023-12-01',freq='MS',tz='UTC'):
        tr=last<cutoff
        test=(at>=cutoff)&(at<cutoff+pd.offsets.MonthBegin())
        if tr.sum()<120 or not test.any():continue
        assert max(last[tr])<min(at[test])
        net=ExtraTreesRegressor(n_estimators=128,min_samples_leaf=18,max_features=.65,n_jobs=2,random_state=7401)
        net.fit(rich[tr],y[tr])
        pred[test]=net.predict(rich[test])
        rows.append([cutoff,last[tr].max(),at[test].min(),tr.sum(),test.sum()])
    pd.DataFrame(rows,columns='month last_training_outcome first_signal train test'.split()).to_csv(R/'teacher_dates.csv',index=False)
    return pred
class Policy(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.shared=nn.Sequential(nn.Linear(d,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,6))
    def forward(self,x):
        z=self.shared(x).reshape(-1,2,3)
        return torch.cat((nn.functional.softplus(z[:,:,:2]),z[:,:,2:]),dim=-1).reshape(-1,6)
def train(x,y,soft,key):
    mu=x.mean(0);sd=x.std(0).clip(1e-6)
    z=torch.tensor(np.clip((x-mu)/sd,-5,5),dtype=torch.float32)
    for seed in range(3):
        rng=np.random.default_rng(772+seed)
        shuffled=rng.permutation(soft,axis=0)
        for a in ARMS:
            label=dict(hard=y,kd=soft,permuted=shuffled,shifted=np.roll(soft,len(y)//2,axis=0))[a]
            t=torch.tensor(.5*(y+label)/30.,dtype=torch.float32)
            torch.manual_seed(7790+seed)
            m=Policy(x.shape[1])
            opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.001)
            for _ in range(20):
                for batch in torch.randperm(len(z)).split(128):
                    err=m(z[batch])-t[batch]
                    loss=err.square().mean()
                    opt.zero_grad();loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(),1.)
                    opt.step()
            torch.save(dict(mu=torch.tensor(mu),sd=torch.tensor(sd),weights=m.state_dict()),M/f'{key}_{a}_{seed}.pt')
def main():
    verify()
    ix,u=market('paper')
    with np.load(R/'labels.npz') as f:x,e,y,loc=[f[k] for k in ('x','extra','y','loc')]
    at=ix[loc];last=ix[loc+25]
    soft=teacher(x,e,y,at,last)
    good=np.isfinite(soft).all(1)
    table=pd.DataFrame(np.c_[at.as_unit('ns').asi8,loc],columns=['open_ns','hour'])
    table['utc']=at
    table[['now_bp','wait_bp']]=value(soft)
    table[['realized_now_bp','realized_wait_bp']]=value(y)
    table.to_csv(R/'teacher_oof.csv',index=False)
    rows=[];trained=set()
    for cutoff in pd.date_range('2021-10-01','2024-01-01',freq='QS',tz='UTC'):
        fit=good&(last<cutoff);n=int(fit.sum())
        key='off'
        if n>=120:
            key=f'n{n}'
            if key not in trained:
                train(x[fit],y[fit],soft[fit],key)
                trained.add(key)
        rows.append([cutoff,key,n,last[fit].max() if n else None])
        print(cutoff,key,n,flush=True)
    pd.DataFrame(rows,columns='quarter key examples last_outcome'.split()).to_csv(R/'folds.csv',index=False)
    hashes={p.name:sha(p) for p in M.glob('*.pt')}
    assert len(hashes)==len(trained)*12
    (R/'models.json').write_text(json.dumps(hashes,indent=2))
    print('OOF predictions',sum(good),'students',len(hashes))
@lru_cache(None)
def load(key,arm):
    manifest=json.loads((R/'models.json').read_text())
    nets=[]
    for seed in range(3):
        p=M/f'{key}_{arm}_{seed}.pt'
        assert sha(p)==manifest[p.name]
        ck=torch.load(p,map_location='cpu',weights_only=True)
        net=Policy(len(ck['mu']));net.load_state_dict(ck['weights']);net.eval();nets.append(net)
    return nets,ck['mu'].numpy(),ck['sd'].numpy()
def controller(ix,arm,immediate=False):
    folds=pd.read_csv(R/'folds.csv')
    keys=folds.key.values[pd.to_datetime(folds.quarter,utc=True).searchsorted(ix,side='right')-1]
    @torch.inference_mode()
    def decide(i,x):
        if keys[i]=='off':return 0,0.,0.
        models,mu,sd=load(keys[i],arm)
        z=torch.tensor(np.clip((x-mu)/sd,-5,5),dtype=torch.float32)
        outputs=torch.stack([m(z) for m in models]).mean(0).numpy()*30
        now,wait=value(outputs)[0]
        action=int(np.argmax([0.,now] if immediate else [0.,now,wait]))
        return action,float(now),float(wait)
    return decide
if __name__=='__main__':main()
