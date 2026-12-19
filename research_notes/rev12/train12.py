from pathlib import Path
import sys
HOME=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME.parent/'rev11'))
from common11 import *
RES12=HOME/'results'
def frozen():
    assert sha(HOME/'protocol.json')==(HOME/'protocol.sha256').read_text().strip()
    for f,h in json.loads((R11/'manifest11.json').read_text()).items():
        assert sha(R11.parent/f)==h,f
import torch.nn.functional as F
from torch import nn
ARMS=['kd','hard','permuted','shifted']
WEIGHTS=RES12/'weights'
WEIGHTS.mkdir(exist_ok=True)
class CostStudent(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,3))
    def forward(self,x):
        return self.net(x)
def fit(blocks,cols,key):
    torch.use_deterministic_algorithms(True)
    hashes={}
    for arm in ARMS:
        xx=[];yy=[];zz=[];qq=[];lens=[]
        for a,t,y,q,m in blocks:
            if arm=='market':m=np.ones(len(m),dtype=bool)
            xx.append(a[m]);yy.append(t[m]);zz.append(y[m]);qq.append(q[m]);lens.append(int(m.sum()))
        X=np.vstack(xx);mu=X.mean(0);std=X.std(0).clip(1e-7)
        if arm=='market':
            # Same network, last five position-specific inputs always clamped to zero.
            X[:,-5:]=0;mu[-5:]=0;std[-5:]=1
        x=kd.scale(X,mu,std)
        t=torch.tensor(np.concatenate(yy)/.03,dtype=torch.float32)
        y=torch.tensor(np.concatenate(zz),dtype=torch.float32)
        for seed in range(3):
            rng=np.random.default_rng(513+seed)
            def change(q):
                if arm=='permuted':return rng.permutation(q)
                if arm=='shifted':return np.roll(q,len(q)//2)
                return q
            soft=torch.tensor(np.concatenate([change(q) for q in qq]),dtype=torch.float32)
            target_y=y if arm=='hard' else .5*(y+soft)
            torch.manual_seed(990+seed)
            net=CostStudent(x.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
            for epoch in range(12):
                for ix in torch.randperm(len(t)).split(128):
                    out=net(x[ix])
                    # t is the signed avoided loss after the historical exit / repurchase cost.
                    loss_avoided=F.softplus(out[:,0])
                    upside_forgone=F.softplus(out[:,1])
                    value=F.mse_loss(loss_avoided,t[ix].relu())+F.mse_loss(upside_forgone,(-t[ix]).relu())
                    loss=value+.5*F.binary_cross_entropy_with_logits(out[:,2],target_y[ix])
                    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
            dest=WEIGHTS/f'{key}_{arm}_{seed}.pt'
            torch.save(dict(weights=net.state_dict(),mu=torch.tensor(mu),std=torch.tensor(std),cols=cols),dest)
            hashes[dest.name]=sha(dest)
        print(arm,len(x),flush=True)
    return hashes
def load_policy(arm,key):
    manifest=json.loads((RES12/'model_hashes.json').read_text())
    models=[]
    for j in range(3):
        path=WEIGHTS/f'{key}_{arm}_{j}.pt'
        assert sha(path)==manifest[path.name]
        ck=torch.load(path,map_location='cpu',weights_only=True)
        net=CostStudent(len(ck['cols']));net.load_state_dict(ck['weights']);net.eval()
        models.append((net,ck['mu'].numpy(),ck['std'].numpy()))
    @torch.inference_mode()
    def infer(row):
        if arm=='market':row=row.copy();row[-5:]=0
        z=torch.stack([net(kd.scale(row,mu,std)) for net,mu,std in models])
        return (float(F.softplus(z[:,0]).mean())*.03,float(F.softplus(z[:,1]).mean())*.03,float(z[:,2].sigmoid().mean()))
    return infer

def run():
    frozen();check11()
    stu.OUT10=RES12
    groups,cols=stu.build_training()
    meta=pd.read_csv(RES12/'training.csv')
    assert len(groups)==len(meta)==9
    hashes={};trained={};rows=[]
    for i in range(10):
        start=pd.Timestamp('2021-10-01',tz='UTC')+pd.DateOffset(months=3*i)
        history=meta.iloc[:i]
        eligible=history[history.eligible>0]
        params=int(eligible.eligible.sum())
        assert params==sum(g[-1].sum() for g in groups[:i])
        if not params:
            rows.append(dict(start=str(start),key='off',labels=0,last='none'))
            continue
        latest=pd.to_datetime(eligible.last_label,utc=True).max()
        assert latest<start
        key='n'+str(params)
        if key not in trained:
            hashes.update(fit(groups[:i],cols,key));trained[key]=True
        rows.append(dict(start=str(start),key=key,labels=params,last=str(latest)))
        print('frozen',start,key,latest,len(hashes),flush=True)
    pd.DataFrame(rows).to_csv(RES12/'folds.csv',index=False)
    (RES12/'model_hashes.json').write_text(json.dumps(hashes,indent=2))
    print('verified training',len(hashes))
if __name__=='__main__':run()
