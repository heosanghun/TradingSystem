"""Portfolio-conditional risk distillation. Time is labelled by UTC candle OPEN."""
from base10 import *
from torch import nn
import torch.nn.functional as F
MOD=OUT10/'models';MOD.mkdir(exist_ok=True)
ARMS10=['kd','hard','permuted','shifted','market']
class Student(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.model=nn.Sequential(nn.Linear(n,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,2))
    def forward(self,x):return self.model(x)
def simulate(frame,w,obs=None,policy=None,impact=.0006,record=False,capital=1e6):
    """Trade after one hour. Decide only upon reviewing the updated funded portfolio."""
    idx=frame.index;price=frame.close.to_numpy();vol=frame.volume.to_numpy();base=w.to_numpy()
    assert idx.equals(w.index) and w.min()>=0 and w.max()<=1
    n=len(w);eq=np.ones(n)*capital;state=np.zeros((n,5));cash=capital;lots=0;avg=peak=0.;age=0
    actions=np.zeros(n);exposed=np.zeros(n,bool)
    fees=slip=0.;fraction=1.;next_review=0;logs=[];decisions=[];partial=0
    for i in range(n):
        c=price[i]
        if i:
            mark=price[i-1];v=cash+lots*1e-5*mark
            order=actions[i-1] if i<n-1 else 0.
            delta=int(order*v/mark*1e5)-lots
            if (order==0 or lots*1e-5*mark<10 or abs(delta*1e-5*mark/v)>=.05) and abs(delta)*1e-5*mark>=10:
                sign=1 if delta>0 else -1
                # Reserve margin for a jump. Only realised fills are capped by the execution hour.
                amount=min(abs(delta),int(.025*vol[i-1]*1e5),int(1500000/mark*1e5))
                if sign>0:amount=min(amount,int(cash/(mark*1.002)*1e5))
                else:amount=min(amount,lots)
                fill=c*(1+sign*impact)
                k=min(amount,int(.025*vol[i]*1e5))
                if sign>0:k=min(k,int(cash/(fill*1.001)*1e5))
                if k*fill*1e-5>=10:
                    if k<abs(delta) and (abs(delta)-k)*mark*1e-5>=10:partial+=1
                    if sign>0:avg=(lots*avg+k*fill*1.001)/(lots+k)
                    cost=k*1e-5*fill*.001
                    cash-=sign*k*1e-5*fill+cost;lots+=sign*k
                    fees+=cost;slip+=k*1e-5*abs(fill-c)
                    assert cash>=-1e-7 and lots>=0
                    if record:logs.append([idx[i-1],idx[i],sign,amount,k,fill,cost,cash,lots])
        eq[i]=cash+lots*1e-5*c
        held=lots*1e-5*c>=10
        exposed[i]=held
        if not held:
            age=0;peak=avg=0.;fraction=1.;next_review=i+1
        else:
            age+=1;peak=max(peak,c)
            state[i]=[lots*1e-5*c/eq[i],np.log1p(age),np.log(c/avg),np.log(c/peak),base[i]]
        if base[i]<=0:
            fraction=1.;next_review=i+1
        elif held and policy is not None and i>=next_review and i<n-2:
            est,risk=policy(np.r_[obs[i],state[i]])
            # Positive expected AFTER-cost losses beyond 0.50%, increasing to 50% trim at 2.5%.
            fraction=1-float(np.clip((est-.005)/.04,0,.5))
            next_review=i+24
            decisions.append([idx[i],*state[i],est,risk,fraction])
        actions[i]=base[i]*fraction
    net=eq/np.r_[capital,eq[:-1]]-1
    logs=pd.DataFrame(logs,columns='signal_open fill_open side requested_lots filled_lots fill_price fee cash lots'.split())
    decisions=pd.DataFrame(decisions,columns='hour weight log_age pnl_log drawdown_log base estimated_loss risk retained'.split())
    if len(logs):
        assert ((logs.fill_open-logs.signal_open)==pd.Timedelta(hours=1)).all() and (logs.filled_lots<=logs.requested_lots).all()
        np.testing.assert_allclose(logs.cash,capital-(logs.side*logs.filled_lots*1e-5*logs.fill_price+logs.fee).cumsum(),atol=1e-6)
        np.testing.assert_array_equal(logs.lots,(logs.side*logs.filled_lots).cumsum())
    assert ((actions>=0)&(actions<=base+1e-12)).all()
    return dict(r=net,groups=episodes(exposed),state=state,actions=actions,logs=logs,decisions=decisions,fees=fees,slip=slip,partial=partial,residual=lots*price[-1]*1e-5)

def build_training():
    b,_,prices=get_data()
    # distill.prepare reads OOF teacher scores, checks train-only event threshold and calendar splits.
    distill.OUT=OUT10
    blocks,sources,_=distill.prepare()
    assert sources==json.loads((V6/'results/fit.json').read_text())['inputs']
    data=b.loc['2021-10-01':];w=base(prices,data)
    ref=simulate(data,w)
    xf=hourly_features(b).loc[data.index]
    c=data.close.values
    # Only target construction sees later exit times. State and eligibility are known at the decision.
    groups=[];audit=[];previous=-1
    for fold,(x,y,q,_) in enumerate(blocks,1):
        loc=data.index.get_indexer(x.index[:-1])
        assert min(loc)>previous and loc[-1]+25<len(data)
        assert data.index[loc[-1]+25].month==x.index[-1].month
        previous=loc[-1]+25
        inputs=np.c_[xf.values[loc],ref['state'][loc]]
        held=(inputs[:,-5]>0)&(w.values[loc]>0)
        benefit=[]
        for j in loc:
            # Sell at next hour close. If the baseline exits within the horizon, both alternatives pay to sell.
            later=np.flatnonzero(w.values[j+1:j+25]==0)
            end=j+25 if not len(later) or w.values[j]==0 else j+2+int(later[0])
            early=(len(later)>0 and w.values[j]>0)
            sale=c[j+1]*(1-.0006)*(1-.001)
            terminal=c[end]*((1-.0006)*(1-.001) if early else (1+.0006)*(1+.001))
            benefit.append(np.clip(1-terminal/sale,-.10,.10))
        groups.append((inputs,np.array(benefit),y[:-1],q[:-1],held))
        audit.append(dict(fold=fold,start=str(data.index[loc[0]]),last_signal=str(data.index[loc[-1]]),last_label=str(data.index[loc[-1]+25]),eligible=int(held.sum()),all_rows=len(loc)))
    pd.DataFrame(audit).to_csv(OUT10/'training.csv',index=False)
    return groups,list(xf.columns)+['weight','log_age','pnl_log','drawdown_log','base']
def train():
    check()
    blocks,cols=build_training()
    torch.use_deterministic_algorithms(True)
    hashes={}
    for arm in ARMS10:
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
            net=Student(x.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
            for epoch in range(12):
                for ix in torch.randperm(len(t)).split(128):
                    out=net(x[ix])
                    value=F.smooth_l1_loss(out[:,0],t[ix])
                    loss=value+.5*F.binary_cross_entropy_with_logits(out[:,1],target_y[ix])
                    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
            dest=MOD/f'{arm}_{seed}.pt'
            torch.save(dict(weights=net.state_dict(),mu=torch.tensor(mu),std=torch.tensor(std),cols=cols),dest)
            hashes[dest.name]=sha(dest)
        print(arm,len(x),flush=True)
    (OUT10/'model_hashes.json').write_text(json.dumps(hashes,indent=2))
def load_policy(arm):
    manifest=json.loads((OUT10/'model_hashes.json').read_text())
    models=[]
    for j in range(3):
        path=MOD/f'{arm}_{j}.pt'
        assert sha(path)==manifest[path.name]
        ck=torch.load(path,map_location='cpu',weights_only=True)
        net=Student(len(ck['cols']));net.load_state_dict(ck['weights']);net.eval()
        models.append((net,ck['mu'].numpy(),ck['std'].numpy()))
    @torch.inference_mode()
    def infer(row):
        if arm=='market':row=row.copy();row[-5:]=0
        z=torch.stack([net(kd.scale(row,mu,std)) for net,mu,std in models])
        return float(z[:,0].mean())*.03,float(z[:,1].sigmoid().mean())
    return infer
if __name__=='__main__':train()
