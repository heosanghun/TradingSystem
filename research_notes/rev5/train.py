"""Train offline students. No test observations enter the fit or normalization."""
from shared import *
import torch
from torch import nn
from torch.nn import functional as F

def features(b):
    close=np.log(b.close)
    r=close.diff()
    v=np.log1p(b.volume)
    feats={'range':np.log(b.high/b.low),'body':np.log(b.close/b.open)}
    for n in [1,6,24,72,168,720]:
        feats['r'+str(n)]=close.diff(n)
        if n>1:
            feats['sd'+str(n)]=r.rolling(n).std()
            feats['relative_vol'+str(n)]=v-v.rolling(n).mean()
            feats['dd'+str(n)]=close-close.rolling(n).max()
            feats['dev'+str(n)]=close-close.rolling(n).mean()
    return pd.DataFrame(feats,index=b.index)

def student(d):
    h=PLAN['width']
    return nn.ModuleDict({'core':nn.Sequential(nn.Linear(d,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU()),
           'policy':nn.Linear(h,5),'project':nn.Linear(h,128)})

def fit(X,target,pol,hid,coeff,seed):
    torch.manual_seed(1000+seed)
    model=student(X.shape[1])
    opt=torch.optim.AdamW(model.parameters(),lr=PLAN['lr'],weight_decay=1e-4)
    a,b,c=coeff
    labels=a*target+b*pol
    for _ in range(PLAN['epochs']):
        for ids in torch.randperm(len(X)).split(PLAN['batch']):
            state=model['core'](X[ids])
            logp=model['policy'](state).log_softmax(1)
            loss=-(labels[ids]*logp).sum(1).mean()
            if c:
                loss=loss+c*(1-F.cosine_similarity(model['project'](state),hid[ids]).mean())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
    return model.eval()

def tensor(arr): return torch.as_tensor(np.asarray(arr),dtype=torch.float32)
def transform(X,mu,sd):return tensor(np.clip((X-mu)/sd,-5,5))
@torch.no_grad()
def predict(model,X):
    return (model['policy'](model['core'](X)).softmax(1)@tensor(A)).numpy()

def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    b,later,_=get_data()
    cols=['open','high','low','close','volume']
    hist=pd.concat([b[cols],later[cols]])
    assert hist.index.equals(pd.date_range(hist.index[0],hist.index[-1],freq='h'))
    feat=features(hist)
    X=feat.values
    prices=b.close.to_numpy()
    horizon=PLAN['horizon']
    folder=HERE/'models'
    folder.mkdir(exist_ok=True)
    manifest={'plan':sha(HERE/'plan.json'),'train':sha(HERE/'train.py'),'shared':sha(HERE/'shared.py'),
        'source':{},'columns':list(feat.columns),'models':{}}
    pred=[];audit=[]
    for f in split_folds(b.index,CFG):
        tr=f.labeled('train',horizon)
        assert tr[-1]+horizon==f.train[-1] and f.train[-1]<f.val[0]<f.test[0]
        mu=X[tr].mean(0);sd=X[tr].std(0).clip(1e-8)
        assert np.isfinite(mu).all()
        x=transform(X[tr],mu,sd)
        returns=np.log(prices[tr+horizon]/prices[tr])
        y=np.tanh(returns/returns.std())
        target=tensor(np.maximum(0,1-2*np.abs(y[:,None]-A)))
        assert np.allclose(target.numpy().sum(1),1)
        te=f.test if f.number<9 else np.r_[f.test,np.arange(len(b),len(hist))]
        assert np.isfinite(X[te]).all()
        xt=transform(X[te],mu,sd)
        for seed in PLAN['seeds']:
            path=RUN/f'teacher/HGNN_s{seed}_f{f.number}.npz'
            manifest['source'][path.name]=sha(path)
            with np.load(path) as saved:
                assert np.array_equal(saved['time'],b.index[f.all].as_unit('ns').asi8+3600*10**9)
                assert np.array_equal(saved['split'],f.parts()) and np.all(saved['seed']==seed)
                loc=tr-f.train[0]
                pol=tensor(saved['p_teacher'][loc])
                hid=tensor(saved['h_teacher'][loc])
                assert np.allclose(pol.numpy()@A,saved['w_star'][loc],atol=1e-6)
                truth=saved['w_star'][-len(f.test):]
            shuffled=hid[np.random.default_rng(100*f.number+seed).permutation(len(tr))]
            data=pd.DataFrame({'time':hist.index[te],'seed':seed,'fold':f.number,'teacher':np.r_[truth,np.full(len(te)-len(f.test),np.nan)]})
            for name,coeff in PLAN['losses'].items():
                model=fit(x,target,pol,shuffled if name=='shuffled_hidden' else hid,coeff,seed)
                data[name]=predict(model,xt)
                p=folder/f'{name}_f{f.number}_s{seed}.pt'
                torch.save(dict(state=model.state_dict(),mu=torch.tensor(mu),sd=torch.tensor(sd),features=list(feat.columns),
                      fold=f.number,seed=seed,train_end=str(b.index[f.train[-1]])),p)
                manifest['models'][p.name]=sha(p)
            pred.append(data)
            audit.append(dict(fold=f.number,seed=seed,train_rows=len(tr),last_feature=b.index[tr[-1]],last_label=b.index[tr[-1]+horizon],
                               validation_start=b.index[f.val[0]],test_start=b.index[f.test[0]],test_end=b.index[f.test[-1]]))
        print('finished fold',f.number, 'models',len(manifest['models']),flush=True)
    result=pd.concat(pred,ignore_index=True)
    assert len(result)==3*(19728+24840) and not result.duplicated(['time','seed']).any()
    result.to_parquet(OUT/'predictions.parquet',index=False)
    pd.DataFrame(audit).to_csv(OUT/'training.csv',index=False)
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
