"""Independent time blocks. All returns use subsequent reported trades, not executable quotes."""
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import log_loss
from local_archives import ROOT, CACHE, OUT
from student import Student, DEV, SEEDS

SETS = {'trade':['flow','volume'],'book':['spread','imb1','imb10','depth','momentum','ofi']}
SETS['joint'] = SETS['trade']+SETS['book']


def load_data():
    frames,arrays = [],[]
    for d in pd.read_csv(OUT/'days.csv').itertuples():
        if d.windows==0:
            continue
        b = pd.read_csv(CACHE/(d.day+'_book.csv'))
        y = pd.read_csv(CACHE/(d.day+'_labels.csv'))
        f = b.merge(y,how='left',on='cut_ms',validate='1:1')
        a = np.load(CACHE/(d.day+'.npy'))
        assert len(f)==d.windows and a.shape==(len(f),40,100) and np.isfinite(a).all()
        frames.append(f)
        arrays.append(a)
    f = pd.concat(frames,ignore_index=True)
    assert (f.bid<f.ask).all() and (f.anchor_ms<f.last_ms).all()
    assert (f.last_ms<f.cut_ms).all() and (f.cut_ms-f.last_ms<=5000).all()
    assert (f.entry_ms[f.entry.notna()]>=f.cut_ms[f.entry.notna()]+1000).all()
    assert f.cut_ms.is_unique and f.cut_ms.is_monotonic_increasing
    f['utc'] = pd.to_datetime(f.cut_ms,unit='ms',utc=True)
    f['day'] = f.utc.dt.strftime('%Y-%m-%d')
    f['split'] = np.select([f.day<'2026-09-09',f.day<'2026-12-12'],['train','val'],default='test')
    f.to_csv(OUT/'windows.csv',index=False)
    return f,np.concatenate(arrays)


def cnn(x,y,tr,va,te,seed,two):
    torch.manual_seed(seed)
    model = Student(two=two).to(DEV)
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    best = np.inf
    for epoch in range(8):
        model.train()
        for i in tr[torch.randperm(len(tr),device=DEV)].split(192):
            loss = F.cross_entropy(model(x[i])[0],y[i])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),.5)
            opt.step()
        model.eval()
        with torch.no_grad():
            loss = F.cross_entropy(model(x[va])[0],y[va]).item()
            if loss<best:
                best,chosen = loss,epoch+1
                weights = {k:v.clone() for k,v in model.state_dict().items()}
    model.load_state_dict(weights)
    with torch.no_grad():
        return model(x[te])[0].softmax(1).cpu().numpy(),chosen,best


def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    f,X = load_data()
    print(DEV,f.groupby('split').size(),flush=True)
    x = torch.tensor(X,device=DEV)
    scores,returns,costs,epochs,outputs,splits,daily = [],[],[],[],[],[],[]
    for h in [1,10,60,360,3600]:
        r = f['r'+str(h)].to_numpy()*1e4
        # Maturity within each UTC day is required by the label generator.
        tr,va,te = [np.flatnonzero(f.split.eq(s).to_numpy()&np.isfinite(r)) for s in ['train','val','test']]
        assert f.cut_ms[tr].max()+1000*(h+6)<f.cut_ms[va].min()
        assert f.cut_ms[va].max()+1000*(h+6)<f.cut_ms[te].min()
        thresh = 5 if h==3600 else 0
        y = np.where(r>thresh,2,np.where(r< -thresh,0,1))
        splits.append([h,thresh,len(tr),len(va),len(te)])
        prior = np.bincount(y[tr],minlength=3)+1
        probs = {'prior':np.tile(prior/prior.sum(),(len(te),1))}
        preds = {'zero':np.zeros(len(te)),'mean':np.full(len(te),r[tr].mean())}
        for label,cols in SETS.items():
            v = f[cols].to_numpy()
            lr = make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500))
            probs[label+'_logit'] = lr.fit(v[tr],y[tr]).predict_proba(v[te])
            ridge = make_pipeline(StandardScaler(),Ridge(alpha=100))
            preds[label+'_ridge'] = ridge.fit(v[tr],r[tr]).predict(v[te])
            tree = HistGradientBoostingRegressor(loss='absolute_error',max_iter=60,max_leaf_nodes=7,
                     min_samples_leaf=40,early_stopping=False,random_state=42)
            preds[label+'_tree'] = tree.fit(v[tr],r[tr]).predict(v[te])
        tensors = [torch.tensor(a,device=DEV,dtype=torch.long) for a in (y,tr,va,te)]
        for label in ['cnn1','cnn2']:
            for seed in SEEDS:
                p,ep,loss = cnn(x,*tensors,seed,label=='cnn2')
                probs[f'{label}_{seed}'] = p
                epochs.append([h,label,seed,ep,loss])
            probs[label] = np.mean([probs[f'{label}_{s}'] for s in SEEDS],axis=0)
        if h==3600:
            for kind in ['full','split']:
                model = Student(split=kind=='split').to(DEV)
                model.load_state_dict(torch.load(ROOT/f'artifacts/202310_{kind}_student.pt',map_location=DEV,weights_only=True))
                model.eval()
                with torch.no_grad():
                    probs['frozen_'+kind] = model(x[tensors[-1]])[0].softmax(1).cpu().numpy()
        out = f.loc[te,['cut_ms','day']].copy()
        out['h'] = h
        out['actual_bp'] = r[te]
        out['label'] = y[te]
        grid = f.cut_ms.to_numpy()[te]%(max(60,h)*1000)==0
        for label,p in probs.items():
            for j in range(3):
                out[label+'_'+str(j)] = p[:,j]
            for name,mask in [('all',np.ones(len(te),bool)),('grid',grid)]:
                actual = y[te][mask]
                decision = p[mask].argmax(1)
                scores.append([h,name,label,len(actual),(actual==decision).mean(),
                    np.mean([(decision[actual==j]==j).mean() for j in np.unique(actual)]),log_loss(actual,p[mask].astype(float)/p[mask].astype(float).sum(1,keepdims=True),labels=[0,1,2])])
            for d in out.day.unique():
                m = out.day.eq(d).to_numpy()
                daily.append([h,d,label,m.sum(),(y[te][m]==p[m].argmax(1)).mean()])
        for label,v in preds.items():
            out[label] = v
            err = abs(v-r[te])
            returns.append([h,label,len(v),err.mean(),np.sqrt(np.mean(err**2)),(err-abs(r[te])).mean()])
        # Independent long/cash round trips on a fixed UTC grid. No leveraged overlapping positions.
        for fee in [0,5,10]:
            rules = {'always':np.ones(len(te),bool),'cash':np.zeros(len(te),bool)}
            for name in ['trade','book','joint']:
                for kind in ['ridge','tree']:
                    k = name+'_'+kind
                    rules[k] = preds[k]>2*fee
            for name in ['cnn1','cnn2','joint_logit']:
                rules[name] = probs[name].argmax(1)==2
            for name,signal in rules.items():
                take = grid&signal
                net = ((1+r[te][take]/1e4)*(1-fee/1e4)**2-1)*1e4
                costs.append([h,fee,name,grid.sum(),take.sum(),net.mean() if len(net) else np.nan,net.sum()/grid.sum()])
        outputs.append(out)
        print('finished',h,splits[-1],flush=True)
    for name,rows,cols in [('classification',scores,'h sample model n accuracy balanced_accuracy ce'),
            ('regression',returns,'h model n mae_bp rmse_bp delta_zero_bp'),
            ('costs',costs,'h fee_bp model eligible trades net_per_trade_bp net_per_slot_bp'),
            ('epochs',epochs,'h model seed epoch validation_loss'),('splits',splits,'h neutral_bp train val test'),
            ('daily',daily,'h day model n accuracy')]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(OUT/(name+'.csv'),index=False)
    pd.concat(outputs).to_csv(OUT/'predictions.csv.gz',index=False,compression='gzip')


if __name__=='__main__':
    main()

