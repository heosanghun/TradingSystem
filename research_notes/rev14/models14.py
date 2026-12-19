"""Quarterly full teacher and compressed students. Students do not need teacher at inference."""
from labels14 import *
from functools import lru_cache
M=R/'models';M.mkdir(exist_ok=True)
ARMS=['kd','hard','permuted','shifted','unbalanced']
def trees(est):
    return [np.c_[a.tree_.feature,a.tree_.threshold,a.tree_.children_left,a.tree_.children_right,
                  a.tree_.value.reshape(a.tree_.node_count,-1)] for a in est.estimators_]
def infer(arr,x):
    x=x.astype('float32');v=0.
    for tree in arr:
        i=0
        while tree[i,0]>=0:
            i=int(tree[i,2 if float(x[int(tree[i,0])])<=tree[i,1] else 3])
        v=v+tree[i,4:]
    return v/len(arr)
def reconstruct(y,d):
    return np.c_[y-.5*d,y+.5*d]
def soft(y):
    v=np.c_[np.zeros(len(y)),y]
    # Soft probabilities retain uncertainty between choices; a basis point is the temperature.
    w=np.exp((v-v.max(1,keepdims=True)).clip(-50,0))
    return w/w.sum(1,keepdims=True)
def fit():
    from sklearn.ensemble import ExtraTreesRegressor
    verify()
    ix,u=load_data('paper')
    with np.load(R/'branches.npz') as a:X,Y,loc,F=[a[k] for k in ['x','y','loc','friction']]
    assert np.isfinite(X).all() and np.isfinite(Y).all()
    last=ix[loc+25];rows=[];seen=set();hashes={}
    for cut in pd.date_range('2021-10-01','2024-01-01',freq='QS',tz='UTC'):
        tr=last<cut;n=int(tr.sum());key='off' if n<120 else 'n'+str(n)
        rows.append([cut,key,n,last[tr].max() if n else None])
        if key=='off' or key in seen:continue
        x=X[tr];y=Y[tr]
        assert last[tr].max()<cut
        data={};teacher=[]
        for label,v in [('mean',.5*(y[:,:2]+y[:,2:])),('delay',y[:,2:]-y[:,:2])]:
            full=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=18,random_state=301+(label=='mean'),max_features=.75,n_jobs=2)
            full.fit(x,v);t=full.predict(x)
            forest=trees(full)
            np.testing.assert_allclose(infer(forest,x[-1]),t[-1])
            teacher.append(t)
            for i,tree in enumerate(forest):data[f'{label}_{i}']=tree
        score=reconstruct(*teacher)
        # The teacher is queried only on fitting states here. Fidelity uses subsequent data.
        signals={'kd':score,'hard':y,'permuted':np.random.default_rng(415).permutation(score),'shifted':np.roll(score,n//2,axis=0),'unbalanced':score}
        for arm,s in signals.items():
            prob=soft(s);label=prob.argmax(1)
            freq=np.bincount(label,minlength=5).clip(min=1)
            bal=np.clip(np.sqrt(n/(5*freq)),.5,4.)
            # Regret of missing a positive action or trading into a loss, capped against tail leverage.
            regret=np.where(label==0,-s.max(1),s.max(1))
            importance=1+np.minimum(2.,regret/(F[tr].mean(1)+1))
            weight=importance*bal[label] if arm!='unbalanced' else np.ones(len(x))
            small=ExtraTreesRegressor(n_estimators=24,max_depth=6,min_samples_leaf=5,random_state=775,max_features=.8,n_jobs=2)
            small.fit(x,prob,sample_weight=weight)
            compressed=trees(small)
            np.testing.assert_allclose(infer(compressed,x[0]),small.predict(x[:1])[0])
            for i,tree in enumerate(compressed):data[f'{arm}_{i}']=tree
        path=M/(key+'.npz')
        np.savez_compressed(path,**data);hashes[key]=sha(path);seen.add(key)
        print(key,'classes',np.bincount(soft(score).argmax(1),minlength=5),flush=True)
    pd.DataFrame(rows,columns='cut key n last_outcome'.split()).to_csv(R/'folds.csv',index=False)
    (R/'model_hashes.json').write_text(json.dumps(hashes,indent=2))
@lru_cache(None)
def read_model(key):
    p=M/(key+'.npz')
    assert sha(p)==json.loads((R/'model_hashes.json').read_text())[key]
    with np.load(p) as f:
        return {name:[f[f'{name}_{i}'] for i in range(96 if name in ('mean','delay') else 24)] for name in ['mean','delay']+ARMS}
def keys(ix):
    f=pd.read_csv(R/'folds.csv')
    return f.key.values[pd.to_datetime(f.cut,utc=True).searchsorted(ix,side='right')-1]
def teacher(model,x):
    return soft(reconstruct(infer(model['mean'],x)[None,:],infer(model['delay'],x)[None,:]))[0]
def student(model,x,arm):
    return infer(model[arm],x)
def predictor(ix,u,arm,observe=False):
    schedule=keys(ix)
    def decide(i,x):
        key=schedule[i]
        if key=='off':return dict(student=0,teacher=-1,confidence=0.,missing=True,ambiguous=False,key=key)
        z=observed(u,i,x);model=read_model(key)
        pred=teacher(model,z) if arm=='teacher' else student(model,z,arm)
        top=np.sort(pred)[-2:]
        action=int(np.argmax(pred));gap=float(top[-1]-top[0])
        # Optional teacher trace never influences the compact student's decision.
        teach=int(teacher(model,z).argmax()) if observe else -1
        return dict(student=action,teacher=teach,confidence=gap,missing=False,ambiguous=bool(gap<.05 and action),key=key)
    return decide
if __name__=='__main__':fit()
