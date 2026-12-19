from common15 import *
from functools import lru_cache
M15=OUT/'models';M15.mkdir(exist_ok=True)
def fit():
    check()
    from sklearn.ensemble import ExtraTreesRegressor
    with np.load(OUT/'target.npz') as f:X,Y,L=[f[k] for k in ('x','y','loc')]
    ix,_=load_data('paper')
    assert np.isfinite(X).all() and np.isfinite(Y).all() and (np.diff(L)>0).all()
    folds=pd.read_csv(R/'folds.csv')
    trained=set();dates=[]
    for s in folds.itertuples():
        cut=pd.Timestamp(s.cut)
        n=int((ix[L+25]+pd.Timedelta(hours=1)<=cut).sum())
        assert n==s.n
        if not n:continue
        dates.append(dict(cut=cut,n=n,latest=ix[L[n-1]+25]+pd.Timedelta(hours=1),model=s.key))
        if s.key in trained:continue
        trained.add(s.key)
        def train(y,full=False):
            return ExtraTreesRegressor(n_estimators=96 if full else 24,max_depth=None if full else 6,
                min_samples_leaf=18 if full else 5,random_state=302 if full else 775,max_features=.8,n_jobs=1).fit(X[:n],y)
        t=train(Y[:n],True);p=t.predict(X[:n])
        models={'teacher':t,'hard':train(Y[:n]),'kd':train(p),'shifted':train(np.roll(p,n//2,axis=0)),
                'permuted':train(np.random.default_rng(415).permutation(p))}
        data={}
        for arm,est in models.items():
            arr=trees(est)
            np.testing.assert_allclose(infer(arr,X[n-1]),est.predict(X[n-1:n])[0],atol=1e-9)
            data.update({arm+str(j):a for j,a in enumerate(arr)})
        np.savez_compressed(M15/(s.key+'.npz'),**data)
        print(s.key,flush=True)
    pd.DataFrame(dates).to_csv(OUT/'training.csv',index=False)
@lru_cache(None)
def model(k):
    with np.load(M15/(k+'.npz')) as f:
        return {arm:[f[h] for h in f.files if h.startswith(arm)] for arm in ['teacher','kd','hard','shifted','permuted']}
def action(z):
    gain,prob,lost,relief,value=z.reshape(5,4)
    ok=(gain>0)&(prob>25)&(value>0)
    j=int(np.where(ok,value,-np.inf).argmax() if ok.any() else value.argmax())
    return int(j+1 if ok.any() else 0),float(gain[j]),float(prob[j]/50),float(lost[j]),float(relief[j]),float(value[j])
def policy15(ix,u,arm,trace=True):
    schedule=keys(ix)
    def decide(i,x):
        key=schedule[i]
        if key=='off':return dict(student=0,teacher=-1,missing=True,key=key)
        z=observed(u,i,x);m=model(key)
        a,g,p,l,r,v=action(infer(m[arm],z))
        t=action(infer(m['teacher'],z))[0] if trace else -1
        return dict(student=a,teacher=t,missing=False,key=key,gain_bp=g,win_prob=p,foregone_bp=l,relief_bp=r,utility_bp=v)
    return decide
if __name__=='__main__':fit()
