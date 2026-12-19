"""Frozen Rev14 teacher scores, same fitting as Rev14, different alignment only."""
from common15 import *
from sklearn.ensemble import ExtraTreesRegressor
def run():
    check()
    ix,u=load_data('paper')
    with np.load(R/'branches.npz') as a:X,loc,F=[a[k] for k in ['x','loc','friction']]
    cut=pd.read_csv(R/'folds.csv').drop_duplicates('key').query('key!="off"')
    fresh={}
    for key,n in zip(cut.key,cut.n):
        t=read_model(key)
        y=np.array([reconstruct(infer(t['mean'],v)[None,:],infer(t['delay'],v)[None,:])[0] for v in X[:n]])
        fresh[key]=y
    schedule=keys(ix)
    frame=pd.read_parquet(R/'paper/standard_net.parquet')
    event=(ix>=pd.Timestamp('2022-03-01',tz='UTC'))&(ix<pd.Timestamp('2022-03-07',tz='UTC'))
    rows=[]
    jobs=[('roll',j) for j in range(20)]+[('shuffle',j) for j in [415,*range(1901,1920)]]
    for index,(typ,k) in enumerate(jobs):
        models={}
        for key,s in fresh.items():
            n=len(s)
            vals=np.roll(s,n*k//20,axis=0) if typ=='roll' else np.random.default_rng(k).permutation(s)
            prob=soft(vals);lbl=prob.argmax(1)
            bal=np.clip(np.sqrt(n/(5*np.bincount(lbl,minlength=5).clip(min=1))),.5,4.)
            reg=np.where(lbl==0,-vals.max(1),vals.max(1))
            w=(1+np.minimum(2.,reg/(F[:n].mean(1)+1)))*bal[lbl]
            model=ExtraTreesRegressor(n_estimators=24,max_depth=6,min_samples_leaf=5,random_state=775,max_features=.8,n_jobs=1)
            model.fit(X[:n],prob,sample_weight=w)
            models[key]=trees(model)
        def decide(i,x):
            key=schedule[i]
            if key=='off':return dict(student=0,missing=True)
            p=infer(models[key],observed(u,i,x))
            return dict(student=int(p.argmax()),ambiguous=bool(np.diff(np.sort(p)[-2:])[0]<.05))
        a=replay(ix,u,decide)
        ref={('roll',0):'kd',('roll',10):'shifted',('shuffle',415):'permuted'}.get((typ,k))
        if ref:np.testing.assert_array_equal(a['net'],frame[ref].values)
        rev=a['reviews']
        m=report(a)
        rows.append(dict(kind=typ,k=k,**m,march_trims=int((event[rev.i.values]&rev.sold).sum()),
            march_pct=100*np.expm1(np.log1p(a['net'][event]).sum()),
            rest_pct=100*np.expm1(np.log1p(a['net'][~event]).sum()),
            all5=all(m[g]>v for g,v in metric(frame.parent.values).items())))
        if index%10==0:print(index,'of',len(jobs),flush=True)
    df=pd.DataFrame(rows);df.to_csv(OUT/'placebos.csv',index=False)
    print(df.groupby('kind').agg({'all5':'sum','cum_return_pct':'median','march_trims':'mean'}))
if __name__=='__main__':run()
