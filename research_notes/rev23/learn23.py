"""Forward-chaining selective distillation in bp on allocated capital.
Cash utility = 0. Only matured trades teach a new cohort."""
from core23 import P,U,R,b,pd,np,MODES
from market22 import data,design,trade,ASSETS,PERIOD,STEPS
NEW='AAVE ATOM ETC FIL UNI XLM NEAR VET'.split()
STEPS.update(dict(AAVE=.001,ATOM=.01,ETC=.01,FIL=.01,UNI=.01,XLM=1.,NEAR=.1,VET=1.))
LEARN=['kd','direct','permuted','shifted','dense']
def features(u,ids):
    x,rich=design(u)
    log=pd.DataFrame(np.log(u['close']));r=log.diff()
    m=r.median(axis=1)
    beta=r.rolling(336).cov(m).div(m.rolling(336).var().clip(lower=1e-9),axis=0).clip(0,2)
    residual=(r-r.mul(0).add(m,axis=0)*beta.shift()).rolling(336).sum()
    vol=r.rolling(168).std()*np.sqrt(48)
    rv=(residual/vol.clip(lower=.01)).clip(-4,4)
    extra=np.stack([v.to_numpy()[ids] for v in [rv,beta,vol*20,rv*vol*10,rv*beta,rv**2]],-1)
    extra=np.nan_to_num(extra).clip(-5,5)
    return np.concatenate([x[ids],extra],-1),np.concatenate([rich[ids],extra],-1),extra[:,:,0],vol.to_numpy()[ids]
def label(ix,u):
    ids=np.arange(743,len(ix)-PERIOD,24)
    ret=np.zeros((len(ids),8,2));turn=ret.copy()
    for k,i in enumerate(ids):
        for j,a in enumerate(ASSETS):
            for act in [1,2]:
                for mode in MODES:
                    path,amt,fee,impact,_,_=trade(u,i,j,a,act,5000,mode)
                    ret[k,j,act-1]+=path[-1] # 0.5 * 1e4 / 5000
                    turn[k,j,act-1]+=fee+impact
    return ids,ret,turn
def fit():
    if (P/'seal.json').exists():raise RuntimeError('locked')
    from sklearn.ensemble import ExtraTreesRegressor
    ix,u,_=data()
    ids,net,turn=label(ix,u)
    x,z,rel,vol=features(u,ids)
    assert np.isfinite(x).all() and np.isfinite(z).all()
    # Robustness against a handful of extremely large outcomes. Both outputs in net bp.
    y=net.clip(-900,900)
    Y=np.concatenate([y,(y-y.mean(axis=1,keepdims=True)).clip(-700,700)],-1)
    when=ix[ids]+pd.Timedelta(hours=1);end=when+pd.Timedelta(hours=PERIOD)
    mean=np.full_like(Y,np.nan);sig=mean.copy();logs=[];weights={}
    for cut in pd.date_range('2021-03-01','2024-01-01',freq='MS',tz='UTC'):
        train=end<cut;valid=(when>=cut)&(when<cut+pd.offsets.MonthBegin())
        if valid.any() and train.sum()>=75:
            assert end[train].max()<cut<=when[valid].min()
            teacher=ExtraTreesRegressor(n_estimators=48,max_features=.65,min_samples_leaf=50,max_depth=9,random_state=2301,n_jobs=2)
            teacher.fit(z[train].reshape(-1,z.shape[-1]),Y[train].reshape(-1,4))
            out=np.stack([t.predict(z[valid].reshape(-1,z.shape[-1])) for t in teacher.estimators_])
            mean[valid]=out.mean(0).reshape(-1,8,4)
            sig[valid]=out.std(0).reshape(-1,8,4)
            logs.append(['teacher',cut,end[train].max(),train.sum(),valid.sum(),0.])
        if cut.month not in (1,4,7,10) or cut.year==2021 and cut.month<10:continue
        good=train&np.isfinite(mean).all((1,2))
        assert end[good].max()<cut and good.sum()>120
        t=mean[good];s=sig[good];real=Y[good]
        # Train on confident positive and negative teacher judgments, otherwise keep the direct label.
        trust=(np.abs(t)>np.maximum(12,.40*s))
        logs.append(['student',cut,end[good].max(),good.sum(),0,trust.mean()])
        k=cut.strftime('%Y%m%d')
        X=x[good].reshape(-1,x.shape[-1])
        mu=weights[k+'_mu']=X.mean(0);sd=weights[k+'_sd']=X.std(0).clip(.05)
        X=np.column_stack([np.ones(len(X)),((X-mu)/sd).clip(-3,3)])
        penalty=np.diag([.01]+[.35]*(X.shape[1]-1))
        A=np.linalg.solve(X.T@X+len(X)*penalty,X.T)
        perm=np.random.default_rng(2302).permutation(len(t))
        for a in LEARN:
            idx=perm if a=='permuted' else np.roll(np.arange(len(t)),len(t)//2) if a=='shifted' else np.arange(len(t))
            mix=.7*trust[idx] if a!='dense' else .7
            target=real if a=='direct' else real+mix*(t[idx]-real)
            weights[k+'_'+a]=A@target.reshape(-1,4)
    np.savez_compressed(P/'students.npz',**weights)
    np.savez_compressed(R/'labels.npz',ids=ids,net=net,friction=turn,teacher=mean,sd=sig)
    pd.DataFrame(logs,columns='stage cutoff latest_settled train_days predict_days trust'.split()).to_csv(R/'training.csv',index=False)
    print(logs[-1],np.isfinite(mean[:,:,0]).sum(),np.median(turn))
def predict(ix,u,ids):
    x,_,rel,vol=features(u,ids)
    with np.load(P/'students.npz') as f:w=dict(f)
    keys=sorted(k[:8] for k in w if k.endswith('_mu'))
    pos=pd.to_datetime(keys,utc=True).searchsorted(ix[ids]+pd.Timedelta(hours=1),side='right')-1
    assert pos.min()>=0
    ans={a:np.zeros((*rel.shape,4)) for a in LEARN}
    for i in np.unique(pos):
        mask=pos==i;k=keys[i]
        v=((x[mask]-w[k+'_mu'])/w[k+'_sd']).clip(-3,3)
        v=np.concatenate([np.ones((*v.shape[:2],1)),v],-1)
        for a in LEARN:ans[a][mask]=v@w[k+'_'+a]
    return ans,rel,vol
if __name__=='__main__':fit()

