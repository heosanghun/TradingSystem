"""Multi-task teacher trained on past, costed execution outcomes. No training in the test script."""
from market22 import *
ARMS=['kd','direct','permuted','shifted','rule','cash']
def fit():
    if (H/'seal.json').exists():raise RuntimeError('locked')
    from sklearn.ensemble import ExtraTreesRegressor
    ix,u,gaps=data()
    x,rich=design(u)
    ids,y=labels(ix,u,ASSETS)
    when=ix[ids]+pd.Timedelta(hours=1);mature=when+pd.Timedelta(hours=PERIOD)
    pred=np.full_like(y,np.nan)
    weights={};log=[]
    for cut in pd.date_range('2021-03-01','2024-01-01',freq='MS',tz='UTC'):
        train=mature<cut
        valid=(when>=cut)&(when<cut+pd.offsets.MonthBegin())
        if valid.any() and train.sum()>=72:
            m=ExtraTreesRegressor(n_estimators=48,min_samples_leaf=32,max_features=.65,max_depth=9,random_state=2201,n_jobs=2)
            m.fit(rich[ids[train]].reshape(-1,rich.shape[-1]),y[train].reshape(-1,2))
            pred[valid]=m.predict(rich[ids[valid]].reshape(-1,rich.shape[-1])).reshape(-1,len(ASSETS),2)
            log.append(['teacher',cut,mature[train].max(),train.sum(),valid.sum()])
            assert mature[train].max()<cut<=when[valid].min()
        if cut.month not in [1,4,7,10] or cut<pd.Timestamp('2021-10-01',tz='UTC'):continue
        use=train&np.isfinite(pred).all((1,2));assert use.sum()>120
        log.append(['student',cut,mature[use].max(),use.sum(),0]);k=cut.strftime('%Y%m%d')
        z=x[ids[use]].reshape(-1,x.shape[-1])
        mu=weights[k+'_mu']=z.mean(0);sd=weights[k+'_sd']=z.std(0).clip(.05)
        z=np.column_stack([np.ones(len(z)),((z-mu)/sd).clip(-3,3)])
        y0=y[use];t=pred[use]
        # Shuffle whole dates, preserving cross-asset dependence within each date.
        for arm,src in zip(ARMS[:4],[t,y0,t[np.random.default_rng(2202).permutation(len(t))],np.roll(t,len(t)//2,axis=0)]):
            target=(.35*y0+.65*src).reshape(-1,2)
            penalty=np.diag([.01]+[.25]*(z.shape[1]-1))
            weights[k+'_'+arm]=np.linalg.solve(z.T@z+len(z)*penalty,z.T@target)
    np.savez_compressed(R/'students.npz',**weights)
    np.savez_compressed(R/'teacher.npz',obs=when.as_unit('ns').asi8,labels=y,oof=pred)
    pd.DataFrame(log,columns='stage cutoff latest_settled train_days predicted_days'.split()).to_csv(R/'training.csv',index=False)
    print('training end',log[-1],'OOF',np.isfinite(pred[:,:,0]).sum(),'missing hours',len(gaps))
def scores(ix,u,ids):
    x=design(u)[0][ids]
    with np.load(R/'students.npz') as f:w=dict(f)
    keys=sorted(k[:8]for k in w if k.endswith('_mu'))
    pos=pd.to_datetime(keys,utc=True).searchsorted(ix[ids]+pd.Timedelta(hours=1),side='right')-1
    assert min(pos)>=0
    out={a:np.zeros((*x.shape[:2],2)) for a in ARMS[:4]}
    for i in np.unique(pos):
        k=keys[i];take=pos==i
        z=((x[take]-w[k+'_mu'])/w[k+'_sd']).clip(-3,3)
        z=np.concatenate([np.ones((*z.shape[:2],1)),z],axis=-1)
        for a in out:out[a][take]=z@w[k+'_'+a]
    return out
if __name__=='__main__':fit()

