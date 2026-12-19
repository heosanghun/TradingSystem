"""Small policy trained directly on the value of executed actions. No teacher needed at inference."""
import sys,os,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
H=Path(__file__).resolve().parent;D=H.parent;R=H/'results'
sys.path.insert(0,str(D/'rev19'))
import offline
cfg=json.loads((H/'protocol.json').read_text(encoding='utf-8-sig'))
def soft(x):
    v=np.exp(x-x.max(axis=-1,keepdims=True))
    return v/v.sum(axis=-1,keepdims=True)
def objective(w,x,q,gross,cost):
    p=soft(x@w)
    value=(gross-cost)/20
    ev=(p*value).sum(1,keepdims=True)
    loss=-ev.mean()-np.mean(np.sum(q*np.log(p.clip(1e-30)),axis=1))+.01*(w*w).sum()
    grad=x.T@(p-q-p*(value-ev))/len(x)+.02*w
    return loss,grad
def test_gradient():
    rng=np.random.default_rng(205)
    x=rng.normal(size=(15,5));w=rng.normal(size=(5,5));d=rng.normal(size=w.shape)
    q=soft(rng.normal(size=(15,5)));g=rng.normal(size=q.shape);c=rng.random(q.shape)*3
    step=1e-6
    a,b=[objective(w+i*step*d,x,q,g,c)[0] for i in [1,-1]]
    grad=objective(w,x,q,g,c)[1]
    np.testing.assert_allclose((a-b)/(2*step),np.sum(grad*d),atol=1e-7)
    assert np.linalg.norm(grad-objective(w,x,q,g,0*c)[1])>1e-5
def fit(x,q,g,c):
    w=np.zeros((x.shape[1],5));m=0;v=0
    for i in range(1,151):
        loss,grad=objective(w,x,q,g,c)
        m=.9*m+.1*grad;v=.999*v+.001*grad**2
        w-=.015*m/(1-.9**i)/(np.sqrt(v/(1-.999**i))+1e-8)
    assert np.isfinite(w).all()
    return w,loss
def transform(x,mu,sd):
    return np.column_stack([np.ones(len(x)),np.clip((x-mu)/sd,-4,4)])
def train():
    from sklearn.ensemble import ExtraTreesRegressor
    if (H/'lock.json').exists():raise RuntimeError('Frozen. Use an isolated research directory to train again.')
    test_gradient()
    with np.load(R/'labels.npz') as a:
        x,l,A,valid,clock=[a[k] for k in ('X','hour','A','valid','clock')]
    gross=np.c_[np.zeros(len(x)),np.where(valid,A[...,0].mean(axis=0).clip(-100,100),-20)]
    cost=np.c_[np.zeros(len(x)),np.where(valid,A[...,1:].sum(-1).mean(axis=0),0)]
    index=pd.to_datetime(clock,unit='ns',utc=True)
    obs=index[l]+pd.Timedelta(hours=1);due=index[l+25]+pd.Timedelta(hours=1)
    oof=np.full((len(x),2,5),np.nan);audit=[];info=[];weights={}
    group=((obs-index[0])//pd.Timedelta(days=30)).to_numpy()
    for k in np.unique(group):
        rows=np.flatnonzero(group==k)
        cut=index[0]+pd.Timedelta(days=int(k*30))
        tr=np.flatnonzero(due<cut)
        if len(tr)<96:continue
        assert due[tr].max()<obs[rows].min() and not np.intersect1d(rows,tr).size
        y=np.column_stack([gross-cost,gross])
        teacher=ExtraTreesRegressor(n_estimators=96,max_features=.8,min_samples_leaf=12,random_state=302,n_jobs=1)
        teacher.fit(x[tr],y[tr]);oof[rows]=teacher.predict(x[rows]).reshape(-1,2,5)
        audit.append([cut,due[tr].max(),len(tr),len(rows),obs[rows].min()])
    rows=np.isfinite(oof).all((1,2));assert rows.any()
    times=pd.date_range('2021-10-01','2024-01-01',freq='QS',tz='UTC')
    for when in times:
        tr=np.flatnonzero(rows&(due<when))
        if len(tr)<96:continue
        key=when.strftime('%Y%m%d')
        mu=x[tr].mean(axis=0);sd=x[tr].std(axis=0).clip(1e-8)
        z=transform(x[tr],mu,sd);weights[key+'_mu']=mu;weights[key+'_sd']=sd
        for arm in cfg['arms'][:5]:
            c=np.zeros_like(cost[tr]) if arm=='gross' else cost[tr]
            g=gross[tr];q=soft((g-c)/10)
            t=soft(oof[tr,int(arm=='gross')]/10)
            if arm=='permuted':t=t[np.random.default_rng(415).permutation(len(tr))]
            if arm=='shifted':t=np.roll(t,len(tr)//2,axis=0)
            target=q if arm=='direct' else .5*(q+t)
            w,loss=fit(z,target,g,c);weights[key+'_'+arm]=w
            info.append([key,arm,len(tr),due[tr].max(),when,loss])
        assert due[tr].max()<when
    np.savez_compressed(R/'students.npz',**weights)
    pd.DataFrame(info,columns='key arm n last_label cutoff loss'.split()).to_csv(R/'training.csv',index=False)
    pd.DataFrame(audit,columns='cutoff last_label n predicted first_decision'.split()).to_csv(R/'teachers.csv',index=False)
    np.savez_compressed(R/'teacher_predictions.npz',oof=oof,net=gross-cost,cost=cost)
    print('OOF',sum(rows),'teachers',len(audit),'student fits',len(info),'final',info[-1][:3])
def policy(ix,u,arm):
    from labels14 import observed
    with np.load(R/'students.npz') as f:w=dict(f)
    keys=sorted(k[:8] for k in w if k.endswith('_mu'))
    stamps=pd.to_datetime(keys,utc=True)
    pos=stamps.searchsorted(ix,side='right')-1
    def decide(i,state):
        if pos[i]<0:return dict(student=0,key='cold',missing=True)
        key=keys[pos[i]]
        x=observed(u,i,state)
        z=transform(x[None,:],w[key+'_mu'],w[key+'_sd'])
        p=soft(z@w[key+'_'+arm])[0]
        assert np.isfinite(p).all()
        return dict(student=int(p.argmax()),key=key,missing=False,hold_prob=float(p[0]),max_prob=float(p.max()))
    return decide
if __name__=='__main__':train()

