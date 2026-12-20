"""Prequential sizing, continuous action. Training uses only the paper sample.
Complete one-day round trips are labels, never features or test units."""
import os,sys,json
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
H=Path(__file__).resolve().parent
V=H.parent/'rev20'
R=H/'results'
sys.path.insert(0,str(V))
import run20 as old
import numpy as np,pandas as pd
e=old.e
ARMS=['kd','direct','permuted','shifted','risk','parent','rev20']
MODES=['standard','stress']
def features(u):
    p=pd.Series(u['spot'])
    r=np.log(p).diff()
    b=pd.Series(np.log(u['mark']/p))
    f=pd.Series(u['rates'])
    x={}
    for n in (6,24,72,168,720):
        sd=r.rolling(n,min_periods=3).std().clip(lower=.0005)
        x['trend'+str(n)]=np.log(p/p.shift(n))/(sd*np.sqrt(n))
        x['vol'+str(n)]=np.log(sd/.005)
        x['offhigh'+str(n)]=np.log(p/p.rolling(n,min_periods=1).max())/(sd*np.sqrt(n))
    x['basis']=b*1e3
    x['basis_day']=b.rolling(24,min_periods=1).mean()*1e3
    x['funding']=f.rolling(168,min_periods=1).sum()*1000
    x['relative']=x['vol24']-x['vol168']
    X=pd.DataFrame(x).fillna(0).clip(-4,4).to_numpy()
    assert np.isfinite(X).all()
    return X
def label(i,u,mode):
    # Start flat at the close of i, buy at i+1, liquidate during i+24.
    lag,rate,imp=(1,.05,.0003) if mode=='standard' else (5,.025,.0006)
    cash=100000.;lots=0;avg=0.;logs=[]
    for j,target in [(i+1,.75),(i+24,0.)]:
        px=u['spot'][j-1]
        lots,avg,cash=e.spot_step(j,u['tape'],target,cash+lots*1e-5*px,px,lots,avg,cash,lag,rate,imp,logs)
        if target and not lots:return np.nan
    if lots*1e-5*u['spot'][j]>=10:return np.nan
    return 1e4*((cash+lots*1e-5*u['spot'][j])/1e5-1)
def design(x,mu,sd):
    return np.column_stack([np.ones(len(x)),np.clip((x-mu)/sd,-3,3)])
def train():
    from sklearn.ensemble import ExtraTreesRegressor
    if (H/'seal.json').exists():raise RuntimeError('sealed')
    old.check()
    R.mkdir(exist_ok=True)
    ix,u=e.load_data('paper')
    ids=np.arange(5,len(ix)-24,6)
    net=np.array([[label(i,u,m) for m in MODES]for i in ids])
    ok=np.isfinite(net).all(1)
    ids=ids[ok];net=net[ok]
    obs=ix[ids]+pd.Timedelta(hours=1)
    due=obs+pd.Timedelta(hours=24)
    x=features(u)[ids]
    # Bound extreme-day influence and use the less favorable net executable outcome.
    y=np.tanh(net.min(1)/160.)
    teach=np.full(len(y),np.nan);audit=[];w={}
    for cut in pd.date_range('2021-11-01','2024-01-01',tz='UTC',freq='MS'):
        tr=due<cut
        val=(obs>=cut)&(obs<cut+pd.offsets.MonthBegin(1))
        if tr.sum()>=100 and val.any():
            reg=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=24,max_features=.65,random_state=2101,n_jobs=1)
            reg.fit(x[tr],y[tr]);teach[val]=reg.predict(x[val])
            assert due[tr].max()<cut<=obs[val].min()
            audit.append(['teacher',cut,tr.sum(),due[tr].max()])
        if cut.month not in [1,4,7,10]:continue
        use=tr & np.isfinite(teach)
        if use.sum()<100:continue
        assert due[use].max()<cut
        audit.append(['student',cut,use.sum(),due[use].max()])
        k=cut.strftime('%Y%m%d')
        mu=w[k+'_mu']=x[use].mean(0)
        sd=w[k+'_sd']=x[use].std(0).clip(.01)
        Z=design(x[use],mu,sd)
        # Same schedule, features, penalty and data across all four students.
        T=teach[use];Y=y[use]
        for arm,t in zip(ARMS[:4],[T,Y,np.random.default_rng(2102).permutation(T),np.roll(T,len(T)//2)]):
            target=.35*Y+.65*t
            w[k+'_'+arm]=np.linalg.solve(Z.T@Z+len(Z)*np.diag([.02]+[.25]*x.shape[1]),Z.T@target)
    np.savez_compressed(R/'students.npz',**w)
    pd.DataFrame(audit,columns=['stage','cut','rows','latest_label']).to_csv(R/'fit.csv',index=False)
    pd.DataFrame(dict(observed=obs,mature=due,standard=net[:,0],stress=net[:,1],target=y,teacher=teach)).to_csv(R/'labels.csv',index=False)
    print(len(ids),'round trips, OOF',sum(np.isfinite(teach)),audit[-1])
def signals(ix,u):
    X=features(u)
    with np.load(R/'students.npz') as d:w=dict(d)
    out=pd.DataFrame(0.,index=ix,columns=ARMS[:4])
    for key in sorted(k[:8] for k in w if k.endswith('_mu')):
        mask=ix>=pd.Timestamp(key,tz='UTC')
        if mask.any():
            z=design(X[mask],w[key+'_mu'],w[key+'_sd'])
            for a in out:out.loc[mask,a]=z@w[key+'_'+a]
    return out
def targets(ix,u,mode,scores,arm,voltarget=.80,amplitude=.20,rule="vol",beta=.25,gamma=.2,center=False):
    # Once per UTC day, with a mandatory refresh on entry. Parent zero is binding.
    parent=u[mode+'_parent']
    px=pd.Series(u['spot'])
    vol=np.log(px).diff().rolling(168,min_periods=24).std()*np.sqrt(8760)
    mult=np.clip(voltarget/vol.fillna(voltarget).clip(lower=1e-12).values,.65,1.25)
    def trend(n):
        return np.tanh(np.log(px/px.shift(n)).fillna(0).values/(.005*np.sqrt(n)))
    if rule=='base':mult=np.ones(len(ix))
    if rule=='follow':mult=1+.20*trend(168)
    if rule=='pullback':mult=1-.20*trend(72)
    if rule=='dip':mult=1-.20*trend(24)
    if rule=='breadth':mult=1+.25*np.sign(.50-parent)
    if rule=='slope':mult=1+.25*np.sign(parent-.50)
    if rule=='guard':mult=np.where(trend(168)<-.60,.65,1.05)
    if rule=='breakout':mult=1+.20*trend(24)
    if rule=='long':mult=1+.20*trend(720)
    if rule=='blend':
        # Fade recent run-up and respect strength of the parent. No leverage.
        mult=1+beta*np.sign(parent-.50)-gamma*trend(72)
    s=scores[arm].values if arm in scores else np.zeros(len(px))
    if center and arm in scores:
        s=s-pd.Series(s).shift(1).rolling(24*30,min_periods=24).mean().fillna(0.).values
    exposure=mult*(1+amplitude*np.tanh(s/.15))
    fresh=((ix.hour==23)|((parent>0)&(np.r_[0,parent[:-1]]<=0)))
    ind=np.maximum.accumulate(np.where(fresh,np.arange(len(ix)),0))
    return np.minimum(.90,parent*exposure[ind])
if __name__=='__main__':train()

