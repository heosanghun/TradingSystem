"""Offline research only. No API keys and no account access."""
from pathlib import Path
import sys,hashlib,json
D9=Path(__file__).resolve().parent
R=D9/'results'
R.mkdir(exist_ok=True)
V6=D9.parent/'rev6'
V8=D9.parent/'rev8'
sys.path.insert(0,str(V8))
from common8 import *
from mix import adjusted,envelopes,candidates
from policy import daily_budget
from hybrid import goal
sys.path.insert(0,str(V6))
import core as kd
def verify():
    check7()
    for base,file in [(V6,'lock.json'),(V8,'freeze.json')]:
        meta=json.loads((base/file).read_text())
        for rel,digest in meta.get('hashes',meta.get('files')).items():
            require(sha(base/rel)==digest,'changed '+str(rel))
    manifest=json.loads((V8/'results/inference.json').read_text())
    require(sha(V8/'results/scores.parquet')==manifest['scores'],'changed scores')
    return sha(D9/'design.json')

def paired(panel,contrasts,metric,days,draws=10000):
    # All predictions on the same day and all models move together.
    n=len(panel)
    require(n%24==0 and np.isfinite(panel.values).all(),'incomplete day')
    x=panel.to_numpy()
    trading=metric=='sharpe'
    if trading:x=np.c_[x,x*x]
    x=x.reshape(n//24,24,-1).sum(1)
    def calc(v):
        if not trading:return v/n
        s,q=np.split(v,2,axis=-1)
        sd=np.sqrt(np.maximum(0.,(q-s*s/n)/(n-1)))
        return np.divide(s*np.sqrt(8760)/n,sd,out=np.full_like(s,np.nan),where=sd>1e-12)
    est=calc(x.sum(0))
    rng=np.random.default_rng(91833+days)
    m=len(x)
    lens=np.minimum(days,m-np.arange(0,m,days))
    cumul=np.vstack([np.zeros(x.shape[1]),np.cumsum(np.vstack([x,x]),axis=0)])
    batches=[]
    for start in range(0,draws,250):
        idx=rng.integers(0,m,(min(250,draws-start),len(lens)))
        batches.append(calc((cumul[idx+lens]-cumul[idx]).sum(1)))
    v=np.vstack(batches)
    rows=[]
    for a,b in contrasts:
        i,j=panel.columns.get_indexer([a,b])
        require(min(i,j)>=0,'missing arm')
        sign=1 if trading else -1
        delta=sign*(est[i]-est[j]);z=sign*(v[:,i]-v[:,j]);z=z[np.isfinite(z)]
        lo,hi=np.quantile(z,[.025,.975]) if len(z)>.95*draws else (np.nan,np.nan)
        p=(1+(abs(z-delta)>=abs(delta)).sum())/(1+len(z)) if np.isfinite(lo) else 1.
        rows.append(dict(metric=metric,block=days,model=a,control=b,gain=delta,low=lo,high=hi,p=p,valid=len(z)))
    adj=0.
    for i,t in enumerate(sorted(rows,key=lambda q:q['p'])):
        adj=max(adj,min(1.,(len(rows)-i)*t['p']))
        t.update(holm=adj,pass_test=bool(t['low']>0 and adj<.05))
    return rows
def controls(panel,contrasts,metric):
    return pd.DataFrame([row for d in (30,7,60) for row in paired(panel,contrasts,metric,d)])

def concentration(r,index,group,tag):
    # group 0 means no exposure. Mark all residual dust below venue minimum at market.
    log=np.log1p(r);cs=np.r_[0.,np.cumsum(log)]
    gain=cs[2160:]-cs[:-2160];i=int(gain.argmax())
    ids=np.asarray(group,int)
    rows=[]
    for n in np.unique(ids):
        if n<=0:continue
        loc=np.flatnonzero(ids==n)
        rows.append([loc[0],loc[-1],log[loc].sum()])
    clusters=[]
    for start,end,g in rows:
        if clusters and start-clusters[-1][1]-1<=168:
            clusters[-1][1]=end;clusters[-1][2]+=g
        else:clusters.append([start,end,g])
    pos=np.maximum([a[2] for a in clusters],0.)
    share=pos/pos.sum() if pos.sum() else np.zeros(len(pos))
    effective=1/(share@share) if share.sum() else 0.
    without=lambda z:100*np.expm1(cs[-1]-z)
    info=dict(episodes=len(rows),clusters=len(clusters),winning_clusters=int((pos>0).sum()),effective_winners=effective,
        top_share_pct=100*share.max(initial=0),without_entry=without(max([a[2] for a in rows]+[0.])),
        without_cluster=without(pos.max(initial=0)),without_90d=without(gain[i]),
        start90=str(index[i]),end90=str(index[i+2159]))
    info['diversified']=bool(effective>=4 and info['top_share_pct']<=40 and min(info['without_cluster'],info['without_90d'])>0)
    if tag:
        pd.DataFrame([dict(start=index[a],end=index[b],gain_pct=100*np.expm1(c),positive_share_pct=100*h) for (a,b,c),h in zip(clusters,share)]).to_csv(R/(tag+'_clusters.csv'),index=False)
    return info
def episodes(exposed):
    active=np.asarray(exposed,bool)
    prev=np.r_[False,active[:-1]]
    return np.cumsum(active&~prev)*(active|prev)
