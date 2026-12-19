"""Validation-only selection, targets in bp. Flat at gaps, turnover includes liquidation."""
import numpy as np
import pandas as pd
from pathlib import Path
from xgboost import XGBRegressor
from timeline import btc,targets,folds,net,groups,metrics,FIRST
from policy import load,target
from audit import interval

OUT=Path('results/revision')

def banded(index,w,width):
    first,_=groups(index)
    out=np.empty(len(w))
    for i,v in enumerate(w):
        out[i]=v if first[i] or abs(v-out[i-1])>=width else out[i-1]
    return out

def costs(z):
    return dict(fixed=.0005,double=.001,dynamic=z.dynamic.to_numpy())

def pnl(z,w,c):
    turn=-net(z.index,np.zeros(len(w)),w,1.)
    ret=net(z.index,z.r.to_numpy(),w,c)
    eq=np.r_[1.,np.cumprod(1+ret)]
    trough=np.argmin(eq/np.maximum.accumulate(eq))
    end=str(z.index[trough-1]+pd.Timedelta(hours=2)) if trough else ''
    return dict(turn=turn.sum(),fee_bp=(c*turn).sum()*1e4,exposure=w.mean(),
                trough=end,**metrics(ret))

def main():
    OUT.mkdir(exist_ok=True)
    d=btc()
    f=pd.read_parquet('artifacts/inputs.parquet')
    r=targets(d)
    valid=r.notna() & np.isfinite(f).all(axis=1)
    y=r.to_numpy()*1e4
    rows=[]
    for a,tr,va,te in folds(d.index,valid):
        idx=np.r_[va,te]
        pred=pd.DataFrame(dict(zero=0.,median=np.median(y[tr]),mean=y[tr].mean()),index=d.index[idx])
        for depth in (2,4):
            for kind in ('absoluteerror','squarederror'):
                model=XGBRegressor(n_estimators=80,max_depth=depth,learning_rate=.05,subsample=.8,
                    colsample_bytree=.85,min_child_weight=30,reg_lambda=10.,n_jobs=2,random_state=42,
                    tree_method='hist',objective='reg:'+kind)
                model.fit(f.to_numpy()[tr],y[tr])
                pred[kind+str(depth)]=model.predict(f.to_numpy()[idx])
        err=pred.iloc[:len(va)].sub(y[va],axis=0).abs().mean()
        chosen=err.idxmin()
        p=pred.iloc[len(va):].copy()
        p['selected']=p[chosen]
        p['choice']=chosen
        p['val_mae']=err.min()
        p['fold']=a.strftime('%Y%m')
        rows.append(p)
    p=pd.concat(rows)
    z=load().loc[FIRST:].copy()
    assert p.index.equals(z.index)
    p['graph']=z.XGB_graph_alpha*1e4
    p['raw']=z.XGB_raw_alpha*1e4
    p['ridge']=z.Ridge_alpha*1e4
    p['actual']=z.r*1e4
    p.to_csv(OUT/'alpha.csv',index_label='utc')
    summary=[]
    for key,g in [('all',p),*p.groupby('fold')]:
        for name in p.columns.difference(['fold','actual','choice','val_mae']):
            e=g[name]-g.actual
            summary.append([key,name,len(g),e.abs().mean(),np.sqrt((e**2).mean()),
                            *interval(e.abs()-(g['mean']-g.actual).abs())])
    scores=pd.DataFrame(summary,columns='fold model n mae rmse delta lo hi'.split())
    scores.to_csv(OUT/'alpha_scores.csv',index=False)
    print(scores.query("fold=='all'"))
    z['new_alpha']=p.selected/1e4
    z['new_risk']=z.XGB_graph_risk
    weights=pd.DataFrame(index=z.index)
    rows=[]
    for name,w in dict(Teacher=target(z),Selected=target(z,'new'),Quarter=pd.Series(.25,index=z.index)).items():
        for width in ([0] if name=='Quarter' else [0,1,2,5]):
            v=banded(z.index,w.to_numpy(),width/100)
            weights[name+str(width)]=v
            for mode,c in costs(z).items():
                rows.append(dict(model=name,band=width,cost=mode,**pnl(z,v,c)))
    weights.to_csv(OUT/'weights.csv',index_label='utc')
    report=pd.DataFrame(rows)
    report.to_csv(OUT/'costs.csv',index=False)
    print(report.query("cost=='fixed'")[['model','band','turn','pnl_pct','mdd_pct']])

if __name__=='__main__': main()
