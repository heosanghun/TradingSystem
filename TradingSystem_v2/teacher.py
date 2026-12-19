"""Chapter IV. Supervised alpha and expected negative-part loss, no generated text."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from timeline import btc,targets,folds,H,START,FIRST

NODES="btc eth bnb ltc xrp ada link dot trx bch".split()


def graph_features(r):
    """One overlapping hyperedge per anchor. Aggregate across incident edges of BTC."""
    day=r.index.normalize()
    values=np.full((len(r),5),np.nan)
    records=[]
    arr=r.to_numpy()
    for d in day[day>=START].unique():
        left,right=r.index.searchsorted([d-pd.Timedelta(days=60),d])
        corr=r.iloc[left:right].corr(min_periods=720).to_numpy(copy=True)
        if not np.isfinite(corr).all(): raise ValueError(d)
        np.fill_diagonal(corr,-np.inf)
        edges=np.c_[np.arange(len(corr)),np.argsort(-corr,axis=1,kind="stable")[:,:3]]
        e=edges[(edges==0).any(axis=1)]
        j=np.arange(right,r.index.searchsorted(d+pd.Timedelta(days=1)))
        pooled=arr[j][:,e].mean(axis=2)
        values[j]=np.c_[pooled.mean(axis=1),pooled.std(axis=1),pooled.min(axis=1),
                        pooled.max(axis=1),np.full(len(j),len(e))]
        for edge in edges:
            records.append([d,NODES[edge[0]],"|".join(NODES[k] for k in edge),
                            float(corr[edge[0],edge[1]]),int(0 in edge)])
    return pd.DataFrame(values,index=r.index,columns=["hg_mean","hg_sd","hg_min","hg_max","degree"]),records


def inputs(d):
    panel=pd.DataFrame({s:pd.read_parquet(f"data/{s}.parquet").close for s in NODES}).reindex(d.index)
    r=panel.pct_change(fill_method=None).where(d.index.to_series().diff().eq(H),axis=0)
    graph,edges=graph_features(r)
    pd.DataFrame(edges,columns=["utc","anchor","members","top_corr","btc"]).to_csv("results/edges.csv",index=False)
    base=pd.concat([r,r.rolling(6).sum().add_suffix("_6"),r.rolling(24).std().add_suffix("_sd")],axis=1)
    base["range"]=(d.high-d.low)/d.close
    base["volume_change"]=np.log1p(d.volume).diff()
    features=pd.concat([base,graph],axis=1)
    return features,base.shape[1]


def fit_predict(kind,x,y,tr,va,te):
    if kind=="Mean": return np.full(len(te),y[tr].mean()),"train mean",None
    options=[1.,100.] if kind=="Ridge" else [2,4]
    best=None
    for hp in options:
        if kind=="Ridge":
            model=make_pipeline(StandardScaler(),Ridge(alpha=hp))
        else:
            model=XGBRegressor(n_estimators=80,max_depth=hp,learning_rate=.05,subsample=.8,
                               colsample_bytree=.85,min_child_weight=30,reg_lambda=10.,
                               n_jobs=4,random_state=42,tree_method="hist",objective="reg:squarederror")
        model.fit(x[tr],y[tr]*10000)
        err=np.mean(abs(model.predict(x[va])/10000-y[va]))
        if best is None or err<best[0]: best=err,hp,model
    return best[2].predict(x[te])/10000,best[1],best[2]


def main(input_builder=inputs):
    d=btc()
    f,k=input_builder(d)
    f.to_parquet("artifacts/inputs.parquet")
    ret=targets(d)
    valid=np.isfinite(f).all(axis=1)&ret.notna()
    results=[];log=[];bounds=[]
    for a,tr,va,te in folds(d.index,valid,burn=True):
        key=a.strftime("%Y%m")
        bounds.append([a,*[v for ids in (tr,va,te) for v in (d.index[ids[0]],d.index[ids[-1]],len(ids))]])
        z=pd.DataFrame(dict(fold=key,r=ret.iloc[te],loss=(-ret.iloc[te]).clip(lower=0)))
        for kind in ("Mean","Ridge","XGB_raw","XGB_graph"):
            x=f.to_numpy()[:,:k if kind=="XGB_raw" else None]
            for target,y in (("alpha",ret),("risk",(-ret).clip(lower=0))):
                p,hp,model=fit_predict(kind,x,y.to_numpy(),tr,va,te)
                if target=="risk": p=np.maximum(p,0)
                z[kind+"_"+target]=p
                log.append([key,kind,target,hp])
                if kind.startswith("XGB"):
                    model.save_model(f"artifacts/{key}_{kind}_{target}.json")
        results.append(z)
        print(key,len(te),flush=True)
    pd.DataFrame(bounds,columns=["fold"]+[s+"_"+v for s in ("train","val","test") for v in ("start","last","n")]).to_csv("results/folds.csv",index=False)
    pd.DataFrame(log,columns=["fold","model","target","selection"]).to_csv("results/selection.csv",index=False)
    all_z=pd.concat(results)
    all_z.to_csv("results/forecasts.csv",index_label="utc")
    test=all_z.loc[FIRST:]
    scores=[]
    for kind in ("Mean","Ridge","XGB_raw","XGB_graph"):
        for fold,z in [("all",test),*test.groupby("fold")]:
            ea=z[kind+"_alpha"]-z.r
            er=z[kind+"_risk"]-z.loss
            scores.append([kind,fold,len(z),ea.abs().mean()*1e4,er.abs().mean()*1e4,
                           np.sqrt((ea**2).mean())*1e4,np.sqrt((er**2).mean())*1e4])
    table=pd.DataFrame(scores,columns="model fold n alpha_mae risk_mae alpha_rmse risk_rmse".split())
    table.to_csv("results/mae.csv",index=False)
    print(table.query("fold=='all'"))


if __name__=="__main__": main()
