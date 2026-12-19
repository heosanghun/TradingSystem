"""Numeric teacher and common execution, in fraction units. No broker or live credentials."""
import numpy as np
import pandas as pd
from timeline import btc,FIRST,net,metrics


def load():
    def read(name):
        return pd.read_csv("results/"+name+".csv",index_col="utc",parse_dates=True)
    z=read("forecasts"); one=read("r1")
    if not z.index.equals(one.index) or not np.array_equal(z.fold,one.fold):
        raise ValueError("teacher alignment failed")
    z=z.join(one.drop(columns="fold"))
    z=z.join(pd.read_parquet("artifacts/inputs.parquet")[["hg_mean","degree"]])
    d=btc()
    prev=d.close.shift()
    tr=pd.concat([d.high-d.low,abs(d.high-prev),abs(d.low-prev)],axis=1).max(axis=1)
    z["dynamic"]=.0005+.1*tr.ewm(alpha=1/14,adjust=False).mean()/d.close
    return z


def target(z,kind="XGB_graph",source="r1",risk_scale=1.):
    # Fixed, bounded long-only rule. Lower expected downside raises the allocation.
    a=z[kind+"_alpha"]
    l=z[kind+"_risk"]
    signal=0. if source is None else z[source]
    score=(a-.0005-risk_scale*l)/(l+.0005)+signal
    return 1/(1+np.exp(-score.clip(-30,30)))


def main():
    all_z=load()
    w=pd.DataFrame(index=all_z.index)
    w["Cash"]=0.
    w["Hold"]=1.
    w["Quarter"]=.25
    w["PPO"]=(all_z.r1+1)/2
    w["Ridge"]=target(all_z,"Ridge",None)
    w["XGB"]=target(all_z,"XGB_raw",None)
    w["Graph"]=target(all_z,source=None)
    w["Teacher"]=target(all_z)
    w["Soft"]=target(all_z,source="soft_r1")
    w["HalfRisk"]=target(all_z,risk_scale=.5)
    w["DoubleRisk"]=target(all_z,risk_scale=2.)
    w["NoGraph"]=target(all_z,"XGB_raw")
    w.to_csv("results/weights.csv",index_label="utc")
    z=all_z.loc[FIRST:]
    w=w.loc[FIRST:]
    summary=[]
    for mode,c in [("fixed",.0005),("dynamic",z.dynamic.to_numpy()),("double",.001)]:
        returns=pd.DataFrame(index=z.index)
        for name in w:
            ret=net(z.index,z.r.to_numpy(),w[name].to_numpy(),c)
            returns[name]=ret
            summary.append(dict(cost=mode,model=name,exposure=w[name].mean(),**metrics(ret)))
        returns.to_csv("results/"+mode+".csv",index_label="utc")
    pd.DataFrame(summary).to_csv("results/performance.csv",index=False)
    example=z.iloc[0].to_dict()
    example.update(utc=str(z.index[0]),teacher=float(w.Teacher.iloc[0]))
    import json
    with open("results/example.json","w") as f: json.dump(example,f,indent=2)
    print(pd.DataFrame(summary).query("cost=='fixed'").round(4))


if __name__=="__main__": main()
