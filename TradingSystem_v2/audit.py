"""Paired day-block intervals and label-free controls; exploratory, no independent hold-out claim."""
from pathlib import Path
import pandas as pd
import numpy as np
from policy import load,target
from timeline import FIRST,H,folds


def interval(diff):
    # Calendar day pairs kept together; variable block sizes included in denominator.
    d=diff.groupby(diff.index.normalize()).agg(["sum","count"])
    rand=np.random.default_rng(42)
    draws=rand.integers(0,len(d),(2000,len(d)))
    x=d["sum"].to_numpy()[draws].sum(1)/d["count"].to_numpy()[draws].sum(1)
    return [diff.mean(),*np.quantile(x,[.025,.975])]


def main():
    z=load().loc[FIRST:]
    arms=["00","10","01","11"]
    contrasts={
        "news_only":z.ce_10-z.ce_00,"attention_only":z.ce_01-z.ce_00,
        "joint":z.ce_11-z.ce_00,"interaction":z.ce_11-z.ce_10-z.ce_01+z.ce_00,
        "risk_graph_vs_mean":1e4*((z.XGB_graph_risk-z.loss).abs()-(z.Mean_risk-z.loss).abs()),
        "risk_graph_vs_raw":1e4*((z.XGB_graph_risk-z.loss).abs()-(z.XGB_raw_risk-z.loss).abs()),
        "alpha_graph_vs_mean":1e4*((z.XGB_graph_alpha-z.r).abs()-(z.Mean_alpha-z.r).abs()),
        "alpha_graph_vs_raw":1e4*((z.XGB_graph_alpha-z.r).abs()-(z.XGB_raw_alpha-z.r).abs())}
    a=pd.read_csv("results/student_predictions.csv",parse_dates=["utc"])
    hourly=a.groupby(["arm","utc"]).agg(ce=("ce","mean"),distance=("distance","mean"),correct=("correct","mean"),
                                       allocation=("w","mean"),teacher=("teacher","first"),label=("label","first"))
    for name in ("full","split"):
        for m in ("ce","correct","distance"):
            contrasts[name+"_"+m]=hourly.loc[name,m]-hourly.loc["task",m]
    estimates=pd.DataFrame({name:interval(v) for name,v in contrasts.items()},index=["mean","lo","hi"]).T
    estimates.to_csv("results/intervals.csv")
    print(estimates)
    # Constant control uses only hourly windows from each student's training period.
    meta=load()
    idx=pd.DatetimeIndex(np.concatenate([pd.to_datetime(np.load(f"artifacts/{d}.npz")["t"],unit="us")
                       for d in pd.read_csv("results/lob_days.csv").day]),tz="UTC")
    idx=idx[idx.minute==0]-H
    meta=meta.loc[idx[idx.isin(meta.index)]]
    rows=[]
    for key,tr,va,te in folds(meta.index,np.ones(len(meta),bool)):
        train=meta.iloc[tr];test=meta.iloc[te]
        labels=lambda y: np.where(y>.0005,2,np.where(y<-.0005,0,1))
        prior=np.bincount(labels(train.r),minlength=3)+1
        prior=prior/prior.sum()
        blind=np.median(target(train))
        for t,label,w in zip(test.index,labels(test.r),target(test)):
            rows.append([t,-np.log(prior[label]),int(prior.argmax()==label),abs(w-blind),blind])
    naive=pd.DataFrame(rows,columns="utc ce correct distance allocation".split()).set_index("utc")
    assert naive.index.equals(hourly.loc["split"].index)
    naive.to_csv("results/student_constant.csv")
    print("constant",naive.mean())
    print("zero",1e4*z.r.abs().mean(),1e4*z.loss.mean(),1e4*np.sqrt((z.r**2).mean()),1e4*np.sqrt((z.loss**2).mean()))
    print("class",z.label.value_counts(normalize=True),z.regime.value_counts(normalize=True))
    print("by seed",a.query("arm=='split'").groupby("seed").correct.mean())
    assert z.index.is_unique and (z.filter(regex="^p[0-4]$").sum(axis=1)-1).abs().max()<1e-5
    first=pd.read_csv("artifacts/r1_first.csv") if Path("artifacts/r1_first.csv").exists() else None
    if first is not None: print("repeat diff",abs(first.r1.to_numpy()-load().r1.to_numpy()).max())


if __name__=="__main__": main()
