from itertools import combinations
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from ts.study2.causality import common_pair
from ts.study2.hypergraph import statistical_graph,propagation


def bh(p):
    p=np.asarray(p,float)
    order=np.argsort(p,kind="stable")
    ranked=p[order]*len(p)/np.arange(1,len(p)+1)
    out=np.empty_like(p)
    out[order]=np.minimum.accumulate(ranked[::-1])[::-1].clip(0,1)
    return out


def select(rows,h,rule="and_top5"):
    if not rows:
        return []
    corrected=bh([x[3] for x in rows])
    rank=sorted(range(len(rows)),key=lambda k:(-rows[k][4],rows[k][0],rows[k][1]))
    limit=int(np.ceil(len(rows)*h["te_top"]))
    selected=[]
    count={}
    if rule not in ("or","and_top5"):
        raise ValueError(rule)
    for r,k in enumerate(rank):
        dst=rows[k][1]
        good=corrected[k]<h["granger_fdr"]
        if rule=="or":
            keep=rows[k][3]<h["granger_fdr"] or r<limit
        else:
            keep=good and r<limit and count.get(dst,0)<h["top_in"]
        if keep:
            selected.append(rows[k])
            count[dst]=count.get(dst,0)+1
    return selected


def daily(close,opened,day,cfg):
    h=cfg["study2"]["hypergraph"]
    if not close.index.equals(opened.index) or not close.columns.equals(opened.columns):
        raise ValueError("mask mismatch")
    clock=pd.date_range(end=day,periods=h["window_bars"]+1,freq="h")[:-1]
    c=close.loc[clock].to_numpy(float)
    o=opened.loc[clock].to_numpy(bool)
    rows=[]
    with threadpool_limits(limits=1):
        for i,j in combinations(range(c.shape[1]),2):
            rows.extend(common_pair(c,o,i,j,h["min_common_bars"],h["granger_lag"],h["closed_lag"]))
        edges=select(rows,h,cfg["study2"]["edge_rule"])
        H,W,P=statistical_graph(list(close.columns),edges,h)
    if not np.allclose(P.sum(1),1):
        raise ValueError("invalid graph")
    return dict(H=H,W=W,P=P,assets=close.columns.to_numpy(dtype=str),
                edges=np.array(edges,float).reshape(-1,5),tested=len(rows))


def variant(graph,mode,day,seed):
    H,W=graph["H"],graph["W"]
    if mode=="random":
        H=np.random.default_rng(np.random.SeedSequence([int(pd.Timestamp(day).strftime("%Y%m%d")),seed])).permutation(H)
    elif mode=="uniform":
        W=np.eye(len(W))
    else:
        return graph["P"]
    return propagation(H,W)


def _setup_worker(close,opened,cfg,folder):
    global _graph_context
    _graph_context=close,opened,cfg,folder


def _write_day(day):
    import time
    close,opened,cfg,folder=_graph_context
    path=folder/f"{day.date()}.npz"
    start=time.monotonic()
    obj=daily(close,opened,day,cfg)
    tmp=path.with_suffix(".partial.npz")
    np.savez_compressed(tmp,**obj,seconds=time.monotonic()-start,config=cfg["sha256"])
    tmp.replace(path)
    return day


def generate_days(close,opened,cfg,folder,days):
    from concurrent.futures import ProcessPoolExecutor
    import os
    pending=[d for d in days if not (folder/f"{d.date()}.npz").exists()]
    if not pending:
        return
    workers=min(6,max(1,(os.cpu_count() or 2)//3),len(pending))
    with ProcessPoolExecutor(max_workers=workers,initializer=_setup_worker,
                             initargs=(close,opened,cfg,folder)) as pool:
        for i,day in enumerate(pool.map(_write_day,pending)):
            if i%10==0:
                print(f"graph {i+1}/{len(pending)} through {day.date()}",flush=True)
