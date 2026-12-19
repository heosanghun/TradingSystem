"""One shared decision and cost path for every learned strategy."""
import numpy as np
from ts.eval.backtester import CausalPortfolioBacktester


def execute(target, actions, band, initial=0.):
    a = np.asarray(actions,float)
    x = np.asarray(target,float)
    if x.ndim != 1 or not np.isfinite(x).all() or not np.all(np.diff(a)>0) or band < 0:
        raise ValueError("invalid policy")
    nearest = a[np.abs(x[:,None]-a).argmin(1)]
    result = np.empty_like(x)
    w = initial
    for t,v in enumerate(x):
        if abs(v-w)>band:
            w=nearest[t]
        result[t]=w
    return result


def simulate(frame, weights, cfg):
    c=cfg["cost"]
    if c["impact_cap"]!=0.02:
        raise ValueError("fixed by upstream backtester")
    if "tradable" in frame:
        weights=np.asarray(weights,float).copy()
        # Apply exchange availability at execution, never as a future input to the agent.
        for t in np.flatnonzero(~frame.tradable.to_numpy())[1 if not frame.tradable.iloc[0] else 0:]:
            weights[t-1]=weights[t-2] if t>=2 else 0.
    return CausalPortfolioBacktester(initial_capital=cfg["trading"]["capital"],
        phase2_fee_rate=c["fee"],phase2_atr_period=c["atr"],phase2_kappa=c["kappa"],
        phase2_eta=c["eta"]).run_decisions(frame,weights,phase=2)


def choose(frame, validation_targets, cfg):
    """Keys are risk coefficients. Select on validation only."""
    scores=[]
    bands=np.atleast_1d(cfg["exec"]["band"])
    for k,x in validation_targets.items():
        for b in bands:
            y=execute(x,cfg["trading"]["actions"],float(b))
            sr=simulate(frame,y,cfg).summary.sharpe
            if np.isfinite(sr):
                scores.append((sr,float(b),-float(k)))
    if not scores:
        raise ValueError("no finite validation score")
    sr,b,k=max(scores)
    return -k,b,float(sr)


def performance(frame,weights,cfg):
    r=simulate(frame,weights,cfg)
    m=r.summary.to_dict()
    m["cash"]=float(np.mean(r.weights==0))
    m["turnover"]=float(np.mean(np.abs(np.diff(r.weights,prepend=0.))))
    for i,a in enumerate(cfg["trading"]["actions"]):
        m[f"action_{i}"]=float(np.mean(r.weights==a))
    return m,r.bar_net_returns
