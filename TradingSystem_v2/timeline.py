"""UTC indices are bar opens. Decide at +1h, observe next-open to following-open outcome at +2h."""
import numpy as np
import pandas as pd
from pathlib import Path

H=pd.Timedelta(hours=1)
START=pd.Timestamp("2020-10-01",tz="UTC")
FIRST=pd.Timestamp("2021-10-01",tz="UTC")
END=pd.Timestamp("2024-01-01",tz="UTC")
BURN=pd.Timestamp("2021-04-01",tz="UTC")


def btc():
    d=pd.read_parquet("data/btc.parquet")
    if not d.index.is_unique or not d.index.is_monotonic_increasing: raise ValueError("bad time axis")
    return d


def targets(d):
    t=d.index.to_series()
    r=d.open.shift(-2)/d.open.shift(-1)-1
    return r.where((t.shift(-2)-t==2*H)&(t.shift(-1)-t==H))


def folds(index,valid,burn=False):
    for a in pd.date_range(BURN if burn else FIRST,END,freq="3MS",inclusive="left"):
        b=a+pd.DateOffset(months=3)
        v=a-pd.DateOffset(months=3)
        start=max(START,a-pd.DateOffset(months=12))
        def segment(left,right):
            return np.flatnonzero((index>=left)&(index+2*H<right)&np.asarray(valid))
        train,val,test=segment(start,v),segment(v,a),segment(a,b)
        if not min(len(train),len(val),len(test)): raise ValueError("empty fold")
        yield a,train,val,test


def groups(index):
    # Force liquidation at gaps, including the embargo at quarter boundaries.
    gap=(index[1:]-index[:-1])!=H
    return np.r_[True,gap],np.r_[gap,True]


def net(index,y,w,cost):
    first,last=groups(index)
    prev=np.r_[0.,w[:-1]]
    prev[first]=0
    return y*w-cost*(np.abs(w-prev)+last*np.abs(w))


def metrics(ret):
    eq=np.r_[1.,np.cumprod(1+ret)]
    return dict(n=len(ret),pnl_pct=100*(eq[-1]-1),mdd_pct=100*(eq/np.maximum.accumulate(eq)-1).min(),
                sharpe=ret.mean()*np.sqrt(8760)/ret.std(ddof=1) if ret.std()>1e-12 else np.nan)
