"""Research only. Inputs are observations through the current closed bar."""
import numpy as np
import pandas as pd

def latch(enter,exit_):
    state=pd.Series(np.nan,index=enter.index)
    state.loc[enter]=1.
    state.loc[exit_]=0.
    return state.ffill().eq(1.)

def daily_budget(close):
    """P61 gate and annual volatility budget already specified in trend_entry_student.py."""
    if not close.index.is_monotonic_increasing or not close.index.is_unique or (close.dropna()<=0).any():
        raise ValueError("unusable daily history")
    r=np.log(close)
    sd=r.diff().rolling(30).std()
    prev=close.shift()
    bull=(close>close.rolling(200).mean()) & (r.diff(30)>0)
    channel=latch(close>prev.rolling(55).max(),close<prev.rolling(20).min())
    base=latch(bull & channel,~bull)
    trend=latch(base & (r.diff(7)>1.645*sd*np.sqrt(7)),~base)
    new_low=close<prev.rolling(20).min()
    phase=new_low.cumsum()
    crossed=(phase>0)&(~new_low)&(close>prev.rolling(10).max())
    first=crossed & (crossed.groupby(phase).cumsum()==1)
    recovery=latch(first & (close>close.rolling(50).mean()),close<prev.rolling(5).min())
    cap=(.25/(sd*np.sqrt(365)).clip(lower=1e-6)).clip(upper=1)
    return cap.where(trend|recovery,0.).fillna(0.)

def decisions(history, index, scores=None):
    """Only size a position after UTC day-end. Apply the target NEXT bar."""
    if str(index.tz)!='UTC' or not index.equals(pd.date_range(index[0],index[-1],freq='h')):
        raise ValueError('expected continuous UTC timestamps')
    at=index[index.hour==23]
    close=history.loc[:index[-1]]
    close=close[close.index.hour==23].asfreq('D')
    daily=daily_budget(close).loc[at]
    if scores is not None:
        if not scores.index.equals(index) or not np.isfinite(scores).all() or scores.abs().max()>1:
            raise ValueError('unmatched scores')
        # Fixed risk-only overlay. Negative 24h mean scales exposure down, never shorts.
        avg=scores.rolling(24,min_periods=24).mean().loc[at]
        daily=daily*(1+avg.clip(-1,0)).fillna(0)
    return daily.reindex(index).ffill().fillna(0).to_numpy()
