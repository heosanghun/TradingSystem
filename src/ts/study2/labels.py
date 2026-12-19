import numpy as np
import pandas as pd
from ts.eval.splits_rev3 import Standardizer


def node_features(close,volume,opened):
    price=close.where(opened).ffill()
    r=np.log(price).diff()
    q=volume.where(opened,0).rolling(24).sum()
    ratio=q/q.shift(24).replace(0,np.nan)
    channels=[r,np.log(price).diff(6),np.log(price).diff(24),r.rolling(24).std(),
              np.log(ratio.where(ratio>0)).fillna(0),opened.astype(float)]
    return np.stack([x.to_numpy(float) for x in channels],axis=-1)


def scale_nodes(features,train):
    scale=Standardizer.fit(features[train,:,:5])
    return np.concatenate((scale.transform(features[:,:,:5],5),features[:,:,5:]),axis=-1).astype("float32"),scale


def labels(close,low,fold,horizon=24,flat_quantile=1/3,risk_quantile=.90):
    """Only construct targets with a complete future inside their own interval."""
    close,low=np.asarray(close),np.asarray(low)
    ret=np.full(len(close),np.nan)
    drop=ret.copy()
    windows=np.lib.stride_tricks.sliding_window_view(low,horizon)
    for part in ("train","val","test"):
        i=fold.labeled(part,horizon)
        ret[i]=np.log(close[i+horizon]/close[i])
        drop[i]=np.maximum(0,1-windows[i+1].min(1)/close[i])
    train=fold.labeled("train",horizon)
    theta=float(np.quantile(abs(ret[train]),flat_quantile))
    risk=float(np.quantile(drop[train],risk_quantile))
    if not np.isfinite([theta,risk]).all():
        raise ValueError("missing label input")
    alpha=np.select([ret>theta,ret< -theta,np.isnan(ret)],[2,0,-1],default=1)
    crash=np.where(np.isnan(drop),-1,(drop>=risk).astype(int))
    return alpha,crash,theta,risk
