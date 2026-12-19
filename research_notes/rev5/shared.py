from pathlib import Path
import hashlib, json, sys
import pandas as pd
import numpy as np
HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
OUT.mkdir(exist_ok=True)
PREV=HERE.parent/'rev4_audit'
sys.path.insert(0,str(PREV))
from base import bars, ROOT, REV, RUN, CFG, A, score, split_folds
from policy import decisions
PLAN=json.loads((HERE/'plan.json').read_text('utf8'))
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def get_data():
    b=bars()
    later=pd.read_parquet(ROOT/'data/cache/p01_sources/confirmed_ohlcv.parquet')
    past=pd.read_csv(ROOT/'data/cache/p05_sources/BTCUSDT_1h.csv',index_col='timestamp_utc',parse_dates=True).loc[:'2020-07']
    prices=pd.concat([past.close,b.close,later.close])
    assert prices.index.is_unique and prices.index.is_monotonic_increasing
    assert later.index.equals(pd.date_range('2024-01-01','2026-10-31 23:00',freq='h',tz='UTC'))
    return b,later,prices

def reference(prices,index):
    result=np.round(decisions(prices,index)*2)/2
    assert np.isin(result,[0,.5,1]).all()
    return result

def size(base,z):
    if not np.isfinite(z).all() or z.abs().max()>1.00001: raise ValueError('bad signal')
    daily=z.rolling(24,min_periods=24).mean().clip(-1,0)
    a=daily.where(z.index.hour==23).ffill().fillna(0)
    result=base*(1+a.to_numpy())
    assert np.all((result>=0)&(result<=base)) and (np.diff(result,prepend=0)[z.index.hour!=23]==0).all()
    return result
