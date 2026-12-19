"""Import Yllvar fx-historical-data, CC BY 4.0. Preserve raw files and a transformation log."""
import hashlib, shutil
from pathlib import Path
from local_input import INBOX
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parent
BASE='https://huggingface.co/datasets/Yllvar/fx-historical-data'
REV='4e694887c7f63d7e2c15a66aeebc4f45450cb381'
PAIRS={'EURUSD':'EURUSD=X','USDJPY':'JPY=X','GBPUSD':'GBPUSD=X','AUDUSD':'AUDUSD=X'}
def normalize(df):
    d=df.set_index('Time').rename(columns=str.lower)
    if d.index.tz is None or not d.index.is_unique or not d.index.is_monotonic_increasing:raise ValueError('timestamps')
    d.index=d.index.tz_convert('UTC')
    if not np.array_equal(d.index.as_unit('ms').asi8,d.timestamp_ms) or not (d.index.floor('h')==d.index).all():
        raise ValueError('UTC alignment')
    d=d.loc['2020-07':'2023-12',['open','high','low','close','volume']].copy()
    if len(d)<20000 or not np.isfinite(d).all().all() or d.volume.min()<0 or d.low.min()<=0:
        raise ValueError('short/malformed series')
    if (d.high<d[['open','close']].max(axis=1)).any() or (d.low>d[['open','close']].min(axis=1)).any():
        raise ValueError('OHLC')
    d.index.name='timestamp'
    return d
def main():
    dest=ROOT/'data/cross60'
    raw=dest/'raw'
    raw.mkdir(parents=True,exist_ok=True)
    rows=[]
    for pair,ticker in PAIRS.items():
        name=pair+'_H1.parquet'
        p=raw/name
        if not p.exists():shutil.copyfile(INBOX/name,p)
        df=pd.read_parquet(p)
        clean=normalize(df)
        source=f'{BASE}/blob/{REV}/{pair}/{name}'
        sha=hashlib.sha256(p.read_bytes()).hexdigest()
        clean.attrs=dict(source=source,raw_sha256=sha,resolution='1h',timestamp_semantics='bar_open',
                         attribution='Yllvar / fx-historical-data, Dukascopy via ForexSB, CC BY 4.0',
                         changes='UTC 2020-07 to 2023-12, lowercase OHLCV columns, no fills')
        clean.to_parquet(dest/(ticker.lower()+'_1h.parquet'))
        rows.append(dict(pair=pair,ticker=ticker,rows=len(df),retained=len(clean),first=clean.index[0],
                         last=clean.index[-1],sha256=sha,source=source))
    frame=pd.DataFrame(rows)
    frame.to_csv(dest/'fx.csv',index=False)
    print(frame[['pair','retained','first','last']])
if __name__=='__main__':main()
