"""Retrieve only public, completed BTC/USDT hourly bars. No authentication or orders."""
from pathlib import Path
import datetime as dt, json, urllib.parse, urllib.request
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent
DIR=D/'feed'
FIRST=pd.Timestamp('2026-11-01',tz='UTC')
STOP=pd.Timestamp('2027-12-20',tz='UTC')
H=pd.Timedelta(hours=1)
COLS=['open','high','low','close','volume']
ENDPOINT='https://data-api.binance.vision/api/v3/klines'
def fetch(start,last):
    params=dict(symbol='BTCUSDT',interval='1h',startTime=int(start.timestamp()*1000),endTime=int(last.timestamp()*1000),limit=1000)
    with urllib.request.urlopen(ENDPOINT+'?'+urllib.parse.urlencode(params),timeout=12) as src:
        rows=json.load(src)
    if not isinstance(rows,list) or not rows:raise ValueError("No bars")
    index=pd.to_datetime([r[0] for r in rows],unit='ms',utc=True)
    if any(r[6]!=r[0]+3599999 for r in rows):raise ValueError('Not hourly')
    return pd.DataFrame([r[1:6] for r in rows],index=index,columns=COLS,dtype=float)
def validate(x):
    if len(x)==0 or not x.index.equals(pd.date_range(x.index[0],x.index[-1],freq='h')):raise ValueError('Missing/duplicate timestamps')
    if not np.isfinite(x.values).all() or (x<=0).any().any():raise ValueError('Missing or non-positive price/volume')
    if (x.high<x[['low','open','close']].max(axis=1)).any() or (x.low>x[['open','close']].min(axis=1)).any():raise ValueError('Bad candle')
def update(folder,now,read=fetch):
    last=min(now.floor('h'),STOP)-H
    folder.mkdir(exist_ok=True)
    files=sorted(folder.glob('*.parquet'))
    start=FIRST
    for file in files:
        part=pd.read_parquet(file)
        validate(part)
        if part.index[0]!=start or part.index[-1]>last:raise ValueError('Invalid input archive')
        start=part.index[-1]+H
    while start<=last:
        end=min(start+999*H,last)
        x=read(start,end)
        validate(x)
        if x.index[0]!=start or x.index[-1]!=end:raise ValueError('Partial response')
        dest=folder/(start.strftime('%Y%m%d%H')+'.parquet')
        with dest.open('xb') as fh:x.to_parquet(fh)
        start=end+H
    print('Closed bars through',last)
if __name__=='__main__':
    update(DIR,pd.Timestamp.now('UTC'))
