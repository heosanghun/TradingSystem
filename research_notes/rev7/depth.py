"""Estimate slippage ladders using preceding first-of-month L2 samples only."""
from pathlib import Path
import gzip
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
levels=[1000,10000,50000,100000,250000,500000,1000000]
def sample(path):
    stamp=pd.Timestamp(path.name[17:27],tz='UTC')
    t=int(stamp.timestamp()*1000000)
    rows=[];prev=-1
    with gzip.open(path,'rb') as f:
        header=f.readline().decode('utf8').strip().split(',')
        assert len(header)==104 and header[4:8]==['asks[0].price','asks[0].amount','bids[0].price','bids[0].amount']
        for line in f:
            vals=line.split(b',',4)
            u=(int(vals[2])-t)//1000000
            if u>=3600:break
            if u<0 or u//30<=prev:continue
            v=np.fromstring(vals[4].strip().replace(b',,',b',nan,'),sep=',')
            if len(v)!=100 or not np.isfinite(v).all():continue
            v=v.reshape(25,4);mid=(v[0,0]+v[0,2])/2
            if v[0,0]<v[0,2] or np.any(v<=0):continue
            prev=u//30
            for side,col,sgn in [('buy',0,1),('sell',2,-1)]:
                px=v[:,col];qty=v[:,col+1];cum=np.cumsum(qty)
                for n in levels:
                    amount=n/mid
                    if cum[-1]<amount:
                        cost=np.nan
                    else:
                        fill=np.minimum(qty,np.maximum(0,amount-np.r_[0,cum[:-1]]))
                        cost=max(0,sgn*(fill@px/n-1)*1e4)
                    rows.append([str(stamp.date()),u,side,n,cost])
    return rows
if __name__=='__main__':
    src=ROOT/'TradingSystem_v2/data/l2'
    paths=sorted(src.glob('book_snapshot_25_*BTCUSDT.csv.gz'))
    rows=[]
    for p in paths:rows.extend(sample(p))
    frame=pd.DataFrame(rows,columns=['date','second','side','usd','bps'])
    print(frame.date.nunique(),len(frame),frame.groupby('usd').bps.agg(['count','median','max']))
    assert frame.date.nunique()==39
    frame.to_csv(D/'depth.csv',index=False)
