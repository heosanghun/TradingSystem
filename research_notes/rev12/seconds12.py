"""Use only public market data. Hold archives transiently and retain compact causal inputs."""
import hashlib, calendar, sys, zipfile, io, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.csv as ac
D=Path(__file__).resolve().parent
out=D/'results'
def one(month):
    dest=out/(month+'.npz')
    if dest.exists():return
    name=f'BTCUSDT-1s-{month}'
    blob=(D/f'public/second-{month}.zip').read_bytes()
    expected=(D/f'public/second-{month}.sha256').read_text()
    assert hashlib.sha256(blob).hexdigest()==expected
    try:
        start=int(pd.Timestamp(month+'-01',tz='UTC').timestamp())
        days=calendar.monthrange(*map(int,month.split('-')))[1]
        count=days*86400
        raw=np.zeros((count,7),float);seen=np.zeros(count,bool)
        col=['f0','f2','f3','f4','f5','f7','f8','f9']
        with zipfile.ZipFile(io.BytesIO(blob)) as z,z.open(name+'.csv') as f:
            stream=ac.open_csv(f,read_options=ac.ReadOptions(autogenerate_column_names=True,block_size=4*1024*1024),
                                convert_options=ac.ConvertOptions(include_columns=col))
            for batch in stream:
                idx=batch[0].to_numpy()//(1000 if month<'2025' else 1000000)-start
                if idx.min()<0 or idx.max()>=count or np.any(np.diff(idx)<=0) or seen[idx].any():raise ValueError('Clock error')
                seen[idx]=True
                raw[idx]=np.column_stack([batch[i].to_numpy() for i in range(1,8)])
        close=pd.Series(np.where(seen,raw[:,2],np.nan)).ffill().to_numpy()
        if np.isnan(close[3599::3600]).any():raise ValueError('No first hour close')
        ids=np.arange(3600,count+1,3600)[:,None]+np.arange(-100,0)
        hi,lo,last,v,quote,trades,buy=raw[ids].transpose(2,0,1)
        with np.errstate(divide='ignore',invalid='ignore'):
            lg=np.log1p(v)
            frac=np.divide(buy,v,out=np.full_like(v,.5),where=v>0)
            x=np.stack([np.log(last/close[ids-1]),(hi-lo)/last,lg,np.log1p(trades),frac,(2*frac-1)*lg],axis=-1)
            x[~seen[ids]]=[0,0,0,0,.5,0]
        if not np.isfinite(x).all():raise ValueError('Bad features')
        totals=raw.reshape(days*24,60,60,7)[:,:,:,3:5].sum(axis=2)
        tmp=dest.with_suffix('.tmp')
        with tmp.open('wb') as h:np.savez_compressed(h,windows=x.transpose(0,2,1).astype('float32'),minute=totals,close=close[3599::3600],sha=expected,missing=int((~seen).sum()))
        tmp.replace(dest)
        print(month,'validated',len(x),flush=True)
    except Exception:raise
if __name__=='__main__':one('2026-11')
