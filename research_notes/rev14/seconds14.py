"""Use only public market data. Hold archives transiently and retain compact causal inputs."""
import hashlib, calendar, sys, zipfile, io, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.csv as ac
D=Path(__file__).resolve().parent
out=D/'results'
out.mkdir(exist_ok=True)
import http.client,ssl,re,threading,sys
HOST="data.binance.vision"
from urllib.parse import urlsplit
import os
proxy=urlsplit(os.environ.get("HTTPS_PROXY",""))
assert proxy.scheme=="http" and proxy.hostname in ("localhost","127.0.0.1","::1") and proxy.port
local=threading.local()
def restrict(event,args):
    if event=="socket.getaddrinfo" and args[0]!=proxy.hostname:raise PermissionError("unexpected host")
    if event=="http.client.connect" and (args[1]!=proxy.hostname or args[2]!=proxy.port or args[0]._tunnel_host!=HOST or args[0]._tunnel_port!=443):raise PermissionError("unexpected endpoint")
    if event=="subprocess.Popen":raise PermissionError("no subprocess")
sys.addaudithook(restrict)
def read_public(url):
    if not url.startswith(base) or not re.fullmatch(r'[A-Za-z0-9./_-]+',url[len(base):]):raise ValueError(url)
    if not hasattr(local,'conn'):
        local.conn=http.client.HTTPSConnection(proxy.hostname,proxy.port,timeout=45,context=ssl.create_default_context())
        local.conn.set_tunnel(HOST,443)
    c=local.conn
    try:
        c.request('GET',url[len('https://'+HOST):])
        response=c.getresponse()
        if response.status!=200:raise ValueError(response.status)
        return response.read()
    except Exception:
        c.close();raise
base='https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1s/'
def one(month):
    dest=out/(month+'.npz')
    if dest.exists():return
    name=f'BTCUSDT-1s-{month}'
    url=base+name+'.zip'
    for n in range(3):
        try:
            expected=read_public(url+'.CHECKSUM').decode().split()[0]
            blob=read_public(url)
            if hashlib.sha256(blob).hexdigest()!=expected:raise ValueError('checksum')
            break
        except PermissionError:raise
        except Exception as ex:
            if n==2:raise
            time.sleep(n+1)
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
if __name__=='__main__':
    months=pd.date_range('2024-08-01','2026-10-01',freq='MS').strftime('%Y-%m')
    with ThreadPoolExecutor(2) as pool:list(pool.map(one,months))
