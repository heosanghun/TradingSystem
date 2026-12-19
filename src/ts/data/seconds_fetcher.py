"""Read verified Binance spot archives in chunks; persist only the ten causal windows/hour."""
import hashlib
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

COLS=["high","low","close","volume","trades","buy"]


def download_month(directory,month,url):
    import requests
    directory=Path(directory)
    directory.mkdir(exist_ok=True,parents=True)
    path=directory/f"BTCUSDT-1s-{month}.zip"
    if not path.exists():
        response=requests.get(url+path.name+".CHECKSUM",timeout=30)
        response.raise_for_status()
        checksum=response.text.split()[0].lower()
        tmp=path.with_suffix(".zip.part")
        with requests.get(url+path.name,stream=True,timeout=(15,90)) as stream, tmp.open("wb") as out:
            stream.raise_for_status()
            for piece in stream.iter_content(1024*1024):
                out.write(piece)
        if sha(tmp)!=checksum:
            raise ValueError("archive checksum mismatch")
        Path(str(path)+".CHECKSUM").write_text(response.text,encoding="utf8")
        tmp.replace(path)
    return path


def sha(path):
    digest=hashlib.sha256()
    with open(path,"rb") as f:
        for buf in iter(lambda:f.read(4*1024**2),b""):
            digest.update(buf)
    return digest.hexdigest()


def timestamps(x):
    t=np.asarray(x,dtype=np.int64)
    if t.min()<10**12 or t.max()>=10**16:
        raise ValueError("expected ms or us")
    return t//(1000000 if t[0]>=10**15 else 1000)


def read_month(path,month,source="binance_vision",chunksize=500000):
    path=Path(path)
    checksum=Path(str(path)+".CHECKSUM").read_text().split()[0].lower()
    if sha(path)!=checksum:
        raise ValueError(f"bad checksum: {path.name}")
    start=pd.Timestamp(month+"-01",tz="UTC")
    end=start+pd.offsets.MonthBegin()
    base=int(start.timestamp())
    n=int(end.timestamp())-base
    buf=np.zeros((n,6),np.float64)
    buf[:,1]=np.inf
    seen=np.zeros(n,bool)
    previous=-1
    duplicates=0
    last_id=None
    trades=source=="spot_trades"
    if source not in ("spot_trades","binance_vision"):
        raise ValueError(source)
    with zipfile.ZipFile(path) as z:
        csv,=[x for x in z.namelist() if x.lower().endswith(".csv")]
        with z.open(csv) as inp:
            cols=[0,1,2,4,5] if trades else [0,2,3,4,5,8,9]
            skip=int(not inp.peek(1)[:1].isdigit())
            for df in pd.read_csv(inp,header=None,usecols=cols,skiprows=skip,chunksize=chunksize):
                t=timestamps(df[4 if trades else 0])-base
                if t[0]<previous or t.min()<0 or t.max()>=n or (np.diff(t)<0).any():
                    raise ValueError("nonchronological or out-of-month data")
                previous=t[-1]
                if trades:
                    ids=df[0].to_numpy(np.int64)
                    if (np.diff(ids)<=0).any() or (last_id is not None and ids[0]<=last_id):
                        raise ValueError("duplicate/unordered trades")
                    last_id=ids[-1]
                    prices=df[1].to_numpy(float)
                    sizes=df[2].to_numpy(float)
                    if df[5].dtype!=bool:
                        raise ValueError("buyer maker flag")
                    cuts=np.r_[0,np.flatnonzero(np.diff(t))+1]
                    stop=np.r_[cuts[1:],len(t)]
                    idx=t[cuts]
                    buf[idx,0]=np.maximum(buf[idx,0],np.maximum.reduceat(prices,cuts))
                    buf[idx,1]=np.minimum(buf[idx,1],np.minimum.reduceat(prices,cuts))
                    buf[idx,2]=prices[stop-1]
                    buf[idx,3]+=np.add.reduceat(sizes,cuts)
                    buf[idx,4]+=stop-cuts
                    buf[idx,5]+=np.add.reduceat(sizes*(~df[5].to_numpy()),cuts)
                else:
                    idx=t
                    duplicates+=int(seen[idx].sum()+(np.diff(idx)==0).sum())
                    if duplicates:
                        raise ValueError("duplicate candles")
                    buf[idx]=df[cols[1:]].to_numpy(float)
                seen[idx]=True
    data=buf[seen]
    if not len(data) or not np.isfinite(data).all() or (data[:,:3]<=0).any() or (data[:,3:]<0).any() or (data[:,5]>data[:,3]+1e-7).any():
        raise ValueError("invalid second candle")
    buf[~seen]=np.nan
    return buf,dict(month=month,expected=n,observed=int(seen.sum()),missing=int((~seen).sum()),
                    missing_rate=float(1-seen.mean()),duplicates=duplicates,source=source,sha256=checksum)


def features(bars,previous_close=None):
    high,low,close,vol,count,buy=bars.T
    valid=np.isfinite(close)
    prev=pd.Series(close).ffill().shift()
    if previous_close is not None:
        prev=prev.fillna(previous_close)
    prev=prev.to_numpy()
    ret=np.log(close/prev)
    ratio=np.divide(buy,vol,out=np.full(len(vol),.5),where=vol>0)
    logvol=np.log1p(vol)
    out=np.column_stack([ret,(high-low)/close,logvol,np.log1p(count),ratio,(2*ratio-1)*logvol])
    out[~valid]=[0,0,0,0,.5,0]
    out[~np.isfinite(out[:,0]),0]=0
    return out.astype("float32")


def extract_windows(x,decision_offsets,window=100,windows_per_bar=10,stride_sec=360,**kwargs):
    ends=np.asarray(decision_offsets,dtype=np.int64)[:,None]-np.arange(windows_per_bar)*stride_sec
    if ends.min()<window or ends.max()>len(x) or stride_sec<=0:
        raise ValueError("window outside data")
    indices=ends[:,:,None]+np.arange(-window,0)
    return x[indices].transpose(0,1,3,2),ends


def prepare_month(path,month,output,cfg,previous_close=None):
    import json
    bars,row=read_month(path,month,cfg["seconds"]["source"])
    x=features(bars,previous_close)
    windows,ends=extract_windows(x,np.arange(3600,len(x)+1,3600),**cfg["study3"]["input"])
    empty=np.flatnonzero(np.nansum(bars[:,4].reshape(-1,3600),axis=1)==0)
    row["no_print_hours"]=[str(pd.Timestamp(month+"-01",tz="UTC")+pd.Timedelta(hours=int(i))) for i in empty]
    row["last_close"]=float(bars[np.isfinite(bars[:,2]),2][-1])
    row["previous_close"]=previous_close
    output=Path(output)
    output.parent.mkdir(exist_ok=True,parents=True)
    tmp=output.with_suffix(".partial.npz")
    np.savez_compressed(tmp,windows=windows,ends=ends,metadata=json.dumps(row),config=cfg["sha256"])
    tmp.replace(output)
    return row


def measured_lob_windows(path,decisions,settings):
    """One subset at a time. Require a measured snapshot at every sampled second."""
    from ts.data.lob_processor import LOBWindowProcessor
    with np.load(path,allow_pickle=False) as raw:
        if str(raw["source"])!="measured_spot_l2":
            raise ValueError("expected measured spot L2")
        t=raw["time_ns"]
        if t.ndim!=1 or np.any(np.diff(t)<=0):
            raise ValueError("nonmonotonic snapshots")
        proc=LOBWindowProcessor()
        data=proc.compute_40_lob_features(*(raw[k] for k in
             ("bid_prices","bid_vols","ask_prices","ask_vols","trade_vols","trade_signs")))
    seconds=np.arange(-settings["window"],0)
    offsets=np.arange(settings["windows_per_bar"])*settings["stride_sec"]
    end=decisions.as_unit("ns").asi8[:,None,None]-(offsets[:,None]-seconds-1)*10**9
    idx=np.searchsorted(t,end,side="left")-1
    if (idx<0).any() or (t[idx]<end-10**9).any() or not np.isfinite(data[idx]).all():
        raise ValueError("no complete measured LOB coverage for this interval")
    return data[idx].transpose(0,1,3,2).astype("float32")


def measured_folds(directory,index,folds):
    """Use only a continuous run of complete folds. Never bridge a data gap with returns."""
    months=index.strftime("%Y-%m").to_numpy()
    available={p.stem:p for p in directory.glob("????-??.npz")}
    groups=[]
    for fold in folds:
        if set(months[fold.all])<=available.keys():
            if not groups or groups[-1][-1].number+1!=fold.number:
                groups.append([])
            groups[-1].append(fold)
    if not groups:
        raise FileNotFoundError("no train, validation and test fold with continuous L2")
    selection=max(groups,key=len)
    required=sorted(set(months[np.concatenate([f.all for f in selection])]))
    return selection,[available[key] for key in required]
