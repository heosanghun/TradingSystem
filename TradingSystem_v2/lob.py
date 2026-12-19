"""Real Binance books only. All timestamps below are LOCAL receipt microseconds, UTC."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.csv as csv
from prior.lob_processor import LOBWindowProcessor

STEP=360_000_000
COLS=[f"{s}[{i}].{k}" for s in ("bids","asks") for k in ("price","amount") for i in range(10)]


def reads(file,cols):
    # Only keep a 90s buffer before each six-minute decision cut.
    chunks=[]
    for b in csv.open_csv(str(file),read_options=csv.ReadOptions(block_size=8<<20),
                          convert_options=csv.ConvertOptions(include_columns=["local_timestamp",*cols])):
        t=b.column("local_timestamp").to_numpy()
        mask=(t % STEP >= STEP-90_000_000)
        if mask.any():
            chunks.append(b.filter(mask).to_pandas())
    return pd.concat(chunks).sort_values("local_timestamp",kind="stable")


def extract(day,root=Path("data/l2"),output=Path("artifacts")):
    books=reads(root/f"book_snapshot_25_{day}_BTCUSDT.csv.gz",COLS)
    fills=reads(root/f"trades_{day}_BTCUSDT.csv.gz",["amount","side"])
    start=pd.Timestamp(day,tz="UTC").value//1000
    st=books.local_timestamp.to_numpy()
    tt=fills.local_timestamp.to_numpy()
    amt=fills.amount.to_numpy(float)
    if not fills.side.isin(["buy","sell"]).all() or (amt<0).any(): raise ValueError(day)
    sv=amt*np.where(fills.side=="buy",1.,-1.)
    sums=np.cumsum(np.stack([amt,sv],axis=1),axis=0)
    cumulative=np.vstack([[0.,0.],sums])[np.searchsorted(tt,st,side="left")]
    total,signed=np.diff(cumulative,axis=0,prepend=[[0.,0.]]).T
    sign=np.divide(signed,total,out=np.zeros_like(total),where=total>0).clip(-1,1)
    values=books[COLS].to_numpy(float)
    processor=LOBWindowProcessor()
    times=[]; X=[]; lag=[]
    for end in range(start+STEP,start+241*STEP,STEP):
        j=st.searchsorted(end,side="left")
        i=j-125
        if i<0 or st[i]<end-90_000_000 or end-st[j-1]>5_000_000: continue
        if np.diff(st[i:j]).max()>5_000_000: continue
        bid,bv,ask,av=np.split(values[i:j],4,axis=1)
        if (bid[:,0]>=ask[:,0]).any() or not np.isfinite(values[i:j]).all(): continue
        f=processor.compute_40_lob_features(bid,bv,ask,av,total[i:j].clip(0),sign[i:j])
        x=processor.zscore_window(f[-100:])
        if x.shape!=(40,100) or not np.isfinite(x).all(): raise ValueError(day)
        X.append(x);times.append(end);lag.append(end-st[j-1])
    np.savez_compressed(output/f"{day}.npz",X=X,t=times,lag=lag)
    return day,len(X)


if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    inv=pd.read_csv("data/l2_inventory.csv")
    days=sorted(set(inv.query("kind=='book'").day)&set(inv.query("kind=='trades'").day))
    with ProcessPoolExecutor(max_workers=3) as pool:
        for status in pool.map(extract,[d for d in days if not Path(f"artifacts/{d}.npz").exists()]):
            print(status,flush=True)
    audit=[]
    for day in days:
        z=np.load(f"artifacts/{day}.npz")
        audit.append([day,len(z["t"]),int((z["t"]%(10*STEP)==0).sum()),z["lag"].max()/1000])
    pd.DataFrame(audit,columns=["day","windows","hourly","max_lag_ms"]).to_csv("results/lob_days.csv",index=False)
