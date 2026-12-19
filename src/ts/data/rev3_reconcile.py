"""Verify R7 no-print hours against complete ID sequences, never create source candles."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from ts.data.seconds_fetcher import sha


def keys(month):
    return [month]+([f"{month}-{i:02d}" for i in range(13,32)] if month=="2023-03" else [])


def trade_hours(cache,raw,months):
    prev=None
    frames=[]
    rows=[]
    for month in months:
        for key in keys(month):
            path=cache/(key+".parquet")
            record=json.loads(path.with_suffix(".json").read_text())
            if (record["month"]!=key or record["id_gaps"] or record["duplicates"]
                or record["events"]!=record["last"]-record["first"]+1
                or (prev is not None and prev+1!=record["first"]) or sha(path)!=record["derived_sha256"]):
                raise ValueError("unverified trade sequence "+key)
            prev=record["last"]
            sec=pq.read_table(path).to_pandas()
            t=sec.time.to_numpy()
            if (np.diff(t)<=0).any() or sec.trades.sum()!=record["events"]:
                raise ValueError(key)
            frame=sec.groupby(t//3600,sort=False).agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum","trades":"sum","buy":"sum"})
            frame.index=pd.to_datetime(frame.index*3600,unit="s",utc=True)
            frames.append(frame)
            rows.append({k:record[k] for k in ("month","sha256","derived_sha256","first","last","events","observed","id_gaps")})
    actual=pd.concat(frames)
    grid=raw.loc[months[0]:].copy()
    if not actual.index.is_unique or len(actual.index.difference(grid.index)) or not actual.index.is_monotonic_increasing:
        raise ValueError("trade chronology")
    marks=actual.reindex(grid.index)
    absent=grid.close.isna()
    no_trade=marks.trades.isna()
    if (no_trade & grid.num_trades.fillna(0).gt(0)).any() or (absent & ~no_trade).any():
        raise ValueError("an absent candle does not correspond to no trades")
    conflicts={}
    for name,local,eps in (("close","close",1e-7),("open","open",1e-7),("high","high",1e-7),
                            ("low","low",1e-7),("volume","volume",1e-5),("trades","num_trades",0)):
        diff=(marks[name]-grid[local]).abs()>eps
        conflicts[name]=int(diff.sum())
    info=dict(inputs=rows,first=rows[0]["first"],last=prev,events=sum(r["events"] for r in rows),
              observed_seconds=sum(r["observed"] for r in rows),hours_with_trades=len(actual),
              absent_hours=list(map(str,grid.index[absent])),no_print_hours=list(map(str,grid.index[no_trade])),
              local_conflicts=conflicts)
    return marks,info


def closed_marks(raw,evidence):
    """Only in-memory R7 marks. Never change source files or pass a trading flag for a closure."""
    btc=raw.copy()
    if "inputs" in evidence:
        inputs=evidence["inputs"]
        if (not inputs or any(row["id_gaps"] or row["events"]!=row["last"]-row["first"]+1 for row in inputs)
                or any(a["last"]+1!=b["first"] for a,b in zip(inputs,inputs[1:]))
                or evidence["events"]!=evidence["last"]-evidence["first"]+1):
            raise ValueError("non-contiguous source ID evidence")
    closed=pd.DatetimeIndex(pd.to_datetime(evidence["no_print_hours"],utc=True))
    missing=btc.index[btc.close.isna()]
    if (len(missing.difference(closed)) or len(closed.difference(btc.index)) or
        btc.loc[closed,"num_trades"].fillna(0).gt(0).any() or not btc.index.is_unique):
        raise ValueError("unverified price gap")
    btc["tradable"]=~btc.index.isin(closed)
    last=btc.close.where(btc.tradable).ffill()
    if last.isna().any():
        raise ValueError("missing previous close")
    for name in ("open","high","low","close"):
        btc.loc[closed,name]=last.loc[closed]
    for name in ("volume","num_trades","quote_volume","taker_buy_base_vol","taker_buy_quote_vol"):
        if name in btc:
            btc.loc[closed,name]=0
    return btc
