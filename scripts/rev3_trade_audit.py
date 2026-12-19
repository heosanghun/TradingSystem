"""Independent input audit: sum verified Spot trades into observed seconds only."""
from pathlib import Path
import argparse, concurrent.futures, hashlib, json, time, zipfile
import numpy as np
import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.parquet as pq
from datetime import datetime, timezone
from calendar import monthrange

COLS="id price size quote time maker match".split()


def audit(pair):
    src,directory=pair
    month=src.stem.removeprefix("BTCUSDT-trades-")
    marker=directory/(month+".json")
    dest=directory/(month+".parquet")
    digest=Path(str(src)+".CHECKSUM").read_text().split()[0].lower()
    if marker.exists() and dest.exists() and json.loads(marker.read_text())["sha256"]==digest:
        return "existing "+month
    start=time.monotonic()
    with src.open("rb") as file:
        if hashlib.file_digest(file,"sha256").hexdigest()!=digest:
            raise ValueError(str(src)+" checksum")
    y,m,*days=map(int,month.split("-"))
    base=int(datetime(y,m,days[0] if days else 1,tzinfo=timezone.utc).timestamp())
    n=86400*(1 if days else monthrange(y,m)[1])
    op=np.zeros(n)
    high=np.zeros(n)
    low=np.full(n,np.inf)
    close=np.zeros(n)
    vol=np.zeros(n)
    count=np.zeros(n,np.int64)
    buy=np.zeros(n)
    first=last=None
    prev=-1
    gaps=0
    gap_info=[]
    events=0
    with zipfile.ZipFile(src) as z:
        members=[v for v in z.infolist() if v.filename.endswith(".csv")]
        if len({(Path(v.filename).name,v.file_size,v.CRC) for v in members})!=1:
            raise ValueError("conflicting archive members "+src.name)
        member=members[0]
        with z.open(member) as f:
            reader=csv.open_csv(f,read_options=csv.ReadOptions(column_names=COLS,block_size=8<<20),
               convert_options=csv.ConvertOptions(include_columns=["id","price","size","time","maker"],
               column_types={"id":pa.int64(),"price":pa.float64(),"size":pa.float64(),"time":pa.int64(),"maker":pa.bool_()}))
            for batch in reader:
                ids,p,q,stamp,maker=[col.to_numpy(zero_copy_only=False) for col in batch.columns]
                if not len(ids):
                    continue
                if first is None:
                    first=int(ids[0])
                t=stamp//1000-base
                if t[0]<0 or t[0]<prev or t[-1]>=n or np.any(t[1:]<t[:-1]):
                    raise ValueError("time range or order "+month)
                if not np.all(np.isfinite(p)&np.isfinite(q)&(p>0)&(q>=0)):
                    raise ValueError("price or quantity "+month)
                mismatch=np.flatnonzero(np.diff(ids)!=1)+1
                if last is not None and last+1!=ids[0]:
                    mismatch=np.r_[0,mismatch]
                for j in mismatch:
                    before=last if j==0 else int(ids[j-1])
                    if int(ids[j])<=before:
                        raise ValueError("duplicate or out of order trades "+month)
                    gaps+=int(ids[j])-before-1
                    if len(gap_info)<12:
                        gap_info.append([before,int(ids[j]),int(t[j])+base])
                starts=np.r_[0,np.flatnonzero(t[1:]!=t[:-1])+1]
                stops=np.r_[starts[1:],len(t)]
                ix=t[starts]
                op[ix]=np.where(count[ix]==0,p[starts],op[ix])
                high[ix]=np.maximum(high[ix],np.maximum.reduceat(p,starts))
                low[ix]=np.minimum(low[ix],np.minimum.reduceat(p,starts))
                close[ix]=p[stops-1]
                vol[ix]+=np.add.reduceat(q,starts)
                count[ix]+=stops-starts
                buy[ix]+=np.add.reduceat(q*(~maker),starts)
                last=int(ids[-1])
                prev=int(t[-1])
                events+=len(ids)
    if first is None or last-first+1!=events+gaps or count.sum()!=events:
        raise ValueError("event count "+month)
    ix=np.flatnonzero(count)
    empty=np.flatnonzero(count.reshape(-1,3600).sum(axis=1)==0)
    no_hours=[datetime.fromtimestamp(base+int(i)*3600,timezone.utc).isoformat(" ") for i in empty]
    output=pa.table({"time":base+ix,"open":op[ix],"high":high[ix],"low":low[ix],
              "close":close[ix],"volume":vol[ix],"trades":count[ix],"buy":buy[ix]})
    tmp=dest.with_suffix(".parquet.part")
    pq.write_table(output,tmp,compression="zstd",compression_level=1)
    tmp.replace(dest)
    with dest.open("rb") as f:
        derived=hashlib.file_digest(f,"sha256").hexdigest()
    result=dict(month=month,source="spot_trades",sha256=digest,derived_sha256=derived,expected=n,
        observed=len(ix),missing=n-len(ix),missing_rate=1-len(ix)/n,empty_hours=no_hours,events=events,
        first=first,last=last,id_gaps=gaps,gap_examples=gap_info,duplicates=0,last_close=float(close[ix[-1]]),
        elapsed=round(time.monotonic()-start,2))
    tmp=marker.with_suffix(".json.part")
    tmp.write_text(json.dumps(result,indent=2)+"\n")
    tmp.replace(marker)
    return str((month,events,len(ix),len(empty),gaps,result["elapsed"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,default=Path("data/cache/spot_trade_seconds"))
    parser.add_argument("--jobs",type=int,default=4)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    missing=json.loads(Path("reports/01_inventory.json").read_text("utf8"))["missing_btc"]
    priority={x[:7] for x in missing}
    paths=sorted((args.data/"LOB").glob("BTCUSDT-trades-????-??.zip"),key=lambda p:(p.stem[-7:] not in priority,p.stem))
    supplemental=args.data.parent/"TradingSystem_v2/data/trades_daily"
    paths=sorted(supplemental.glob("BTCUSDT-trades-2023-03-??.zip"))+paths
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures=[pool.submit(audit,(p,args.out)) for p in paths]
        for future in concurrent.futures.as_completed(futures):
            print(future.result(),flush=True)
