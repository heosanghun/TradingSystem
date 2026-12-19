"""Validate new Binance spot archives before publishing. Local, bounded-memory, resumable."""
from pathlib import Path
from local_input import INBOX
import csv, re, shutil, tempfile, zipfile, os, sys
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.csv as pc
from local_archives import digest,aggregate,RAW,ROOT
from cross60 import RUN
IN=INBOX
RECENT=ROOT/'data/trades_2026'
OUT=RUN/'results/trades'
OLD=[r['file'] for r in csv.DictReader((ROOT/'results/lob_followup/missing_months.csv').open())]
SUPP=[f'BTCUSDT-trades-2023-03-{i}.zip' for i in range(13,32)]
SUPP_DIR=ROOT/'data/trades_daily'
NEW=['BTCUSDT-trades-2026-'+s+'.zip' for s in ['09','10','11',*[f'12-{i:02}' for i in range(1,12)]]]
def publish(name):
    if name not in NEW+OLD+SUPP:raise ValueError(name)
    dest=(RAW if name in OLD else SUPP_DIR if name in SUPP else RECENT)/name
    dest.parent.mkdir(exist_ok=True,parents=True)
    check=Path(str(dest)+'.CHECKSUM')
    source=check if check.exists() else IN/check.name
    sha,label=source.read_text(encoding='utf-8-sig').strip().split()
    if label!=name or not re.fullmatch('[0-9a-f]{64}',sha):raise ValueError('checksum format')
    if not dest.exists():
        if shutil.disk_usage(dest.parent).free<(IN/name).stat().st_size+10*1024**3:raise ValueError('low disk space')
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stage=Path(tmp)/name
            shutil.copyfile(IN/name,stage)
            if digest(stage)!=sha:raise ValueError('checksum '+name)
            with zipfile.ZipFile(stage) as z:
                if z.namelist()!=[name[:-4]+'.csv']:raise ValueError('zip entry')
            if not check.exists():shutil.copyfile(source,check)
            stage.rename(dest)
    if digest(dest)!=sha:raise ValueError('stored hash '+name)
    print('verified',name,flush=True)
    return dest,sha

def recent(name):
    p,sha=publish(name)
    cache=RECENT/(sha+'.parquet')
    if not cache.exists():
        date=p.stem.split('trades-')[1]
        start=pd.Timestamp(date,tz='UTC')
        end=start+(pd.DateOffset(months=1) if len(date)==7 else pd.Timedelta(days=1))
        lower,upper=start.value//1000,end.value//1000
        cols=dict(id=pa.int64(),price=pa.float64(),qty=pa.float64(),us=pa.int64(),maker=pa.bool_())
        prev=None
        parts=[]
        with zipfile.ZipFile(p) as z,z.open(z.namelist()[0]) as f:
            rdr=pc.open_csv(f,read_options=pc.ReadOptions(column_names='id price qty quote us maker match'.split(),
                                 block_size=8<<20),convert_options=pc.ConvertOptions(include_columns=list(cols),column_types=cols))
            for b in rdr:
                if any(x.null_count for x in b.columns):raise ValueError('nulls')
                i,v,q,t,m=[x.to_numpy(zero_copy_only=False) for x in b.columns]
                if not (lower<=t[0]<=t[-1]<upper and np.all(np.diff(t)>=0) and np.all(np.diff(i)==1)
                     and np.isfinite(v+q).all() and min(q.min(),v.min())>0
                     and (prev is None or (prev[0]+1==i[0] and prev[1]<=t[0]))):raise ValueError('clock/ID '+name)
                prev=i[-1],t[-1]
                key=t//60000000
                a=np.r_[0,1+np.flatnonzero(np.diff(key))];last=np.r_[a[1:],len(t)]-1
                parts.append(pd.DataFrame(dict(minute=key[a],first_id=i[a],last_id=i[last],trades=last-a+1,
                    close=v[last],qty=np.add.reduceat(q,a),signed=np.add.reduceat(np.where(m,-q,q),a))))
        x=pd.concat(parts).groupby('minute').agg(dict(first_id='first',last_id='last',trades='sum',
                     close='last',qty='sum',signed='sum'))
        x.index=pd.to_datetime(x.index,unit='m',utc=True)
        x.to_parquet(cache)
    return sha,pd.read_parquet(cache)
def history(name):
    p,_=publish(name)
    return aggregate(p)[0]

def combine():
    frames=[];rows=[]
    for p in sorted(RAW.glob('BTCUSDT-trades-????-??.zip'))+[SUPP_DIR/n for n in SUPP]:
        sha=Path(str(p)+'.CHECKSUM').read_text().split()[0]
        x=pd.read_parquet(ROOT/'artifacts/local_lob'/(sha+'.parquet'))
        rows.append(dict(file=p.name,month=p.stem[15:22],sha256=sha,hours=len(x),trades=x.trades.sum()))
        frames.append(x)
    z=pd.concat(frames).sort_index()
    z['missing_ids']=z.last_id-z.first_id+1-z.trades
    z['boundary_gap']=z.first_id-z.last_id.shift()-1
    z.iloc[0,z.columns.get_loc('boundary_gap')]=0
    z.index=pd.to_datetime(z.index,unit='h',utc=True)
    if len(rows)!=39+len(SUPP) or not z.index.is_unique:raise ValueError('incomplete')
    print('history',len(z),z[['trades','missing_ids','boundary_gap']].sum(),flush=True)
    z.to_csv(OUT/'hours.csv',index_label='hour')
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'sources.csv',index=False)
    table.groupby('month')[['hours','trades']].sum().to_csv(OUT/'months.csv')
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if 'new' in sys.argv:
        with ProcessPoolExecutor(3) as pool: pairs=list(pool.map(recent,NEW))
        rows=[dict(file=n,sha256=h,minutes=len(df),trades=df.trades.sum()) for n,(h,df) in zip(NEW,pairs)]
        pd.DataFrame(rows).to_csv(OUT/'recent_files.csv',index=False)
        data=pd.concat([x for h,x in pairs]).sort_index().loc['2026-09-12':'2026-12-11']
        if (not data.index.is_unique or (data.first_id.iloc[1:].to_numpy()!=data.last_id.iloc[:-1].to_numpy()+1).any()
            or (data.last_id-data.first_id+1!=data.trades).any()):raise ValueError('trade gap')
        data.to_parquet(RECENT/'minutes.parquet')
        print('recent',len(data),data.trades.sum(),data.index.min(),data.index.max(),flush=True)
    if 'daily' in sys.argv:
        available=[n for n in SUPP if (IN/n).exists() or (SUPP_DIR/n).exists()]
        with ProcessPoolExecutor(3) as pool:list(pool.map(history,available))
    if 'old' in sys.argv:
        available=[n for n in OLD if (IN/n).exists() or (RAW/n).exists()]
        with ProcessPoolExecutor(3) as pool:results=list(pool.map(history,available))
        if len(results)==9 and all((SUPP_DIR/n).exists() for n in SUPP):combine()
        else:print('missing',set(OLD)-set(available),flush=True)
    if 'combine' in sys.argv:combine()
if __name__=='__main__':main()
