"""Check free Binance spot archives and independent HF data. Never modify base L2 files."""
from pathlib import Path
from local_input import INBOX
import csv,hashlib,zipfile,shutil,sys,datetime as dt,json
import numpy as np
import pyarrow.parquet as pq
import pyarrow.csv as pc
import pyarrow as pa
import pandas as pd
ROOT=Path(__file__).resolve().parent
DL=INBOX
LOCAL_ARCHIVES=ROOT.parent/'data/LOB'
RAW=ROOT/'data/free_market'
OUT=ROOT/'results/free_market'
MONTHS=[str(x) for x in pd.period_range('2020-10','2023-12',freq='M')]
BASE='https://data.binance.vision/data/spot/monthly/trades/BTCUSDT/'
HF='https://huggingface.co/datasets/Goooddy/crypto-lob-stream/resolve/main/v2/'
DATES=[x.strftime('%Y-%m-%d') for x in pd.date_range('2026-08-30','2026-09-11')]+['2026-12-12','2026-12-13','2026-12-14']
def sha(p):
    with p.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def month_path(m):
    name='BTCUSDT-trades-'+m+'.zip'
    return next((d/name for d in (RAW/'binance',DL,LOCAL_ARCHIVES) if (d/name).is_file()),DL/name)
def trade_day(t):
    return dt.datetime.fromtimestamp(int(t)/1000,dt.timezone.utc).date().isoformat()
def check_trade(m,p):
    expected=next((d/(p.name+'.CHECKSUM') for d in (RAW/'binance',DL,LOCAL_ARCHIVES) if (d/(p.name+'.CHECKSUM')).is_file()),None)
    if not expected:return None
    digest=expected.read_text().split()[0].lower()
    cache=RAW/'binance'/(m+'.json')
    if cache.exists():
        last=json.loads(cache.read_text())
        if [p.stat().st_size,p.stat().st_mtime_ns,digest]==last['stamp']:return last
    if sha(p)!=digest: raise ValueError('SHA-256 mismatch: '+p.name)
    daily={}
    with zipfile.ZipFile(p) as z:
        if z.namelist()!=[p.stem+'.csv']: raise ValueError('Zip entries')
        with z.open(z.namelist()[0]) as stream:
            reader=pc.open_csv(stream,read_options=pc.ReadOptions(column_names=['id','price','qty','quote','ms','maker','match'],block_size=8<<20),
                convert_options=pc.ConvertOptions(include_columns=['id','ms','maker'],column_types={'id':pa.int64(),'ms':pa.int64(),'maker':pa.bool_()}))
            prev=None
            for batch in reader:
                ids=batch.column('id').to_numpy()
                t=batch.column('ms').to_numpy()
                if any(col.null_count for col in batch.columns):raise ValueError('Null')
                if np.any(t[1:]<t[:-1]) or np.any(ids[1:]<=ids[:-1]) or (prev and (t[0]<prev[0] or ids[0]<=prev[1])):raise ValueError('order '+m)
                day=t//86400000
                starts=np.r_[0,np.flatnonzero(day[1:]!=day[:-1])+1,len(t)]
                for i,j in zip(starts[:-1],starts[1:]):
                    key=trade_day(t[i])
                    if key[:7]!=m:raise ValueError('wrong UTC month')
                    row=daily.setdefault(key,dict(day=key,rows=0,first_ms=int(t[i]),first_id=int(ids[i]),max_gap_ms=0))
                    row.update(last_ms=int(t[j-1]),last_id=int(ids[j-1]),rows=row['rows']+int(j-i),
                        max_gap_ms=max(row['max_gap_ms'],int(t[i]-prev[0]) if prev and trade_day(prev[0])==key else 0,int(np.diff(t[i:j]).max(initial=0))))
                    prev=(int(t[j-1]),int(ids[j-1]))
    if len(daily)!=pd.Period(m).days_in_month:raise ValueError('missing dates '+m)
    result=dict(stamp=[p.stat().st_size,p.stat().st_mtime_ns,digest],days=list(daily.values()))
    cache.write_text(json.dumps(result))
    if not (RAW/'binance'/expected.name).exists():shutil.copyfile(expected,RAW/'binance'/expected.name)
    return result
def trades():
    rows=[];dates=[]
    for m in MONTHS:
        p=month_path(m)
        row=dict(month=m,link=BASE+p.name,checksum_url=BASE+p.name+'.CHECKSUM',file=p.name,status='listed')
        if p.is_file():
            row.update(status='pending_hash',size=p.stat().st_size)
            try:
                r=check_trade(m,p)
                if r:
                    days=r['days']
                    dates.extend(days)
                    row.update(status='verified',sha256=r['stamp'][-1],days=len(days),rows=sum(d['rows'] for d in days))
                    print(m,row['rows'],flush=True)
            except Exception as e:
                row.update(status='error',error=str(e));print(m,e,flush=True)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'spot_files.csv',index=False)
    if dates:
        a=pd.DataFrame(dates)
        a['missing_ids']=a.last_id-a.first_id+1-a.rows
        a.to_csv(OUT/'spot_days.csv',index=False)
        print(len(a),'days',a.rows.sum(),'trades',a.missing_ids.sum(),'missing IDs')
def copies():
    for day in DATES:
        for p in DL.glob(day+'*.parquet'):
            pf=pq.ParquetFile(p)
            cols=pf.schema.names
            if not {'timestamp_ms','asset','exchange','price','quantity'}<=set(cols):continue
            kind='trades' if 'trade_id' in cols else ('depth' if 'first_update_id' in cols else 'snapshots')
            check=next(pf.iter_batches(batch_size=1)).to_pylist()[0]
            if check['asset']!='BTCUSDT' or check['exchange']!='binance':continue
            q=RAW/kind/(day+'.parquet')
            q.parent.mkdir(parents=True,exist_ok=True)
            if not q.exists():shutil.copyfile(p,q)
            elif sha(q)!=sha(p):raise ValueError('conflict '+str(p))
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    (RAW/'binance').mkdir(parents=True,exist_ok=True)
    if '--hf' in sys.argv:copies()
    else:trades()
if __name__=='__main__':main()
