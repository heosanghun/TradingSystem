"""Local BTCUSDT spot trades. Validate supplied checksums and aggregate in bounded batches."""
from pathlib import Path
import hashlib
import zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as csv

ROOT = Path(__file__).resolve().parent
RAW = ROOT.parent / 'data/LOB'
OUT = ROOT / 'results/local_lob'
CACHE = ROOT / 'artifacts/local_lob'


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def aggregate(path):
    month = path.stem.removeprefix('BTCUSDT-trades-')
    sha = digest(path)
    if sha != Path(str(path)+'.CHECKSUM').read_text().split()[0].lower():
        raise ValueError('checksum '+path.name)
    cache = CACHE / (sha+'.parquet')
    if not cache.exists():
        parts = []
        start = pd.Timestamp(month, tz='UTC').value // 1000000
        end = start + (1 if len(month)==10 else pd.Period(month).days_in_month) * 86400000
        types = dict(id=pa.int64(),price=pa.float64(),qty=pa.float64(),ms=pa.int64(),maker=pa.bool_())
        with zipfile.ZipFile(path) as z:
            info = z.infolist()
            if (info[0].filename != path.stem+'.csv' or
                    len({(Path(x.filename).name,x.file_size,x.CRC) for x in info})!=1):
                raise ValueError(path)
            with z.open(z.namelist()[0]) as f:
                reader = csv.open_csv(f,read_options=csv.ReadOptions(
                    column_names='id price qty quote ms maker match'.split(),block_size=8<<20),
                    convert_options=csv.ConvertOptions(include_columns=list(types),column_types=types))
                prev = None
                for batch in reader:
                    if any(c.null_count for c in batch.columns):
                        raise ValueError(path)
                    i,p,q,t,m = [c.to_numpy(zero_copy_only=False) for c in batch.columns]
                    if (t[0]<start or t[-1]>=end or (np.diff(t)<0).any() or (np.diff(i)<=0).any()
                            or (prev and (prev[0]>t[0] or prev[1]>=i[0])) or not np.isfinite(p+q).all()
                            or p.min()<=0 or q.min()<=0):
                        raise ValueError('bad data '+month)
                    prev = t[-1],i[-1]
                    h = t//3600000
                    a = np.r_[0,np.flatnonzero(np.diff(h))+1]
                    b = np.r_[a[1:],len(i)]-1
                    parts.append(pd.DataFrame(dict(hour=h[a],first_id=i[a],last_id=i[b],first_ms=t[a],last_ms=t[b],
                        open=p[a],close=p[b],high=np.maximum.reduceat(p,a),low=np.minimum.reduceat(p,a),
                        qty=np.add.reduceat(q,a),signed=np.add.reduceat(np.where(m,-q,q),a),trades=b-a+1)))
        df = pd.concat(parts).groupby('hour').agg(dict(first_id='first',last_id='last',first_ms='first',
            last_ms='last',open='first',close='last',high='max',low='min',qty='sum',signed='sum',trades='sum'))
        df.to_parquet(cache)
    df = pd.read_parquet(cache)
    df['missing_ids'] = df.last_id-df.first_id+1-df.trades
    print(month, len(df),df.trades.sum(),flush=True)
    return dict(month=month,status='verified',sha256=sha,hours=len(df),trades=df.trades.sum()),df


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    CACHE.mkdir(exist_ok=True,parents=True)
    dates = sorted(RAW.glob('BTCUSDT-trades-*.zip.CHECKSUM'))
    paths = [p.with_suffix('') for p in dates]
    assert set(RAW.glob('*.zip')) == {p for p in paths if p.exists()}
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = {p:pool.submit(aggregate,p) for p in paths if p.exists()}
        rows,frames = [],[]
        for p in paths:
            if p in jobs:
                row,df = jobs[p].result()
                if row['month']=='2023-03' and len(df)<744:
                    extra_dir=ROOT/'data/trades_daily'
                    supplements=sorted(extra_dir.glob('BTCUSDT-trades-2023-03-??.zip'))
                    if len(supplements)!=19:
                        raise ValueError('Incomplete March 2023 archive. Check the daily supplements.')
                    parts=[aggregate(extra)[1] for extra in supplements]
                    df=pd.concat([df,*parts],verify_integrity=True).sort_index()
                    if (df.first_id.iloc[1:].to_numpy()!=df.last_id.iloc[:-1].to_numpy()+1).any():
                        raise ValueError('March 2023 ID discontinuity')
                    row.update(hours=len(df),trades=df.trades.sum(),supplements=len(supplements))
                frames.append(df)
            else:
                row = dict(month=p.stem[-7:],status='missing_zip')
            rows.append(row)
            pd.DataFrame(rows).to_csv(OUT/'months.csv',index=False)
    h = pd.concat(frames).sort_index()
    h['boundary_gap'] = (h.first_id-h.last_id.shift()-1).where(h.index.to_series().diff()==1,0)
    h.index = pd.to_datetime(h.index,unit='h',utc=True)
    h.to_csv(OUT/'hours.csv')
    print(h[['trades','missing_ids','boundary_gap']].sum())


if __name__=='__main__':
    main()


