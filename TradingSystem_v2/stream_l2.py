"""Process real 25-level book and trade pairs one day at a time. No deletion of input files."""
from pathlib import Path
from datetime import date,timedelta
import argparse,json,os,tempfile,shutil
import pandas as pd
import numpy as np
from lob import extract
from l2_backfill import fetch
from spot_archive import ROOT,sha,ensure

RAW=ROOT/'data/l2'
DST=ROOT/'artifacts/recovery/historical'
OUT=ROOT/'results/recovery'
def process(day,source,download=False):
    token=os.getenv('TARDIS_API_KEY') if download else None
    kinds=['book_snapshot_25','trades']
    paths=[source/f'{k}_{day}_BTCUSDT.csv.gz' for k in kinds]
    if not all(p.is_file() for p in paths) and not token:return None
    manifest=json.loads((ROOT/'inputs.sha256.json').read_text())
    with tempfile.TemporaryDirectory(dir=DST) as folder:
        tmp=Path(folder)
        hashes=[]
        for kind,path in zip(kinds,paths):
            dest=tmp/path.name
            if path.is_file():
                try:os.link(path,dest)
                except OSError:shutil.copyfile(path,dest)
            else:
                ensure(shutil.disk_usage(tmp).free>2*1024**3,'insufficient workspace')
                # Keep the licensed original after the temporary extraction directory closes.
                fetch(day,kind,path,token)
                try:os.link(path,dest)
                except OSError:shutil.copyfile(path,dest)
            digest=sha(dest)
            ensure(manifest.get('data/l2/'+path.name,digest)==digest,'unexpected original')
            hashes.append(digest)
        _,n=extract(str(day),tmp,tmp)
        file=tmp/f'{day}.npz'
        base=ROOT/'artifacts'/file.name
        with np.load(file) as z:
            ensure(0<n<=240 and z['X'].shape==(n,40,100) and np.all(np.diff(z['t'])>0)
                and np.all((z['lag']>0)&(z['lag']<=5000000)),'invalid output')
            if base.is_file():
                with np.load(base) as ref:
                    ensure(all(np.array_equal(z[k],ref[k]) for k in ['X','t','lag']),'replication mismatch')
        digest=sha(file)
        size=file.stat().st_size
        file.replace(DST/file.name)
        return dict(day=str(day),windows=n,equal_to_original=True if base.is_file() else None,
            bytes=size,book_sha=hashes[0],trades_sha=hashes[1],result_sha=digest,
            originals_retained=all(p.is_file() for p in paths))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=RAW)
    parser.add_argument('--download',action='store_true')
    parser.add_argument('--start',type=date.fromisoformat,default=date(2020,10,1))
    parser.add_argument('--end',type=date.fromisoformat,default=date(2024,1,1))
    args=parser.parse_args()
    ensure(date(2020,10,1)<=args.start<args.end<=date(2024,1,1),'interval')
    if args.source.resolve()!=RAW.resolve():
        DST=ROOT/"artifacts/recovery/external"
    if args.download and not os.getenv('TARDIS_API_KEY'):raise SystemExit('No licensed key')
    DST.mkdir(exist_ok=True,parents=True);OUT.mkdir(exist_ok=True,parents=True)
    day=args.start;result=[]
    master=OUT/'history_2020-10-01_2024-01-01.csv'
    previous=pd.read_csv(master).set_index('day').to_dict('index') if master.exists() else {}
    for key in previous:
        ensure(date(2020,10,1)<=date.fromisoformat(key)<date(2024,1,1),'inventory date')

    while day<args.end:
        record=process(day,args.source,args.download)
        if record:
            result.append(record)
            print(day,record['windows'],record['equal_to_original'],flush=True)
            if args.source.resolve()==RAW.resolve():
                previous[str(day)]={k:v for k,v in record.items() if k!='day'}
                tmp=master.with_suffix('.pending')
                pd.DataFrame.from_dict(previous,orient='index').sort_index().to_csv(tmp,index_label='day')
                tmp.replace(master)
            else:
                pd.DataFrame(result).to_csv(OUT/f'external_history_{args.start}_{args.end}.csv',index=False)
        day+=timedelta(days=1)
    print(len(result),'pairs of',(args.end-args.start).days)
