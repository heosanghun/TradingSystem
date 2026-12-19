"""Rebuild both sides at every observed update. No quote or timestamp imputation.
Only self-anchored hours in the conservative screen are replayed. A valid hour
requires ten known uncrossed levels on each side after every packet.
"""
from concurrent.futures import ProcessPoolExecutor
import argparse
import os
import csv
import json
import time
from datetime import timedelta
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pyarrow as pa
from spot_archive import OUT, RAW, key, hour_of, sha, save, ensure

CACHE = RAW/'top10'
FIELDS = [f'{s}_{k}{i}' for s in ('bid','ask') for k in ('px','qty') for i in range(1,11)]


def build(p, info):
    from bisect import bisect_left
    ensure(sha(p)==info['sha256'],'raw digest')
    a = pq.ParquetFile(p).read(columns=['received_time','event_time','event_type','side','price',
                                          'quantity','first_update_id','final_update_id'])
    qty = pc.cast(a['quantity'],pa.float64()).to_numpy()
    px = pc.cast(a['price'],pa.float64()).to_numpy()
    k = np.where(pc.equal(a['side'],'bid').to_numpy(),-px,px)
    t = a['received_time'].to_numpy()
    u = a['final_update_id'].to_numpy()
    ix = np.r_[0,1+np.flatnonzero((u[1:]!=u[:-1])|(t[1:]!=t[:-1]))]
    ensure(len(ix)==int(info['events'])+1 and int(info['snapshots'])==1,'snapshot count')
    ensure(np.all(a['first_update_id'].to_numpy()[ix[1:]]==u[ix[:-1]]+1),'sequence')
    end = ix[1]
    b = dict(zip(k[:end].tolist(),qty[:end].tolist()))
    bids = sorted(x for x in b if x<0)
    asks = sorted(x for x in b if x>0)
    ensure(len(b)==end and len(bids)>=10 and len(asks)>=10 and -bids[0]<asks[0]
           and min(b.values())>0,'initial depth')
    bmax, amax = bids[-1],asks[-1]
    bids,asks = bids[:128],asks[:128]
    values = np.empty((len(ix)-1,40),dtype=np.float64)
    prices, sizes = k.tolist(),qty.tolist()
    invalid = 0
    ix = ix[1:]
    for row,(i,j) in enumerate(zip(ix.tolist(),ix[1:].tolist()+[len(k)])):
        for pos in range(i,j):
            x = prices[pos]
            if x<0:
                if x>bmax:
                    continue
                levels = bids
            else:
                if x>amax:
                    continue
                levels = asks
            y = sizes[pos]
            if y:
                if x not in b and levels and x<=levels[-1]:
                    levels.insert(bisect_left(levels,x),x)
                    if len(levels)>128:
                        levels.pop()
                b[x]=y
            elif x in b:
                del b[x]
                if levels and x<=levels[-1]:
                    levels.pop(bisect_left(levels,x))
        if len(bids)<10:
            bids=sorted(x for x in b if x<0)[:128]
        if len(asks)<10:
            asks=sorted(x for x in b if x>0)[:128]
        if min(len(bids),len(asks))<10 or -bids[0]>=asks[0]:
            invalid += 1
            continue
        bp,ap = bids[:10],asks[:10]
        values[row]=[-x for x in bp]+[b[x] for x in bp]+ap+[b[x] for x in ap]
    if invalid:
        return None,invalid
    cols = dict(received_time=t[ix],event_time=a['event_time'].to_numpy()[ix],last_update_id=u[ix])
    cols.update(zip(FIELDS,values.T))
    return pa.table(cols),0


def replay(info):
    obj = key(hour_of(info['hour']),'orderbook')
    p = RAW/obj
    target = CACHE/(info['hour'].replace('/','_')+'.parquet')
    meta = target.with_suffix('.json')
    result = dict(hour=info['hour'],raw_sha256=info['sha256'],events=int(info['events']),
                  status='review',invalid_events='',sha256='')
    try:
        table,bad = build(p,info)
        result['invalid_events'] = bad
        if not bad:
            part = target.with_suffix(f'.{os.getpid()}.part')
            pq.write_table(table,part,compression='zstd',compression_level=3)
            check = pq.read_table(part)
            ensure(check.equals(table),'roundtrip')
            part.replace(target)
            result['sha256']=sha(target)
            result['status']='ok'
        else:
            result['status']='insufficient_or_crossed'
    except Exception as e:
        result['status']='review '+str(e)[:120]
    tmp = meta.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(result,indent=2))
    tmp.replace(meta)
    return result['status']


def load_rows():
    with (OUT/'hours.csv').open() as f:
        return {r['hour']:r for r in csv.DictReader(f) if r['kind']=='orderbook'}


def selected():
    with (OUT/'runs.csv').open() as f:
        for r in csv.DictReader(f):
            for i in range(int(r['hours'])):
                yield (hour_of(r['first'])+timedelta(hours=i)).strftime('%Y-%m-%d/%H')


def report():
    raw = load_rows()
    checks = [json.loads(p.read_text()) for p in sorted(CACHE.glob('*.json'))]
    segments = []
    prev = None
    for rec in checks:
        if rec['status']!='ok':
            continue
        h = rec['hour']
        r = raw[h]
        if (prev is None or hour_of(prev['hour'])+timedelta(hours=1)!=hour_of(h)
                or int(prev['last_id'])+1!=int(r['first_id'])
                or not 0<=int(r['first_ns'])-int(prev['last_ns'])<=5_000_000_000):
            segments.append(dict(first=h,last=h,hours=0,events=0))
        seg = segments[-1]
        seg['last']=h
        seg['hours']+=1
        seg['events']+=rec['events']
        prev = r
    if checks:
        save('top10.csv',checks,list(checks[0]))
    save('top10_runs.csv',sorted(segments,key=lambda r:-r['hours']),['first','last','hours','events'])
    print('processed',len(checks),'accepted',sum(x['hours'] for x in segments),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--limit',type=int)
    parser.add_argument('--from-hour',default='')
    parser.add_argument('--reverse',action='store_true')
    args=parser.parse_args()
    CACHE.mkdir(exist_ok=True,parents=True)
    last = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while True:
            raw = load_rows()
            todo = [raw[h] for h in selected() if h in raw and h>=args.from_hour and
                    not (CACHE/(h.replace('/','_')+'.json')).exists()]
            if args.reverse:
                todo.sort(key=lambda r:r['hour'],reverse=True)
            todo=todo[:args.limit]
            if todo:
                for i,s in enumerate(pool.map(replay,todo)):
                    if s!='ok':
                        print(todo[i]['hour'],s,flush=True)
                    if i%48==47:
                        report()
                last = time.monotonic()
                report()
            if not args.watch or time.monotonic()-last>900:
                break
            time.sleep(10)
    report()
