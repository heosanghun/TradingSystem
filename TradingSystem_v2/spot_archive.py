"""Binance spot BTCUSDT public CHD archive. UTC intervals are half-open.
No account, no private API. Keep raw data separate from other collectors.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import time
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from local_input import INBOX
from urllib.parse import urlsplit, unquote

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'data/chd_spot'
OUT = ROOT / 'results/chd_spot'
START = datetime(2026, 9, 12, tzinfo=timezone.utc)
STOP = datetime(2026, 12, 12, tzinfo=timezone.utc)
HOUR = 3600_000_000_000
PATTERN = re.compile(r'binance_spot/(\d{4}-\d\d-\d\d/\d\d)/BTCUSDT_(orderbook|trades)\.parquet')
BASE = 'https://api.cryptohftdata.com/download?file='
KINDS = ('orderbook', 'trades')


def key(h, kind):
    if kind not in KINDS or not START <= h < STOP:
        raise ValueError('out of scope')
    return f'binance_spot/{h:%Y-%m-%d/%H}/BTCUSDT_{kind}.parquet'


def hour_of(s):
    return datetime.strptime(s, '%Y-%m-%d/%H').replace(tzinfo=timezone.utc)


def browser_source(p):
    # Windows download provenance. Never persist signed URL queries.
    try:
        lines = Path(str(p)+':Zone.Identifier').read_text(encoding='utf8').splitlines()
    except OSError:
        return
    for line in lines:
        if line.startswith('HostUrl='):
            u = urlsplit(line[8:])
            if u.scheme != 'https' or not (u.hostname or '').endswith('.r2.cloudflarestorage.com'):
                return
            prefix = '/cryptohftdata-processed/'
            path = unquote(u.path)
            if not path.startswith(prefix):
                return
            obj = path[len(prefix):]
            m = PATTERN.fullmatch(obj)
            if m and START <= hour_of(m[1]) < STOP:
                return obj


def ensure(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def audit(p, obj):
    m = PATTERN.fullmatch(obj)
    h, kind = hour_of(m[1]), m[2]
    begin = int(h.timestamp()) * 10**9
    a = pq.ParquetFile(p).read()
    ensure(len(a) and not any(a[k].null_count for k in
           ['symbol','received_time','price','quantity','event_time']), 'missing fields')
    ensure(pc.unique(a['symbol']).to_pylist() == ['BTCUSDT'], 'symbol')
    t = a['received_time'].to_numpy()
    ensure(t.min() >= begin and t.max() < begin + HOUR, 'outside UTC hour')
    clock_rev = int((np.diff(t)<0).sum())
    price, qty = [pc.cast(a[k], pa.float64()).to_numpy() for k in ('price','quantity')]
    ensure(np.isfinite(price+qty).all() and price.min()>0 and qty.min()>=0, 'price or size')
    anchor = None
    snaps = 0
    if kind == 'orderbook':
        ensure(set(pc.unique(a['side']).to_pylist()) == {'bid','ask'}, 'side')
        ensure(set(pc.unique(a['event_type']).to_pylist()) <= {'snapshot','update'}, 'type')
        snap = pc.equal(a['event_type'],'snapshot').to_numpy()
        ensure(np.array_equal(snap,pc.is_null(a['first_update_id']).to_numpy()), 'first ID')
        ensure(np.array_equal(snap,pc.is_valid(a['last_update_id']).to_numpy()), 'anchor ID')
        ensure(not a['final_update_id'].null_count, 'final ID')
        u = a['final_update_id'].to_numpy()
        f = pc.fill_null(a['first_update_id'],0).to_numpy()
        ensure(np.all((f<=u)&(u>0)) and (f[~snap]>0).all(), 'range')
        ensure(np.all(a['last_update_id'].to_numpy()[snap]==u[snap]), 'snapshot ID')
        ix = np.r_[0,1+np.flatnonzero((t[1:]!=t[:-1])|(u[1:]!=u[:-1])|(snap[1:]!=snap[:-1]))]
        ensure(np.array_equal(f[ix].repeat(np.diff(np.r_[ix,len(f)])),f), 'inconsistent packet')
        si = ix[snap[ix]]
        snaps = len(si)
        if snap[0]:
            anchor = int(u[0])
        ix = ix[~snap[ix]]
        f,u,t = f[ix],u[ix],t[ix]
    else:
        ensure(not a['trade_id'].null_count and not a['is_buyer_maker'].null_count, 'trade ID')
        u = f = a['trade_id'].to_numpy()
    ensure(len(u)>0, 'no event')
    gaps = np.flatnonzero(f[1:] > u[:-1]+1)+1
    breaks = [(int(t[i-1]),int(t[i]),int(u[i-1]),int(f[i])) for i in gaps]
    return dict(hour=m[1],kind=kind,rows=len(a),events=len(u),snapshots=snaps,
                anchor=anchor,first_id=int(f[0]),last_id=int(u[-1]),
                first_ns=int(t[0]),last_ns=int(t[-1]),id_gaps=len(gaps),
                reversals=int((np.diff(u)<=0).sum()),clock_reversals=clock_rev,
                max_ms=round(np.diff(np.r_[begin,t,begin+HOUR]).max()/1e6,3),
                bytes=p.stat().st_size,sha256=sha(p),url=BASE+obj,breaks=breaks)


def publish(p, obj):
    dest = RAW/obj
    meta = dest.with_suffix('.json')
    if dest.exists() and meta.exists():
        ensure(sha(dest)==sha(p)==json.loads(meta.read_text())['sha256'], 'existing conflict')
        return
    info = audit(p,obj)
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            part = Path(tmp)/'raw'
            shutil.copyfile(p,part)
            ensure(sha(part)==info['sha256'], 'copy')
            if os.name=='nt':
                part.rename(dest)
            else:
                os.link(part,dest)
    ensure(sha(dest)==info['sha256'], 'conflict')
    part = meta.with_suffix('.tmp')
    part.write_text(json.dumps(info,indent=2))
    part.replace(meta)


def ingest(seen=None):
    n = 0
    index = OUT / 'index.csv'
    known = {}
    if index.is_file():
        with index.open(encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                obj = row['file'].removeprefix('data/chd_spot/')
                if PATTERN.fullmatch(obj):
                    known[row['sha256']] = obj
    for p in (INBOX).glob('BTCUSDT_*parquet'):
        if seen is not None and p in seen:
            continue
        if not re.fullmatch(r'BTCUSDT_(orderbook|trades)( \(\d+\)| - [\dT.-]+)?\.parquet',p.name):
            continue
        obj = browser_source(p) or known.get(sha(p))
        if not obj:
            continue
        try:
            publish(p,obj)
            n += 1
            if seen is not None:
                seen.add(p)
        except Exception as e:
            print('review',obj,str(e)[:170],flush=True)
            if seen is not None:
                seen.add(p)
    if n:
        print('verified browser files',n,flush=True)
    return n


def save(name, rows, columns):
    path = OUT/name
    part = path.with_suffix(f'.{os.getpid()}.tmp')
    with part.open('w',newline='',encoding='utf8') as f:
        w = csv.DictWriter(f,fieldnames=columns,extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    part.replace(path)


def inventory():
    OUT.mkdir(exist_ok=True,parents=True)
    rows,miss,gaps = [],[],[]
    for kind in KINDS:
        prev = None
        for i in range((STOP-START).days*24):
            h = START+timedelta(hours=i)
            obj = key(h,kind)
            p = RAW/obj
            meta = p.with_suffix('.json')
            if not (p.exists() and meta.exists()):
                miss.append(dict(hour=h.strftime('%Y-%m-%d/%H'),kind=kind,url=BASE+obj))
                prev = None
                continue
            r = json.loads(meta.read_text())
            r.setdefault('clock_reversals',0)
            ensure(r['url']==BASE+obj and r['bytes']==p.stat().st_size,'manifest')
            r['boundary'] = 'start' if not prev else ('ok' if r['first_id']==prev['last_id']+1 else 'check')
            if r['boundary']=='check':
                r['breaks'].insert(0,[prev['last_ns'],r['first_ns'],prev['last_id'],r['first_id']])
            for a,b,c,d in r.pop('breaks'):
                gaps.append(dict(kind=kind,hour=r['hour'],before_ns=a,after_ns=b,previous_id=c,next_id=d))
            rows.append(r)
            prev = r
    if rows:
        save('hours.csv',rows,list(rows[0]))
    save('pending.csv',miss,['hour','kind','url'])
    todo = [r['hour'] for r in miss if r['kind']=='orderbook']
    if RAW.exists():
        html = (ROOT/'spot_queue.html').read_text(encoding='utf8')
        html = html.replace('const pending=null;', 'const pending='+json.dumps(todo)+';')
        (RAW/'pending.html').write_text(html if todo else
            '<!doctype html><meta charset="utf-8"><title>현물 호가 수집</title><h1>91일 호가 원본 저장 완료</h1>'
            '<p>구간별 검증 내역은 results/chd_spot에서 확인하세요.</p>',encoding='utf8')
    save('breaks.csv',gaps,['kind','hour','before_ns','after_ns','previous_id','next_id'])
    summary(rows)
    for k in KINDS:
        a = [r for r in rows if r['kind']==k]
        print(k,len(a),'hours', {col:sum(r[col] for r in a) for col in ['rows','events','id_gaps','reversals','bytes']},
              'boundary checks',sum(r['boundary']=='check' for r in a),flush=True)
    return miss


def summary(rows):
    books = {hour_of(r['hour']): r for r in rows if r['kind']=='orderbook'}
    days, runs = [], []
    prev = None
    for day in range((STOP-START).days):
        d = START + timedelta(days=day)
        record = dict(day=d.date().isoformat(),hours=0,clean_hours=0,rows=0,events=0,
                      internal_gaps=0,edge_alerts=0,max_interval_ms=0)
        for h in range(24):
            hour = d+timedelta(hours=h)
            r = books.get(hour)
            if r is None:
                prev = None
                continue
            record['hours'] += 1
            record['rows'] += r['rows']
            record['events'] += r['events']
            record['internal_gaps'] += r['id_gaps']
            record['max_interval_ms'] = max(record['max_interval_ms'],r['max_ms'])
            edge = prev is not None and (r['boundary']!='ok' or not
                      0<=r['first_ns']-prev['last_ns']<=5_000_000_000)
            record['edge_alerts'] += int(edge)
            if (r['id_gaps'] or r['reversals'] or r['clock_reversals'] or r['max_ms']>5000 or r['anchor'] is None
                    or r['anchor']+1!=r['first_id']):
                prev = None
                continue
            record['clean_hours'] += 1
            if prev is None or edge:
                runs.append(dict(first=r['hour'],last=r['hour'],hours=0,events=0))
            runs[-1]['last'] = r['hour']
            runs[-1]['hours'] += 1
            runs[-1]['events'] += r['events']
            prev = r
        days.append(record)
    save('days.csv',days,list(days[0]))
    save('runs.csv',sorted(runs,key=lambda x:-x['hours']),['first','last','hours','events'])


def watch():
    seen = set()
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline and shutil.disk_usage(ROOT).free>20*2**30:
        if ingest(seen):
            if not any(r['kind']=='orderbook' for r in inventory()):
                break
            deadline = time.monotonic() + 900
        time.sleep(12)


def download(jobs):
    import requests
    RAW.mkdir(exist_ok=True,parents=True)
    with requests.Session() as client:
        client.trust_env = False
        for i,job in enumerate(jobs):
            if shutil.disk_usage(RAW).free < 20*2**30:
                raise OSError('less than 20 GiB free')
            obj = key(hour_of(job['hour']),job['kind'])
            for attempt in range(4):
                time.sleep(1.15)
                try:
                    with client.get(BASE+obj,stream=True,timeout=(12,80)) as r:
                        if r.status_code==429:
                            time.sleep(max(60,int(r.headers.get('Retry-After','60'))))
                            continue
                        if r.status_code==404:
                            print('unavailable',obj,flush=True)
                            break
                        r.raise_for_status()
                        ensure(r.url.startswith('https://'), 'insecure redirect')
                        with tempfile.TemporaryDirectory(dir=RAW) as tmp:
                            p = Path(tmp)/'incoming'
                            with p.open('xb') as f:
                                for buf in r.iter_content(1<<20):
                                    f.write(buf)
                            publish(p,obj)
                    print('saved',obj,flush=True)
                    break
                except requests.RequestException as e:
                    print(type(e).__name__,obj,flush=True)
                    if attempt==3 or (e.response is not None and e.response.status_code in (401,403)):
                        raise SystemExit('Connection or access failure. Resume later.')
                    time.sleep(2**attempt)
                except ValueError as e:
                    print('review',obj,str(e)[:150],flush=True)
                    break
            if i%24==23:
                inventory()


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ingest',action='store_true')
    ap.add_argument('--watch',action='store_true')
    ap.add_argument('--download',action='store_true')
    ap.add_argument('--include-trades',action='store_true')
    ap.add_argument('--limit',type=int)
    args = ap.parse_args()
    if args.watch:
        watch()
        raise SystemExit
    if args.ingest:
        ingest()
    jobs = inventory()
    if args.download:
        try:
            download([j for j in jobs if j['kind']=='orderbook' or args.include_trades][:args.limit])
        finally:
            inventory()
