"""Consolidate BTCUSDT spot books. One row group per accepted UTC hour.
Segment changes are hard boundaries, including for forward-looking labels.
"""
import argparse
from datetime import timedelta
import json
import time
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from spot_archive import START, STOP, ROOT, RAW, OUT, HOUR, key, hour_of, sha, save, ensure
from spot_replay import CACHE, FIELDS, load_rows, selected

NAME = 'BTCUSDT_spot_L2_top10_20260912_20261211.parquet'


def validate(a, r):
    ensure(a.num_rows==int(r['events']) and not any(x.null_count for x in a.columns),'count or null')
    times = a['received_time'].to_numpy()
    ids = a['last_update_id'].to_numpy()
    ensure((times[0],times[-1],ids[-1])==(int(r['first_ns']),int(r['last_ns']),int(r['last_id'])),'boundary')
    ensure(np.all(np.diff(ids)>0) and np.all(np.diff(times)>=0) and np.diff(times).max()<=5_000_000_000,'sequence')
    prev = None
    for j,k in enumerate(FIELDS):
        x = a[k].to_numpy()
        ensure(np.isfinite(x).all() and x.min()>0,k)
        if 0<j<10:
            ensure(np.all(prev>x),'bid order')
        elif 20<j<30:
            ensure(np.all(prev<x),'ask order')
        prev = x
    ensure(np.all(a['bid_px1'].to_numpy()<a['ask_px1'].to_numpy()),'crossed')


def linked(prev, r):
    return (prev is not None and hour_of(prev['hour'])+timedelta(hours=1)==hour_of(r['hour'])
            and int(prev['last_id'])+1==int(r['first_id'])
            and 0<=int(r['first_ns'])-int(prev['last_ns'])<=5_000_000_000)


def bridges(records):
    result = []
    for d,side in [('2026-09-11','left'),('2026-12-12','right')]:
        p = ROOT/'data/free_market/depth'/(d+'.parquet')
        if not p.is_file():
            continue
        f = pq.ParquetFile(p)
        if side=='left':
            a = f.read_row_group(f.num_row_groups-1,columns=['last_update_id','timestamp_ms'])
            before,after = a['last_update_id'][-1].as_py(),int(records[0]['first_id'])
            dt = int(records[0]['first_ns'])/1e6-a['timestamp_ms'][-1].as_py()
        else:
            a = next(f.iter_batches(1)).to_pylist()[0]
            before,after = int(records[-1]['last_id']),a['first_update_id']
            dt = a['timestamp_ms']-int(records[-1]['last_ns'])/1e6
        result.append(dict(existing_day=d,previous_final=before,next_first=after,
                           sequence_matches=before+1==after,collector_delta_ms=round(dt,3)))
    if result:
        save('bridges.csv',result,list(result[0]))


def pack(wait=False):
    raw = load_rows()
    eligible = set(selected())
    ensure(len(raw)==(STOP-START).days*24,'incomplete archive')
    records = []
    runs = []
    prev = writer = None
    part = RAW/(NAME+'.part')
    deadline = time.monotonic()+2400
    try:
        for n,r in enumerate(raw.values()):
            h = r['hour']
            ensure(hour_of(h)==START+timedelta(hours=n),'wrong hour')
            src = RAW/key(hour_of(h),'orderbook')
            ensure(sha(src)==r['sha256'],'raw digest '+h)
            reasons = []
            if int(r['id_gaps']) or int(r['reversals']):
                reasons.append('갱신 번호 단절·역전')
            if int(r['clock_reversals']):
                reasons.append('수신 시각 역전')
            if float(r['max_ms'])>5000:
                reasons.append('5초 초과 공백')
            if not r['anchor'] or int(r['anchor'])+1!=int(r['first_id']):
                reasons.append('시작 스냅샷 미확인')
            ensure((h in eligible)==(not reasons),'inconsistent screen '+h)
            rec = dict(hour=h,segment='',row_group='',events=r['events'],status='',first_ns=r['first_ns'],
                       last_ns=r['last_ns'],first_id=r['first_id'],last_id=r['last_id'],
                       file=src.relative_to(ROOT).as_posix(),sha256=r['sha256'])
            records.append(rec)
            if not reasons:
                p = CACHE/(h.replace('/','_')+'.parquet')
                meta = p.with_suffix('.json')
                while wait and not meta.exists() and time.monotonic()<deadline:
                    time.sleep(5)
                info = json.loads(meta.read_text())
                ensure(info['raw_sha256']==r['sha256'],'replay digest')
                if info['status']=='insufficient_or_crossed':
                    reasons.append('10단계 부족 또는 호가 교차')
                else:
                    ensure(info['status']=='ok' and sha(p)==info['sha256'],'replay '+h)
            if reasons:
                rec['status']=' · '.join(reasons)
                prev = None
                continue
            a = pq.read_table(p)
            validate(a,r)
            if not linked(prev,r):
                runs.append(dict(segment=len(runs)+1,start_utc=h,end_exclusive_utc='',hours=0,events=0,
                                 row_group_start=sum(x['hours'] for x in runs)))
            run = runs[-1]
            rec.update(segment=run['segment'],row_group=run['row_group_start']+run['hours'],status='통과')
            run['hours']+=1
            run['events']+=len(a)
            run['end_exclusive_utc']=(hour_of(h)+timedelta(hours=1)).strftime('%Y-%m-%d/%H')
            a=a.add_column(0,'segment_id',pa.array(np.full(len(a),run['segment'],dtype='int32')))
            if writer is None:
                writer = pq.ParquetWriter(part,a.schema,compression='zstd',compression_level=2)
            writer.write_table(a,row_group_size=len(a))
            prev=r
            if n%120==0:
                print('packed',h,flush=True)
    finally:
        if writer is not None:
            writer.close()
    f = pq.ParquetFile(part)
    ensure(f.num_row_groups==sum(x['hours'] for x in runs) and
           f.metadata.num_rows==sum(x['events'] for x in runs),'consolidated file')
    for r in records:
        if r['segment']:
            g=f.metadata.row_group(r['row_group'])
            ensure(g.num_rows==int(r['events']) and g.column(0).statistics.min==g.column(0).statistics.max==r['segment']
                   and g.column(1).statistics.min==int(r['first_ns']) and g.column(1).statistics.max==int(r['last_ns']),'group metadata')
    f.close()
    final = RAW/NAME
    part.replace(final)
    save('index.csv',records,list(records[0]))
    save('segments.csv',sorted(runs,key=lambda x:-x['hours']),list(runs[0]))
    bridges(records)
    (OUT/'top10.sha256').write_text(sha(final)+'  '+NAME+'\n')
    print('hours',sum(x['hours'] for x in runs),'events',sum(x['events'] for x in runs),
          'segments',len(runs),'longest',max(runs,key=lambda x:x['hours']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--wait',action='store_true')
    pack(parser.parse_args().wait)
