"""Replay rejected Binance spot hours into independently anchored subsegments.
Preserve strict report and all raw inputs. UTC receive time is the knowledge clock.
"""
from pathlib import Path
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
import hashlib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc
from spot_replay import FIELDS
from spot_archive import ROOT,sha,ensure

BASE=ROOT/'results/chd_spot'
OUT=ROOT/'results/recovery'
CACHE=ROOT/'artifacts/recovery'
H=3600_000_000_000
LIMIT=5_000_000_000
class Book:
    def __init__(self,px,qty,uid):
        self.depth=dict(zip(px,qty))
        self.levels=[sorted(x for x in self.depth if x<0),sorted(x for x in self.depth if x>0)]
        ensure(len(px)==len(self.depth) and min(qty)>0,'snapshot')
        ensure(min(map(len,self.levels))>=10 and -self.levels[0][0]<self.levels[1][0],'spread')
        self.bound=[z[-1] for z in self.levels]
        self.uid=uid

    def apply(self,first,last,prices,quantities,i,j):
        ensure(first<=self.uid+1<=last,'ID discontinuity')
        for k in range(i,j):
            p=prices[k];q=quantities[k];side=int(p>0)
            if p>self.bound[side]:continue
            lv=self.levels[side]
            if q>0:
                if p not in self.depth:lv.insert(bisect_left(lv,p),p)
                self.depth[p]=q
            elif p in self.depth:
                lv.pop(bisect_left(lv,p))
                del self.depth[p]
        self.uid=last
        return self.top()

    def top(self):
        b,a=[z[:10] for z in self.levels]
        if len(b)<10 or len(a)<10 or -b[0]>=a[0]:return None
        return [-x for x in b]+[self.depth[x] for x in b]+a+[self.depth[x] for x in a]

def packets(src):
    p=ROOT/src['file']
    ensure(sha(p)==src['sha256'],'source hash')
    a=pq.read_table(p,columns=['event_type','side','price','quantity','received_time','event_time',
                               'first_update_id','final_update_id'])
    t=a['received_time'].to_numpy();e=a['event_time'].to_numpy()
    f=pc.fill_null(a['first_update_id'],0).to_numpy()
    u=a['final_update_id'].to_numpy(); s=pc.equal(a['event_type'],'snapshot').to_numpy()
    px=pc.cast(a['price'],pa.float64()).to_numpy()
    qty=pc.cast(a['quantity'],pa.float64()).to_numpy()
    ensure((px>0).all() and (qty>=0).all() and np.isfinite(px+qty).all(),'price or qty')
    signed=np.where(pc.equal(a['side'],'bid').to_numpy(),-px,px).tolist()
    sizes=qty.tolist()
    ids=np.r_[0,1+np.flatnonzero((u[1:]!=u[:-1])|(t[1:]!=t[:-1])|(s[1:]!=s[:-1]))].tolist()
    ensure(sum(not s[i] for i in ids)==int(src['events']),'packet count')
    for i,j in zip(ids,ids[1:]+[len(t)]):
        yield bool(s[i]),int(t[i]),int(e[i]),int(f[i]),int(u[i]),signed,sizes,i,j

def replay(job):
    src,prior,nxt,control=job
    hour=src['hour'];start=pd.Timestamp(hour.replace('/',' ')+':00',tz='UTC').value
    book=None;last_received=0
    if hour=='2026-09-22/21':
        # This hour can be continued only from the exact preceding state.
        for snap,t,e,f,u,p,q,i,j in packets(prior):
            if snap:book=Book(p[i:j],q[i:j],u)
            else:ensure(book.apply(f,u,p,q,i,j) is not None,'previous hour depth')
            last_received=t
        ensure(book.uid+1==int(src['first_id']),'prior link')
    m=int(src['events'])
    levels=np.zeros((m,40));meta=np.zeros((m,5),dtype=np.int64)
    saved=0;segment=0;bad=0;noanchor=0;delayed=0;clock=0;snaps=0
    restarted=True;watermark=last_received
    for snap,t,e,f,u,p,q,i,j in packets(src):
        watermark=max(watermark,t)
        if snap:
            book=Book(p[i:j],q[i:j],u)
            snaps+=1;restarted=True
            continue
        if book is None or f>book.uid+1 or u<=book.uid:
            book=None;noanchor+=1;restarted=True
            continue
        v=book.apply(f,u,p,q,i,j)
        reason=None
        if t<watermark or t<=0 or e*1000000>t+LIMIT:
            clock+=1;reason='clock'
        elif t-e*1000000>LIMIT:
            delayed+=1;reason='stale'
        elif v is None:
            bad+=1;reason='depth'
        if reason:
            restarted=True
            continue
        if restarted or t-last_received>LIMIT:
            segment+=1
        restarted=False
        last_received=t
        levels[saved]=v;meta[saved]=[segment,t,e,f,u];saved+=1
    ensure(m==saved+noanchor+bad+clock+delayed,'accounting')
    target=CACHE/(hour.replace('/','_')+'.parquet')
    boundary='unavailable'
    if saved:
        v=levels[:saved];z=meta[:saved]
        ensure(np.all(v>0) and np.all(v[:,0]<v[:,20]) and np.all(np.diff(v[:,:10],axis=1)<0)
            and np.all(np.diff(v[:,20:30],axis=1)>0),'prices')
        same=np.diff(z[:,0])==0
        ensure(np.all(np.diff(z[:,1])>=0) and np.all(np.diff(z[:,1])[same]<=LIMIT)
           and np.all(z[1:,3][same]==z[:-1,4][same]+1),'sequence')
        if nxt and book is not None and book.top() is not None:
            anchor=next(packets(nxt))
            s,t,e,f,u,p,q,i,j=anchor
            if s and u==book.uid:
                boundary='match' if np.array_equal(Book(p[i:j],q[i:j],u).top(),book.top()) else 'mismatch'
        if control:
            original=pq.ParquetFile(ROOT/'data/chd_spot/BTCUSDT_spot_L2_top10_20260912_20261211.parquet')
            old=original.read_row_group(int(src['row_group']))
            ensure(len(old)==saved and np.array_equal(old['received_time'].to_numpy(),z[:,1])
                 and all(np.array_equal(old[k].to_numpy(),v[:,col]) for col,k in enumerate(FIELDS)), 'control mismatch')
        data=dict(zip(['segment','received_time','event_time','first_id','last_id'],z.T))
        data.update(dict(zip(FIELDS,v.T)))
        table=pa.table(data);pq.write_table(table,target,compression='zstd')
        ensure(pq.read_table(target).equals(table),'round trip')
    return dict(hour=hour,control=control,events=m,kept=saved,segments=segment,snapshots=snaps,
                no_anchor=noanchor,depth=bad,clock=clock,stale=delayed,boundary=boundary,
                digest=sha(target) if saved else '',source=src['sha256'])

def main():
    CACHE.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    items=pd.read_csv(BASE/'index.csv').to_dict('records')
    controls=[i for i,x in enumerate(items) if x['status']=='통과']
    controls={controls[i] for i in np.linspace(0,len(controls)-1,12,dtype=int)}
    jobs=[(x,items[i-1] if i else None,items[i+1] if i+1<len(items) else None,i in controls)
          for i,x in enumerate(items) if x['status']!='통과' or i in controls]
    with ProcessPoolExecutor(3) as pool:
        rows=[]
        for row in pool.map(replay,jobs):
            rows.append(row)
            if len(rows)%10==0:print(len(rows),row['hour'],flush=True)
    a=pd.DataFrame(rows)
    a.to_csv(OUT/'replay.csv',index=False)
    test=a[~a.control]
    print(test[['events','kept','no_anchor','depth','clock','stale']].sum())
    print(test.boundary.value_counts())
    print(test.query('kept==events and segments==1').hour.tolist())
if __name__=='__main__': main()
