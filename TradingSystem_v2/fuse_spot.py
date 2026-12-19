"""Binance spot event replay from two recorders, keyed by exact exchange IDs."""
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc
from recover_spot import BASE,OUT,CACHE,Book,packets,ensure,sha,FIELDS,LIMIT,H
from free_market import RAW,HF

def independent(path,low,high):
    # Load only the target ID range. Do not assume a row group is a packet.
    for batch in pq.ParquetFile(path).iter_batches(250000):
        ids=batch.column('last_update_id').to_numpy()
        if ids.max()<low or ids.min()>high:continue
        arr=batch.filter(pa.array((ids>=low)&(ids<=high)))
        if not len(arr):continue
        ensure(not any(x.null_count for x in arr.columns),'null')
        for col,name in [('asset','BTCUSDT'),('exchange','binance')]:
            ensure(pc.all(pc.equal(arr.column(col),name)).as_py(),'instrument')
        ensure(pc.all(pc.is_in(arr.column('side'),value_set=pa.array(['ask','bid']))).as_py(),'side')
        yield arr

def lookup(tape,low,high):
    if tape is None:return {}
    ids=tape['last_update_id'].to_numpy()
    arr=tape.slice(int(ids.searchsorted(low)),int(ids.searchsorted(high,'right')-ids.searchsorted(low)))
    if not len(arr):return {}
    t,e,f,u,p,q=[arr[c].to_numpy() for c in ('timestamp_ms','exchange_ts','first_update_id','last_update_id','price','quantity')]
    ensure((p>0).all() and (q>=0).all() and np.isfinite(p+q).all() and (f<=u).all(),'quote')
    ixs=np.r_[0,1+np.flatnonzero(np.diff(u))].tolist()
    same=np.diff(u)==0
    ensure(all((np.diff(col)[same]==0).all() for col in (t,e,f)),'packet split')
    prices=np.where(pc.equal(arr['side'],'bid').to_numpy(),-p,p).tolist()
    sizes=q.tolist()
    return {int(u[i]):(int(t[i])*1000000,int(e[i]),int(f[i]),int(u[i]),prices,sizes,i,j)
        for i,j in zip(ixs,ixs[1:]+[len(u)])}

def hour(src,extra,book,last_received,nxt):
    key=src['hour'];start=pd.Timestamp(key.replace('/',' ')+':00',tz='UTC').value
    markers={};ch={}
    for snap,t,e,f,u,p,q,i,j in packets(src):
        if snap:
            anch=Book(p[i:j],q[i:j],u)
            if u in markers:ensure(markers[u][1].top()==anch.top(),'inconsistent reset')
            markers[u]=(t,anch)
        else:
            ensure(u not in ch,'duplicate')
            ch[u]=(t,e,f,u,p,q,i,j)
    if not book and int(src['first_id'])-1 not in markers:return None,None,0
    initial=book.uid if book else int(src['first_id'])-1
    ids=sorted(set(ch)|set(extra)|set(markers))
    vals=[];meta=[];skew=matched=added=fast=skipped=checks=lost=0
    group=0;restart=True;watermark=last_received
    for u in ids:
        if u in ch or u in extra:
            rec=ch.get(u) or extra[u]
            source=0
            if u not in ch:
                source=1;added+=1
            elif u in extra:
                t,e,f,_,p,q,i,j=ch[u];a,b,c,_,x,y,l,r=extra[u]
                ensure(f==c and j-i==r-l and
                    ((p[i:j]==x[l:r] and q[i:j]==y[l:r]) or
                     sorted(zip(p[i:j],q[i:j]))==sorted(zip(x[l:r],y[l:r]))),'different packet '+key+str(u))
                matched+=1
                skew=max(skew,abs(e-b))
                if a<t and abs(e-b)<=1:
                    rec=extra[u];fast+=1;source=1
            t,e,f,_,p,q,i,j=rec
            # A later packet cannot be used before all its predecessors arrived.
            watermark=max(t,watermark)
            if book is None or f!=book.uid+1:
                book=None;lost+=1;restart=True
            else:
                top=book.apply(f,u,p,q,i,j)
                if top is None or abs(watermark-e*1000000)>LIMIT or not start<=watermark<start+H:
                    skipped+=1;restart=True
                else:
                    if restart or watermark-last_received>LIMIT:group+=1
                    restart=False;last_received=watermark
                    vals.append(top);meta.append((group,watermark,e,f,u,t,source))
        if u in markers:
            ts,anch=markers[u]
            if book is not None and book.uid==u and book.top() is not None:
                ensure(book.top()==anch.top(),'independent snapshot mismatch '+key);checks+=1
            else:
                book=anch;restart=True;watermark=max(watermark,ts)
    if not vals:return None,book,last_received
    z=np.asarray(meta,dtype='int64');v=np.array(vals)
    same=np.diff(z[:,0])==0
    ensure(np.all(np.diff(z[:,1])>=0) and np.all(np.diff(z[:,1])[same]<=LIMIT)
      and np.all(z[1:,3][same]==z[:-1,4][same]+1) and np.all(z[:,1]>=z[:,5]),'sequence')
    ensure(np.all(v>0) and np.all(v[:,0]<v[:,20]) and np.all(np.diff(v[:,:10],axis=1)<0)
      and np.all(np.diff(v[:,20:30],axis=1)>0),'depth')
    terminal='unavailable'
    if nxt and book and book.top() is not None:
        s,t,e,f,u,p,q,i,j=next(packets(nxt))
        if s and u==book.uid:
            ensure(Book(p[i:j],q[i:j],u).top()==book.top(),'terminal mismatch')
            terminal='match'
    full=bool(len(z)==len(ch)+added and group==1 and z[0,3]==initial+1 and start<=z[0,1]<=start+LIMIT
          and start+H-LIMIT<=z[-1,1]<start+H and matched>0 and skew<=1)
    data=dict(zip(['segment','received_time','event_time','first_id','last_id','raw_ns','source_hf'],z.T))
    data.update(zip(FIELDS,v.T))
    target=CACHE/('dual_'+key.replace('/','_')+'.parquet')
    table=pa.table(data);pq.write_table(table,target,compression='zstd')
    ensure(pq.read_table(target).equals(table),'round trip')
    return dict(hour=key,full=full,matched=matched,added=added,faster=fast,max_event_skew_ms=skew,anchor=initial,kept=len(z),segments=group,
        lost=lost,invalid=skipped,checks=checks,terminal=terminal,digest=sha(target)),book,last_received

def process(days):
    index=pd.read_csv(BASE/'index.csv').to_dict('records')
    book=None;last=0;out=[]
    for day in days:
        path=RAW/'depth'/(day+'.parquet')
        jobs=[i for i,r in enumerate(index) if r['hour'][:10]==day and r['status']!='통과']
        if not jobs:continue
        lo=index[jobs[0]]['first_id'];hi=index[jobs[-1]]['last_id']
        batches=list(independent(path,lo,hi))
        if not batches:continue
        tape=pa.Table.from_batches(batches)
        ensure((np.diff(tape['last_update_id'].to_numpy())>=0).all(),'HF order')
        digest=sha(path)
        for i in jobs:
            src=index[i];nxt=index[i+1] if i+1<len(index) else None;key=src['hour']
            if key=='2026-09-22/21':
                for snap,t,e,f,u,p,q,m,n in packets(index[i-1]):
                    if snap:book=Book(p[m:n],q[m:n],u)
                    else:ensure(book.apply(f,u,p,q,m,n) is not None,'initialization')
                    last=t
            elif not '2026-09-22/22'<=key<='2026-09-23/08':
                book=None;last=0
            high=nxt['first_id']-1 if key=='2026-09-22/21' else src['last_id']
            extra=lookup(tape,src['first_id'],high)
            try:
                record,book,last=hour(src,extra,book,last,nxt)
            except ValueError as ex:
                print('rejected',key,str(ex),flush=True);book=None;last=0;continue
            if record:
                record.update(hf_sha256=digest,link=path.relative_to(RAW.parent.parent).as_posix())
                print(key,record['full'],record['matched'],record['added'],record['kept'],flush=True)
                out.append(record)
        del tape,batches
    return out

def main():
    available=set(pd.read_csv(BASE/'index.csv').hour.str[:10])
    days=sorted(p.stem for p in (RAW/'depth').glob('*.parquet') if p.stem in available)
    jobs=[[d] for d in days if d not in ('2026-09-22','2026-09-23')]+[['2026-09-22','2026-09-23']]
    jobs=[group for group in jobs if all(day in days for day in group)]
    jobs.reverse()
    with ProcessPoolExecutor(3) as pool:
        result=[r for batch in pool.map(process,jobs) for r in batch]
    a=pd.DataFrame(result).sort_values('hour')
    a.to_csv(OUT/'dual.csv',index=False)
    print(a[['full','matched','added','kept']].sum())
if __name__=='__main__':main()

