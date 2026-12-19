"""Compare the final top 10 in one hour against the next hour's same-ID snapshot."""
from concurrent.futures import ThreadPoolExecutor
import json
import time
import numpy as np
import pyarrow.parquet as pq
import pyarrow.compute as pc
from spot_replay import FIELDS, CACHE, load_rows, selected
from spot_pack import linked
from spot_archive import key, RAW, hour_of, save, ensure


def compare(pair):
    before,after=pair
    h=after['hour']
    files=[CACHE/(r['hour'].replace('/','_')+'.json') for r in pair]
    deadline=time.monotonic()+1200
    for meta in files:
        while not meta.exists() and time.monotonic()<deadline:
            time.sleep(3)
        if json.loads(meta.read_text())['status']!='ok':
            return
    p=files[0].with_suffix('.parquet')
    table=pq.ParquetFile(p).read(use_threads=False)
    end=np.asarray([table[k][-1].as_py() for k in FIELDS])
    uid=table['last_update_id'][-1].as_py()
    ensure(uid==int(after['anchor']),'mismatched ID')
    prices=[]
    sizes=[]
    bid=[]
    for b in pq.ParquetFile(RAW/key(hour_of(h),'orderbook')).iter_batches(
            batch_size=8192,columns=['event_type','side','price','quantity','final_update_id'],use_threads=False):
        n=pc.index(b['event_type'],'update').as_py()
        a=b if n<0 else b.slice(0,n)
        if len(a):
            ensure(pc.all(pc.equal(a['final_update_id'],uid)).as_py(),'snapshot ID')
            prices.extend(a['price'].to_pylist())
            sizes.extend(a['quantity'].to_pylist())
            bid.extend(pc.equal(a['side'],'bid').to_pylist())
        if n>=0:
            break
    x=np.asarray(prices,dtype=float)
    y=np.asarray(sizes,dtype=float)
    m=np.asarray(bid)
    bi=np.where(m)[0][np.argsort(-x[m])[:10]]
    ai=np.where(~m)[0][np.argsort(x[~m])[:10]]
    start=np.r_[x[bi],y[bi],x[ai],y[ai]]
    return dict(hour=h,last_update_id=uid,different_fields=int((end!=start).sum()))


if __name__=='__main__':
    records=load_rows()
    a=[records[h] for h in sorted(selected())]
    pairs=[(x,y) for x,y in zip(a,a[1:]) if linked(x,y)]
    results=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,r in enumerate(pool.map(compare,pairs)):
            if r:
                results.append(r)
                if r['different_fields']:
                    print('mismatch',r,flush=True)
            if i%250==0:
                print('compared',i,flush=True)
    save('boundaries.csv',results,['hour','last_update_id','different_fields'])
    print('comparisons',len(results),'mismatches',sum(r['different_fields']>0 for r in results),flush=True)
