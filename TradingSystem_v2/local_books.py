"""Replay spot depth by reception time. No interpolation or extrapolation beyond snapshot bounds."""
from bisect import bisect_left
from collections import Counter
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from local_archives import RAW, OUT, CACHE, digest
from prior.lob_processor import LOBWindowProcessor
from hf_books import chunks

STEP = 60000
PROC = LOBWindowProcessor()


def inventory():
    paths = {}
    rows = []
    for p in sorted(RAW.glob('*.parquet')):
        f = pq.ParquetFile(p)
        fields = f.schema.names
        kind = 'trades' if 'trade_id' in fields else 'depth' if 'first_update_id' in fields else 'snapshots'
        day = p.name[:10]
        assert kind not in paths.setdefault(day,{})
        paths[day][kind] = p
        rows.append((day,kind,p.name,f.metadata.num_rows,digest(p)))
    pd.DataFrame(rows,columns='day kind file rows sha256'.split()).to_csv(OUT/'parquet.csv',index=False)
    return paths


def validated(p):
    a = pq.read_table(p)
    assert not any(c.null_count for c in a.columns)
    for k,v in [('exchange','binance'),('asset','BTCUSDT')]:
        assert pc.all(pc.equal(a[k],v)).as_py()
    df = a.drop(['asset','exchange']).to_pandas()
    assert np.isfinite(df.price+df.quantity).all() and (df.price>0).all() and (df.quantity>0).all()
    return df


class Book:
    def __init__(self, ts, uid, df):
        self.ts, self.anchor, self.uid = ts, uid, uid
        assert set(df.side)=={'bid','ask'}
        self.book = {}
        self.bounds = {}
        for side,s in [('bid',-1),('ask',1)]:
            z = df[df.side==side]
            assert z.price.is_unique and len(z)>=10
            self.book[s] = dict(zip(s*z.price,z.quantity))
            self.bounds[s] = max(self.book[s])
        assert -min(self.book[-1])<min(self.book[1])

    def update(self,k,v,keys=None):
        s = -1 if k<0 else 1
        if k>self.bounds[s]:
            return
        b = self.book[s]
        if v:
            if keys is not None and k not in b:
                keys[s].insert(bisect_left(keys[s],k),k)
            b[k] = v
        elif k in b:
            del b[k]
            if keys is not None:
                keys[s].pop(bisect_left(keys[s],k))

    def replay(self,k,v,starts):
        # Only the final value per level matters before the requested sequence.
        n = starts[0] if len(starts) else len(k)
        keep = ~pd.Index(k[:n]).duplicated(keep='last')
        for px,qty in zip(k[:n][keep].tolist(),v[:n][keep].tolist()):
            self.update(px,qty)
        if not len(starts):
            return None
        keys = {s:sorted(b) for s,b in self.book.items()}
        states = []
        for i,j in zip(starts,np.r_[starts[1:],len(k)]):
            for px,qty in zip(k[i:j].tolist(),v[i:j].tolist()):
                self.update(px,qty,keys)
            bid,ask = keys[-1][:10],keys[1][:10]
            if len(bid)<10 or len(ask)<10 or -bid[0]>=ask[0]:
                continue
            states.append(([-x for x in bid],[self.book[-1][x] for x in bid],
                           ask,[self.book[1][x] for x in ask]))
        if len(states)==len(starts):
            return np.asarray(states).transpose(1,0,2)


def trades(df,day,start):
    t = df.timestamp_ms.to_numpy()
    ids = df.trade_id.to_numpy()
    assert t[0]>=start and t[-1]<start+86400000 and (np.diff(t)>=0).all()
    assert (np.diff(ids)>0).all()
    breaks = np.r_[0,np.cumsum(np.diff(ids)!=1)]
    vol = df.quantity.to_numpy()
    sums = np.c_[vol,np.where(df.buyer_maker,-vol,vol)].cumsum(axis=0)
    sums = np.vstack(([0.,0.],sums))
    # Execution proxy is the first reported trade at least 1 second after the decision.
    cuts = np.arange(start,start+86400000,STEP)
    px = df.price.to_numpy()
    ex = df.exchange_ts.to_numpy()
    table = pd.DataFrame(dict(cut_ms=cuts))
    for h in [0,1,10,60,360,3600]:
        target = cuts+1000*(1+h)
        idx = t.searchsorted(target).clip(max=len(t)-1)
        ok = (t[idx]>=target)&(t[idx]-target<=5000)
        if not h:
            base = idx
            table['entry_ms'] = t[idx]
            table['entry'] = np.where(ok & (ex[idx]>=cuts),px[idx],np.nan)
        else:
            valid = ok & (idx>base) & (breaks[idx]==breaks[base]) & (ex[idx]>=cuts+h*1000)
            table['r'+str(h)] = np.where(valid,px[idx]/table.entry-1,np.nan)
    table.to_csv(CACHE/(day+'_labels.csv'),index=False)
    return t,sums,breaks


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    CACHE.mkdir(exist_ok=True,parents=True)
    book = prev_day = prev_uid = None
    days = []
    for day,paths in inventory().items():
        start = pd.Timestamp(day,tz='UTC').value//1000000
        if start!=prev_day:
            book = prev_uid = None
        prev_day = start+86400000
        ft,sums,br = trades(validated(paths['trades']),day,start)
        snaps = []
        if 'snapshots' in paths:
            for (ts,sid),df in validated(paths['snapshots']).groupby(['timestamp_ms','last_update_id']):
                assert start<=ts<prev_day
                snaps.append(Book(ts,sid,df))
        stats = Counter(snapshots=len(snaps),trade_breaks=int(br[-1]),trades=len(ft))
        rows,seq = [],[]
        for end,buf in chunks(paths['depth'],start):
            if not buf:
                continue
            a = pa.Table.from_batches(buf)
            t,u,f,p,q = [a[c].to_numpy() for c in ['timestamp_ms','last_update_id','first_update_id','price','quantity']]
            assert np.isfinite(p+q).all() and (q>=0).all() and (p>0).all() and (f<=u).all()
            assert (np.diff(t)>=0).all() and (np.diff(u)>=0).all()
            assert not ((np.diff(u)==0)&((np.diff(t)!=0)|(np.diff(f)!=0))).any()
            key = np.where(pc.equal(a['side'],'bid').to_numpy(),-p,p)
            l = 0
            for cut in range(end-5*STEP,end+1,STEP):
                i,l = l,int(t.searchsorted(cut))
                while snaps and snaps[0].ts<cut:
                    snap = snaps.pop(0)
                    if book is None or snap.uid>book.uid:
                        book = snap
                if i==l:
                    continue
                ix = np.r_[i,i+1+np.flatnonzero(np.diff(u[i:l]))]
                stats['events'] += len(ix)
                stats['depth_breaks'] += int((f[ix[1:]]>u[ix[:-1]]+1).sum())+int(prev_uid is not None and f[i]>prev_uid+1)
                prev_uid = u[l-1]
                if book is None:
                    stats['no_anchor']+=1
                    continue
                ix = ix[u[ix]>book.uid]
                if not len(ix):
                    continue
                j = ix[0]
                if f[j]>book.uid+1 or (f[ix[1:]]>u[ix[:-1]]+1).any():
                    book = None
                    stats['lost_sync']+=1
                    continue
                book.uid = u[l-1]
                tail = ix[-125:]
                times = t[tail]
                ok = len(tail)==125 and times[0]>book.ts and cut-times[-1]<=5000 and np.diff(times).max()<=5000
                state = book.replay(key[j:l],q[j:l],tail-j if ok else [])
                if state is None:
                    stats['bounds_or_cross' if ok else 'timing']+=1
                    continue
                pos = ft.searchsorted(times)
                if pos[0]==0 or pos[-1]>=len(ft) or br[pos[-1]-1]!=br[pos[0]-1] or times[-1]-ft[pos[-1]-1]>5000:
                    stats['trade_filter']+=1
                    continue
                total,signed = np.diff(sums[pos],axis=0,prepend=sums[pos[:1]]).T
                sign = np.divide(signed,total,out=np.zeros_like(total),where=total>0).clip(-1,1)
                feat = PROC.compute_40_lob_features(*state,total,sign)
                assert np.isfinite(feat).all()
                seq.append(PROC.zscore_window(feat[-100:]))
                b,bv,a_,av = state
                mid = (b[:,0]+a_[:,0])/2
                rows.append(dict(cut_ms=cut,last_ms=times[-1],anchor_ms=book.ts,uid=book.uid,bid=b[-1,0],ask=a_[-1,0],
                    spread=(a_[-1,0]-b[-1,0])/mid[-1],imb1=(bv[-1,0]-av[-1,0])/(bv[-1,0]+av[-1,0]),
                    imb10=(bv[-1].sum()-av[-1].sum())/(bv[-1].sum()+av[-1].sum()),
                    depth=bv[-1].sum()+av[-1].sum(),momentum=mid[-1]/mid[-101]-1,
                    flow=signed[-100:].sum()/max(1e-10,total[-100:].sum()),volume=total[-100:].sum(),
                    ofi=feat[-100:,33].mean()))
        pd.DataFrame(rows).to_csv(CACHE/(day+'_book.csv'),index=False)
        np.save(CACHE/(day+'.npy'),np.asarray(seq,dtype=np.float32).reshape(-1,40,100))
        days.append(dict(day=day,windows=len(rows),**stats))
        pd.DataFrame(days).fillna(0).to_csv(OUT/'days.csv',index=False)
        print(days[-1],flush=True)


if __name__=='__main__':
    main()

