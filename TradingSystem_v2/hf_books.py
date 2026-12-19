"""Audit independent Binance BTCUSDT spot depth and reconstruct sampled levels.
Never backfill the 2020-23 dataset. UTC cuts use only packets strictly before the cut.
"""
from free_market import RAW,OUT,HF,DATES,sha,pq,pa,pd,np
import pyarrow.compute as pc
STEP=360000
def files():
    for d in DATES:
        for kind in ['depth','snapshots','trades']:
            p=RAW/kind/(d+'.parquet')
            if p.is_file():
                yield dict(day=d,kind=kind,size=p.stat().st_size,rows=pq.ParquetFile(p).metadata.num_rows,
                    sha256=sha(p),link=HF+kind+'/binance/BTCUSDT/'+p.name+'?download=true')
def chunks(p,start):
    # Preserve packet boundaries when Parquet batches split one event.
    buf=[];end=start+STEP
    for b in pq.ParquetFile(p).iter_batches(batch_size=500000):
        if any(x.null_count for x in b.columns):raise ValueError('null '+str(p))
        for k,v in [('asset','BTCUSDT'),('exchange','binance')]:
            if not pc.all(pc.equal(b.column(k),v)).as_py():raise ValueError(k)
        if not pc.all(pc.is_in(b.column('side'),value_set=pa.array(['ask','bid']))).as_py():raise ValueError('side')
        t=b.column('timestamp_ms').to_numpy()
        if t[0]<end-STEP or t[-1]>=start+86400000 or (np.diff(t)<0).any():raise ValueError(str(p)+' clock')
        pos=0
        while t[-1]>=end:
            j=t.searchsorted(end)
            if j>pos:buf.append(b.slice(pos,j-pos))
            yield end,buf
            pos=j;buf=[];end+=STEP
        buf.append(b.slice(pos))
    yield end,buf

def run():
    OUT.mkdir(exist_ok=True,parents=True)
    meta=pd.DataFrame(files())
    meta.to_csv(OUT/'hf_files.csv',index=False)
    dates=[];result=[]
    prev_day=None;last=None
    for day in DATES:
        start=pd.Timestamp(day,tz='UTC').value//1000000
        if start!=prev_day:last=None
        prev_day=start+86400000
        p=RAW/'snapshots'/(day+'.parquet')
        snaps=[]
        if p.exists():
            for (ts,uid),df in pd.read_parquet(p).groupby(['timestamp_ms','last_update_id']):
                assert (df.exchange=='binance').all() and (df.asset=='BTCUSDT').all()
                snaps.append((int(ts),int(uid),df))
        fills=pd.read_parquet(RAW/'trades'/(day+'.parquet'),columns=['timestamp_ms','trade_id','price','quantity'])
        tids=fills.trade_id.to_numpy()
        ft=fills.timestamp_ms.to_numpy()
        assert np.isfinite(fills.to_numpy()).all() and (fills.price>0).all() and (fills.quantity>0).all()
        gaps=0;accepted=0;bad=0;prev_u=None;events=0;bridged=False
        for cut,buf in chunks(RAW/'depth'/(day+'.parquet'),start):
            if not buf:continue
            a=pa.Table.from_batches(buf)
            t=a['timestamp_ms'].to_numpy()
            u=a['last_update_id'].to_numpy()
            first=a['first_update_id'].to_numpy()
            ix=np.r_[0,np.flatnonzero(np.diff(u)!=0)+1]
            if np.any(np.diff(t)<0) or np.any(np.diff(u)<0) or (first>u).any():raise ValueError(day+' sequence')
            events+=len(ix)
            gaps+=int((first[ix[1:]]>u[ix[:-1]]+1).sum())+int(prev_u is not None and first[0]>prev_u+1)
            prev_u=int(u[-1])
            while snaps and snaps[0][0]<cut:
                ts,sid,df=snaps.pop(0)
                if last is not None and sid<=last:continue
                last=sid;book={}
                for side,sgn in [('ask',1),('bid',-1)]:
                    z=df[df.side==side]
                    book.update(zip(sgn*z.price,z.quantity))
                lo=-df[df.side=='bid'].price.min()
                hi=df[df.side=='ask'].price.max()
            if last is None:continue
            j=u.searchsorted(last,side='right')
            if j==len(u):continue
            starts=ix[ix>=j]
            if first[j]>last+1 or (first[starts[1:]]>u[starts[:-1]]+1).any():
                last=None;continue
            last=int(u[-1])
            price=a['price'].to_numpy()[j:]
            q=a['quantity'].to_numpy()[j:]
            if not (np.isfinite(price).all() and np.isfinite(q).all() and (price>0).all() and (q>=0).all()):raise ValueError(day)
            key=np.where(pc.equal(a['side'].slice(int(j)),'bid').to_numpy(),-price,price)
            keep=~pd.Index(key).duplicated(keep='last')
            for k,v in zip(key[keep].tolist(),q[keep].tolist()):
                if v:book[k]=v
                else:book.pop(k,None)
            times=t[starts[-125:]]
            if len(times)<125 or times[0]<cut-90000 or cut-times[-1]>5000 or np.diff(times).max()>5000:continue
            if ts>=times[0]:continue
            keys=np.fromiter(book,dtype=float)
            bids=np.sort(keys[(keys<0)&(keys<=lo)])[:10]
            asks=np.sort(keys[(keys>0)&(keys<=hi)])[:10]
            if len(bids)<10 or len(asks)<10 or -bids[0]>=asks[0]:
                bad+=1;continue
            row=dict(day=day,cut_ms=cut,last_received_ms=int(t[-1]),last_update_id=last,anchor_id=sid,anchor_ms=ts)
            for side,levels in [('bid',bids),('ask',asks)]:
                for i,k in enumerate(levels,1):
                    row[f'{side}_px{i}']=abs(k);row[f'{side}_qty{i}']=book[k]
            result.append(row);accepted+=1
            if ts<start:bridged=True
        dates.append(dict(day=day,updates=events,depth_id_gaps=gaps,trades=len(ft),trade_id_breaks=int((np.diff(tids)!=1).sum()),
            trade_clock_reversals=int((np.diff(ft)<0).sum()),snapshots=len(meta[(meta.day==day)&(meta.kind=='snapshots')]),carry_used=bridged,
            valid_cuts=accepted,insufficient_or_crossed=bad))
        print(dates[-1],flush=True)
        pd.DataFrame(dates).to_csv(OUT/'hf_days.csv',index=False)
        pd.DataFrame(result).to_csv(OUT/'hf_top10_6min.csv',index=False)
if __name__=='__main__':run()
