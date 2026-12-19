"""Observed quote replay for held-out December predictions. No orders, UTC ms."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from local_books import Book,validated,chunks
from local_archives import ROOT,RAW,OUT,digest

DEST = ROOT/'results/lob_followup'
DELAYS = (100,1000,3000,5000)
SIZES = (.001,.01,.1,1.0)


def sweep(levels,qty):
    remaining = qty
    cost = 0.
    for px,available in levels:
        taken = min(remaining,available)
        cost += taken*px
        remaining -= taken
        if remaining<=1e-12:
            return cost/qty
    return np.nan


def replay(files,targets):
    state = None
    seq = 0
    out = []
    for day,g in files.groupby('day'):
        start = pd.Timestamp(day,tz='UTC').value//1000000
        paths = {row.kind:RAW/row.file for row in g.itertuples()}
        assert all(digest(RAW/row.file)==row.sha256 for row in g.itertuples())
        snaps = []
        if 'snapshots' in paths:
            for (ts,uid),z in validated(paths['snapshots']).groupby(['timestamp_ms','last_update_id']):
                snaps.append(Book(ts,uid,z))
        for end,buf in chunks(paths['depth'],start):
            if not buf:
                state = None
                continue
            a = pa.Table.from_batches(buf)
            t,e,u,f,p,q = (a[c].to_numpy() for c in ['timestamp_ms','exchange_ts','last_update_id','first_update_id','price','quantity'])
            key = np.where(pc.equal(a['side'],'bid').to_numpy(),-p,p)
            assert (np.diff(t)>=0).all() and (np.diff(u)>=0).all() and (e<=t).all()
            ix = np.r_[0,1+np.flatnonzero(np.diff(u))]
            assert (np.diff(e[ix])>=0).all()
            # First change packet timestamped at or after simulated order arrival.
            due = targets[(targets>=end-360000)&(targets<end)]
            slots = np.searchsorted(e[ix],due)
            todo = {}
            for ts,j in zip(due,slots):
                if j<len(ix) and e[ix[j]]-ts<=500 and t[ix[j]]-ts<=1000:
                    todo.setdefault(j+1,[]).append(ts)
            # Flush a previous packet group before each snapshot or gap.
            boundaries = set(todo)|{len(ix)}
            boundaries.update((1+np.flatnonzero(f[ix[1:]]>u[ix[:-1]]+1)).tolist())
            for sn in snaps:
                if sn.ts<end:
                    boundaries.add(int(t[ix].searchsorted(sn.ts)))
            pos = 0
            for stop in sorted(boundaries):
                if pos>=stop:
                    continue
                while snaps and snaps[0].ts<=t[ix[pos]]:
                    sn = snaps.pop(0)
                    if state is None or sn.uid>state.uid:
                        seq += 1
                        state = sn
                group = ix[pos:stop]
                pos = stop
                if state is None:
                    continue
                group = group[u[group]>state.uid]
                if len(group)==0:
                    continue
                if f[group[0]]>state.uid+1:
                    state = None
                    continue
                assert (f[group[1:]]<=u[group[:-1]]+1).all()
                lo,hi = group[0],ix[stop] if stop<len(ix) else len(u)
                state.replay(key[lo:hi],q[lo:hi],[])
                state.uid = u[hi-1]
                if stop not in todo:
                    continue
                bids,asks = [[(abs(k),b[k]) for k in sorted(b)[:10]] for b in [state.book[-1],state.book[1]]]
                if min(len(bids),len(asks))<10 or bids[0][0]>=asks[0][0]:
                    continue
                for ts in todo[stop]:
                    if state.ts>ts:
                        continue
                    row = dict(target=ts,exchange=e[hi-1],received=t[hi-1],segment=seq,
                               bid=bids[0][0],ask=asks[0][0],anchor=state.ts)
                    for size in SIZES:
                        row['buy'+str(size)] = sweep(asks,size)
                        row['sell'+str(size)] = sweep(bids,size)
                    out.append(row)
        print(day,len(out),flush=True)
    return pd.DataFrame(out).set_index('target').sort_index()


def run(reuse=False):
    DEST.mkdir(exist_ok=True,parents=True)
    p = pd.read_csv(OUT/'predictions.csv.gz')
    p = p[p.cut_ms%(1000*np.maximum(p.h,60))==0].copy()
    files = pd.read_csv(OUT/'parquet.csv')
    files = files[files.day.isin(p.day)]
    assert pd.DatetimeIndex(pd.to_datetime(files.day.unique())).to_series().diff().dropna().eq(pd.Timedelta('1D')).all()
    targets = np.unique(np.concatenate([p.cut_ms.to_numpy()+d+1000*p.h.to_numpy()*k for d in DELAYS for k in [0,1]]))
    path = DEST/'quotes.csv'
    if reuse:
        q = pd.read_csv(path,index_col='target')
    else:
        q = replay(files,targets)
        q.to_csv(path)
    assert q.index.is_unique and (q.exchange>=q.index).all() and (q.ask>q.bid).all()
    rows = []
    ledgers = []
    for delay in DELAYS:
        entry = q.reindex(p.cut_ms+delay).set_axis(p.index)
        exit_ = q.reindex(p.cut_ms+delay+p.h*1000).set_axis(p.index)
        for size in SIZES:
            buy,sell = entry['buy'+str(size)],exit_['sell'+str(size)]
            valid = entry.segment.eq(exit_.segment)&buy.notna()&sell.notna()&(exit_.exchange>entry.exchange)
            gross = (sell/buy-1)*1e4
            for model in ['joint_logit','book_logit','cnn1','cnn2','always']:
                signal = pd.Series(True,index=p.index) if model=='always' else pd.Series(
                    p[[model+'_'+str(j) for j in range(3)]].to_numpy().argmax(1)==2,index=p.index)
                for h,idx in p.groupby('h').groups.items():
                    mask = valid.loc[idx]&signal.loc[idx]
                    values = gross.loc[idx][mask]
                    net = (values+1e4)*.9995**2-1e4
                    rows.append([h,delay,size,model,len(idx),valid.loc[idx].sum(),signal.loc[idx].sum(),len(values),
                              values.mean(),net.mean(),net.sum()/valid.loc[idx].sum() if valid.loc[idx].sum() else np.nan])
                if model=='joint_logit' and size==.01:
                    leg = p[['cut_ms','day','h','actual_bp']].copy()
                    leg['delay_ms'],leg['buy'],leg['sell'],leg['valid'],leg['signal'] = delay,buy,sell,valid,signal
                    leg['gross_bp'] = gross.where(valid)
                    leg['net_bp'] = ((gross+1e4)*.9995**2-1e4).where(valid)
                    ledgers.append(leg)
    result = pd.DataFrame(rows,columns='h delay_ms btc model n valid signals filled gross_bp net_bp net_per_valid_bp'.split())
    result.to_csv(DEST/'quote_scores.csv',index=False)
    pd.concat(ledgers).to_csv(DEST/'quote_trades.csv',index=False)
    print(result.query("delay_ms==1000 and btc==0.01 and model=='joint_logit'").to_string(index=False))


if __name__=='__main__':
    run()

