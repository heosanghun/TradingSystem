"""Audit primary-only timestamp conflicts against actual packets and independent anchors."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.compute as pc
from recover_spot import OUT,CACHE,BASE,ROOT,sha,ensure,H,LIMIT,FIELDS
from free_market import RAW,HF

def verify(row,src):
    key=row.hour
    start=pd.Timestamp(key.replace('/',' ')+':00',tz='UTC').value
    path=CACHE/('dual_'+key.replace('/','_')+'.parquet')
    ensure(sha(path)==row.digest,'digest')
    z=pd.read_parquet(path)
    a=pq.read_table(ROOT/src.file,columns=['event_type','final_update_id','first_update_id','event_time','received_time'])
    a=a.filter(pc.equal(a['event_type'],'update'))
    u=a['final_update_id'].to_numpy()
    indices=np.r_[0,1+np.flatnonzero(np.diff(u))]
    uid=u[indices]
    ensure(len(uid)==src.events and np.all(np.diff(uid)>0),'primary order')
    loc=uid.searchsorted(z.last_id.to_numpy()).clip(max=len(uid)-1)
    match=uid[loc]==z.last_id.to_numpy()
    primary=z.source_hf.to_numpy()==0
    times=a['received_time'].to_numpy()[indices[loc]]
    event=a['event_time'].to_numpy()[indices[loc]]
    f=a['first_update_id'].to_numpy()[indices[loc]]
    ensure((f[match]==z.first_id.to_numpy()[match]).all(),'interval')
    ensure(match[primary].all() and (z.raw_ns.to_numpy()[primary]==times[primary]).all(),'receive')
    diff=np.abs(event-z.event_time.to_numpy())
    ensure((diff[primary]==0).all() and (diff[match&~primary]<=1).all(),'replaced event clock')
    ensure((z.received_time>=z.raw_ns).all() and (abs(z.received_time-z.event_time*1000000)<=LIMIT).all(),'availability')
    anchors=0
    if key.startswith('2026-09-23/'):
        snap=pd.read_parquet(RAW/'snapshots/2026-09-23.parquet')
        for uid,g in snap.groupby('last_update_id'):
            s=z[z.last_id==uid]
            if len(s)!=1:continue
            ensure(g.asset.eq('BTCUSDT').all() and g.exchange.eq('binance').all(),'market')
            ref=[]
            for side in ['bid','ask']:
                top=g[g.side==side].sort_values('price',ascending=side=='ask').head(10)
                ref.extend(top.price);ref.extend(top.quantity)
            ensure(np.array_equal(s[FIELDS].values[0],ref),'held-out anchor mismatch')
            anchors+=1
    # If a different exchange timestamp was reported, its HF timestamp was never
    # substituted. Additionally require a separate snapshot with the same ID.
    eligible=row.matched>0 and (row.max_event_skew_ms<=1 or anchors or row.terminal=='match')
    full=bool(eligible and len(z)==src.events+row.added and row.segments==1 and
        row.lost==row.invalid==0 and z.first_id.iloc[0]==row.anchor+1 and
        z.last_id.iloc[-1]==src.last_id and np.all(z.first_id.values[1:]==z.last_id.values[:-1]+1)
        and np.all(np.diff(z.received_time)>=0) and np.max(np.diff(z.received_time))<=LIMIT
        and start<=z.received_time.iloc[0]<=start+LIMIT and start+H-LIMIT<=z.received_time.iloc[-1]<start+H)
    ensure(not row.full or full,'original decision failed')
    return dict(hour=key,accepted_source=bool(eligible),full=full,held_out=anchors,
        selected_primary=primary.sum(),selected_secondary=(~primary).sum(),added_kept=(~match).sum())

def main():
    index=pd.read_csv(BASE/'index.csv').set_index('hour')
    dual=pd.read_csv(OUT/'dual.csv')
    files=[]
    dual['link']=dual.hour.str[:10].map(lambda day: (RAW/'depth'/(day+'.parquet')).relative_to(ROOT).as_posix())
    for kind in ['depth','snapshots']:
        for p in sorted((RAW/kind).glob('*.parquet')):
            if p.stem in set(index.index.str[:10]):
                digest=sha(p)
                if kind=='depth':ensure(dual[dual.hour.str.startswith(p.stem)].hf_sha256.eq(digest).all(),'secondary hash')
                files.append(dict(day=p.stem,kind=kind,rows=pq.ParquetFile(p).metadata.num_rows,bytes=p.stat().st_size,
                    sha256=digest,url=p.relative_to(ROOT).as_posix()))
    sources=pd.DataFrame(files).rename(columns={'url':'local_path'})
    archive=OUT/'archived_origins.csv'
    if archive.exists():
        sources=sources.merge(pd.read_csv(archive),how='left',on=['day','kind','sha256'],validate='1:1')
    else:
        sources['url']=None
    sources['url']=sources['url'].fillna(sources.local_path)
    sources.to_csv(OUT/'sources.csv',index=False)
    check=pd.DataFrame([verify(r,index.loc[r.hour]) for r in dual.itertuples()])
    final=dual.rename(columns={'full':'first_pass'}).merge(check,on='hour',validate='1:1')
    final.to_csv(OUT/'approved.csv',index=False)
    print(final.groupby('full')[['added_kept','kept','held_out']].sum(),final.full.sum())
if __name__=='__main__':main()
