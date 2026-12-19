"""Strict-hour and partial-minute lanes. Never splice features or labels across seams."""
import pandas as pd
import numpy as np
from recover_spot import OUT,BASE,CACHE,LIMIT,H,sha,ensure
from book_minute_eval import main as fit,RUN,interval
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
M=60_000_000_000

def sample(df,start,offset):
    t=df.received_time.to_numpy()
    ids=df.segment.to_numpy()
    ensure(np.all(np.diff(t)>=0) and np.all(np.diff(ids)>=0),'ordered')
    same=np.diff(ids)==0
    ensure((np.diff(t)[same]<=LIMIT).all() and
        (df.first_id.to_numpy()[1:][same]==df.last_id.to_numpy()[:-1][same]+1).all(),'internal gap')
    cut=start+np.arange(1,61)*M
    left=t.searchsorted(cut-M)
    right=t.searchsorted(cut)-1
    ix=left<=right
    cut,left,right=cut[ix],left[ix],right[ix]
    ok=(ids[left]==ids[right])&(t[left]-(cut-M)<=LIMIT)&(cut-t[right]<=LIMIT)
    # When restarting mid-hour, also require a fresh predecessor at the left boundary.
    prev=np.maximum(0,left-1)
    ok&=(cut==start+M)|((ids[prev]==ids[left])&(cut-M-t[prev]<=LIMIT)&(left>0))
    cut=cut[ok];ix=right[ok]
    sub=df.iloc[ix]
    b=sub.bid_px1.to_numpy();a=sub.ask_px1.to_numpy()
    v=dict(cut=pd.to_datetime(cut,unit='ns',utc=True),segment=offset+ids[ix],
        lag_ms=(cut-t[ix])/1e6,mid=(a+b)/2,spread=2e4*(a-b)/(a+b))
    for n in (1,5,10):
        bid,ask=[sum(sub[f'{s}_qty{i}'].to_numpy() for i in range(1,n+1)) for s in ('bid','ask')]
        v['imb'+str(n)]=(bid-ask)/(bid+ask)
    return pd.DataFrame(v)

def assemble():
    base=pd.read_parquet(RUN/'artifacts/book_minutes.parquet')
    index=pd.read_csv(BASE/'index.csv')
    orig=pd.read_csv(OUT/'replay.csv')
    dual=pd.read_csv(OUT/'approved.csv').set_index('hour')
    ensure('max_event_skew_ms' in dual and dual.index.is_unique,'dual manifest')
    ensure(len(base)==2066*60 and orig.control.sum()==12 and len(orig)==130,'baseline')
    strict=[base];expanded=[base];ledger=[]
    for i,r in enumerate(orig.itertuples()):
        key=r.hour;start=pd.Timestamp(key.replace('/',' ')+':00',tz='UTC').value
        frames=[];full=False
        for mode,item in [('single',r),('dual',dual.loc[key] if key in dual.index else None)]:
            if item is None or not item.kept:continue
            if mode=='dual' and not item.accepted_source:continue
            path=CACHE/(('dual_' if mode=='dual' else '')+key.replace('/','_')+'.parquet')
            ensure(sha(path)==item.digest,'digest '+key)
            raw=pd.read_parquet(path)
            ensure(len(raw)==item.kept and raw.segment.max()<100000,'counts')
            frame=sample(raw,start,100000*(i+1))
            if mode=='dual' and item.full:
                ensure(len(frame)==60 and item.segments==1 and item.lost==0 and item.invalid==0,'full hour')
                full=True
            if mode=='single':ensure(item.boundary!='mismatch','unverified boundary')
            frames.append((len(frame),int(full),mode,frame,len(raw)))
        if r.control:
            chk=frames[0][3].set_index('cut').drop(columns='segment')
            ref=base.set_index('cut').loc[chk.index].drop(columns='segment')
            ensure(len(chk)==60 and np.allclose(chk,ref,rtol=1e-12,atol=1e-12),'control')
            continue
        if frames:
            n,_,mode,frame,count=max(frames,key=lambda a:(a[1],a[0],a[2]=='single'))
            if full:strict.append(frame)
            expanded.append(frame)
        else:
            n=0;mode='none';count=0
        ledger.append(dict(hour=key,mode=mode,full=full,minutes=n,missing=60-n,events=count))
    coverage=pd.DataFrame(ledger).merge(index[['hour','status']],on='hour',validate='1:1')
    coverage.to_csv(OUT/'hours.csv',index=False)
    print(coverage.groupby(['mode','full']).agg({'hour':'size','minutes':'sum','events':'sum'}))
    print('full hours',2066+coverage.full.sum(),'total minutes',len(base)+coverage.minutes.sum())
    print('progress',100*(5+57/60+39/1187+(2066+coverage.full.sum())/2184)/8)
    for label,parts in [('strict',strict),('expanded',expanded)]:
        a=pd.concat(parts,ignore_index=True).sort_values('cut')
        ensure(a.cut.is_unique and a.lag_ms.between(0,5000,inclusive='right').all() and
               not a.isna().any().any(),'minutes')
        a.to_parquet(CACHE/(label+'.parquet'),index=False)
        yield label,a

def main():
    baseline=pd.read_csv(RUN/'results/book_predictions.csv.gz',index_col=0,parse_dates=True)
    all_results={'baseline':baseline}
    metrics=[];pairs=[]
    for label,a in assemble():
        for clip in ([False,True] if label=='expanded' else [False]):
            k=label+('_clip' if clip else '')
            table,pred=fit(a,CACHE/k,clip=clip)
            all_results[k]=pred
            metrics.append(table.assign(run=k))
    for frame in all_results.values():frame.index=pd.to_datetime(frame.index,utc=True).as_unit('ns')
    common=baseline.index
    for pred in all_results.values():common=common.intersection(pred.index)
    ensure(len(common)==len(baseline),'lost baseline')
    for label,pred in all_results.items():
        b=pred.loc[common]
        ensure(np.array_equal(b.up,baseline.up) and np.allclose(b.next_bp,baseline.next_bp),'labels')
        for name in ('prior','price','depth','joint'):
            delta,low,high=interval(pd.Series(b[name+'_nll'].values-baseline[name+'_nll'].values,index=pd.DatetimeIndex(common)))
            pairs.append(dict(run=label,model=name,n=len(common),accuracy=accuracy_score(b.up,b[name]>.5),
                auc=roc_auc_score(b.up,b[name]),logloss=log_loss(b.up,b[name]),delta_loss=delta,lo=low,hi=high))
    pd.concat(metrics).to_csv(OUT/'evaluation.csv',index=False)
    pd.DataFrame(pairs).to_csv(OUT/'matched.csv',index=False)
    print(pd.DataFrame(pairs).query("model=='depth'").to_string(index=False))
if __name__=='__main__':main()

