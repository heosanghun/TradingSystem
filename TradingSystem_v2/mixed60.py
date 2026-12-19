"""Separate robustness experiment with 57 hourly and 3 daily sources.
Daily hyperedges update at 00:00 UTC using only finished prior days.
"""
import os, shutil, hashlib
import pandas as pd
import numpy as np
from cross60 import RUN,ROOT,universe,past_edges
from timeline import START,END
MIX=ROOT/'artifacts/mixed60'
RAW=ROOT/'data/cross60/raw'
DAILY=['^IRX','^TNX','^VIX']

def daily_inputs():
    rows=[]
    checks=pd.read_csv(RAW/'check.csv',index_col='Date')
    frames=[]
    for sym in DAILY:
        p=RAW/(sym[1:]+'.csv')
        a=pd.read_csv(p,index_col='Date')[sym]
        if not (len(a)==881 and a.index.is_unique and a.index.is_monotonic_increasing and
                a.index.equals(checks.index) and np.allclose(a,checks[sym],rtol=0,atol=.0001)):
            raise ValueError(sym)
        frames.append(a)
        rows.append(dict(symbol=sym,status='daily',observations=len(a),first=a.index[0],last=a.index[-1],
                         archive=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    df=pd.concat(frames,axis=1)
    df.index=pd.to_datetime(df.index,utc=True)
    assets=pd.read_csv(RUN/'results/assets.csv')
    a=pd.concat([assets[assets.status=='observed'],pd.DataFrame(rows)])
    if len(a)!=60 or set(a.symbol)!=set(universe()):raise ValueError('requires exactly 57 hourly + 3 daily')
    a.to_csv('results/assets.csv',index=False)
    return df

def context(price,daily):
    # Last observed price on each shared US trading date. Never use a future close.
    close=price.resample('D').last().reindex(daily.index)
    close=pd.concat([close,daily],axis=1).loc[price.index.min():,list(universe())]
    change=close.pct_change(fill_method=None)
    change[['^IRX','^TNX']]=close[['^IRX','^TNX']].diff()/100
    if not change.index.is_monotonic_increasing:raise ValueError('daily order')
    records=[]; features=[];days=[]
    for d in pd.date_range(START,END,inclusive='left',freq='D'):
        past=change.loc[(change.index<d)&(change.index>=d-pd.Timedelta(days=60))]
        if not 0<(d-past.index[-1]).days<=5:raise ValueError(d)
        edges=past_edges(past,min_pairs=20)
        inc=[e for e,_,_ in edges if 0 in e]
        if not inc:raise ValueError('BTC edges missing')
        for e,c,n in edges:records.append((d,past.index[-1],change.columns[e[0]],'|'.join(change.columns[e]),c,n))
        last=past.iloc[-1].to_numpy()
        y=np.nanmean(last[inc],axis=1)
        if not np.isfinite(y).all():raise ValueError(d)
        features.append((d,*last[[change.columns.get_loc(k) for k in DAILY]],(d-past.index[-1]).days,
                         y.mean(),y.std(),y.min(),y.max(),len(y)))
        days.append((d,past.index[-1],len(edges),len(inc)))
    return (pd.DataFrame(features,columns='utc irx_delta tnx_delta vix_return age_days daily_mean daily_sd daily_min daily_max daily_degree'.split()).set_index('utc'),
            pd.DataFrame(days,columns='utc last_source_date anchors incident'.split()),
            pd.DataFrame(records,columns='utc last_source_date anchor members corr min_pairs'.split()))

def inputs(d):
    price=pd.read_parquet(RUN/'artifacts/prices.parquet')
    if price.shape[1]!=57:raise ValueError('require 57 H1')
    daily=daily_inputs()
    ctx,days,edges=context(price,daily)
    ctx.to_csv('results/daily_context.csv')
    days.to_csv('results/graph_days.csv',index=False)
    edges.to_csv('results/edges.csv',index=False)
    f=pd.read_parquet(RUN/'artifacts/inputs.parquet')
    aligned=ctx.reindex(d.index.normalize()).set_axis(d.index)
    base=pd.concat([f.iloc[:,:-5],aligned.iloc[:,:4]],axis=1)
    full=pd.concat([base,f.iloc[:,-5:],aligned.iloc[:,4:]],axis=1)
    if not np.isfinite(full.loc[START:]).all(axis=1).equals(np.isfinite(f.loc[START:]).all(axis=1)):
        raise ValueError('sample mismatch')
    print('daily graph anchors',days.anchors.value_counts(),flush=True)
    return full,base.shape[1]

def main():
    import teacher,policy,student,audit,verify
    for sub in ('results','artifacts','data'):(MIX/sub).mkdir(parents=True,exist_ok=True)
    for f in ['data/btc.parquet','results/lob_days.csv','results/r1.csv','results/factorial.csv',
              *['artifacts/'+p.name for p in (RUN/'artifacts').glob('*.npz')]]:
        shutil.copyfile(RUN/f,MIX/f)
    os.chdir(MIX)
    teacher.main(inputs)
    policy.main()
    student.main()
    audit.main()
    verify.ROOT=MIX
    verify.check()
if __name__=='__main__':main()
