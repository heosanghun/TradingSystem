"""Isolated v2 replication. 60 target symbols, no substitutions or prelisting fills."""
import argparse, ast, hashlib, json, os, shutil
from pathlib import Path
import numpy as np
import pandas as pd
from timeline import START,H,FIRST,END,targets,folds

ROOT=Path(__file__).resolve().parent
CACHE=ROOT.parent/'data/cache'
RUN=ROOT/'artifacts/cross60'

def universe():
    source=ROOT.parent/'src/ts/data/macro_fetcher.py'
    defs={s.target.id:ast.literal_eval(s.value) for s in ast.parse(source.read_text(encoding='utf8')).body
          if isinstance(s,ast.AnnAssign) and isinstance(s.target,ast.Name)
          and s.target.id in ('CRYPTO_20_SYMBOLS','MACRO_ETF_FX_40_SYMBOLS')}
    symbols=defs['CRYPTO_20_SYMBOLS']+defs['MACRO_ETF_FX_40_SYMBOLS']
    if len(set(symbols))!=60 or symbols[0]!='BTCUSDT':raise ValueError('universe')
    return symbols

def load_close(path,crypto):
    df=pd.read_parquet(path)
    if not crypto and (df.attrs.get('resolution')!='1h' or not df.attrs.get('source')):
        raise ValueError(f'Unknown provenance {path}')
    stamp='bar_open' if crypto else df.attrs.get('timestamp_semantics')
    s=df.close.astype(float).copy()
    if stamp not in ('bar_open','bar_close') or s.index.tz is None:raise ValueError(path)
    # v2 indexes all observations by the OPEN of the hour that has just closed.
    s.index=s.index.tz_convert('UTC')-(H if stamp=='bar_close' else pd.Timedelta(0))
    if not (s.index.is_monotonic_increasing and s.index.is_unique and (s.index.floor('h')==s.index).all()
            and (s.index.to_series().diff()==H).any() and np.isfinite(s).all() and s.min()>0):
        raise ValueError(path)
    s.attrs={}
    return s

def panel(idx):
    grid=pd.date_range(idx.min(),idx.max(),freq='h')
    cols={}; rows=[]
    for i,sym in enumerate(universe()):
        filename=sym.lower()+('_1h_20200725_20231231.parquet' if i<20 else '_1h.parquet')
        p=CACHE/filename
        if not p.exists():p=ROOT/'data/cross60'/filename
        if not p.exists():
            rows.append(dict(symbol=sym,status='missing',observations=0))
            continue
        s=load_close(p,i<20).reindex(grid)
        if not s.notna().any():raise ValueError(sym)
        cols[sym]=s
        rows.append(dict(symbol=sym,status='observed',first=s.first_valid_index(),last=s.last_valid_index(),
                         observations=s.count(),archive=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    pd.DataFrame(rows).to_csv('results/assets.csv',index=False)
    price=pd.DataFrame(cols)
    price.to_parquet('artifacts/prices.parquet')
    ret=price.pct_change(fill_method=None)
    ret.to_parquet('artifacts/hourly_returns.parquet')
    return price,ret

def past_edges(history,min_pairs=120):
    # Market closures and outages do not enter sample correlation as flat returns.
    vals=history.to_numpy()
    mask=np.isfinite(vals).astype(float)
    x=np.nan_to_num(vals,nan=0.)
    count=mask.T@mask
    sums=x.T@mask
    div=np.maximum(1,count)
    centered=x.T@x-sums*sums.T/div
    ss=(x*x).T@mask-sums**2/div
    denom=np.sqrt(np.maximum(ss,0)*np.maximum(ss.T,0))
    corr=np.divide(centered,denom,out=np.full_like(ss,-np.inf),where=(count>=min_pairs)&(denom>1e-16))
    np.fill_diagonal(corr,-np.inf)
    top=np.argsort(-corr,axis=1,kind='stable')[:,:3]
    out=[]
    for i,others in enumerate(top):
        if len(others)==3 and np.isfinite(corr[i,others]).all():
            out.append(([i,*others.tolist()],corr[i,others[0]],int(count[i,others].min())))
    return out

def graph(ret):
    vals=ret.to_numpy();names=ret.columns
    a=np.full((len(ret),5),np.nan);records=[];days=[]
    for day in pd.date_range(START,END,freq='D',inclusive='left'):
        l,m,h=ret.index.searchsorted([day-pd.Timedelta(days=60),day,day+24*H])
        edges=past_edges(ret.iloc[l:m])
        incident=[e for e,_,_ in edges if 0 in e]
        if not incident:raise ValueError(day)
        days.append((day,len(edges),len(incident)))
        for e,c,n in edges:
            records.append((day,names[e[0]],'|'.join(names[e]),c,int(0 in e),n))
        raw=vals[m:h][:,incident]
        for j,row in enumerate(raw):
            if not np.isfinite(vals[m+j,0]): continue
            # No edge contributes a singleton when its other markets are closed.
            ok=np.isfinite(row).sum(1)>=2
            if ok.any():
                y=np.nanmean(row[ok],axis=1)
                a[m+j]=[y.mean(),y.std(),y.min(),y.max(),len(y)]
            else:a[m+j]=[0.]*5
    pd.DataFrame(records,columns='utc anchor members top_corr btc min_pairs'.split()).to_csv('results/edges.csv',index=False)
    pd.DataFrame(days,columns='utc anchors incident'.split()).to_csv('results/graph_days.csv',index=False)
    return pd.DataFrame(a,index=ret.index,columns=['hg_mean','hg_sd','hg_min','hg_max','degree'])

def inputs(d):
    price,ret=panel(d.index)
    if not np.allclose(price.BTCUSDT.reindex(d.index),d.close,rtol=0,atol=1e-8):raise ValueError('BTC mismatch')
    print('observed assets',ret.shape[1],flush=True)
    hg=graph(ret).reindex(d.index)
    # Zero-coded missing features are paired with a mask. No raw price is filled.
    observed=ret.notna().astype(float).add_suffix('_observed')
    base=pd.concat([ret.fillna(0),observed,ret.rolling(6,min_periods=1).sum().fillna(0).add_suffix('_6'),
                    ret.rolling(24,min_periods=2).std().fillna(0).add_suffix('_sd')],axis=1).reindex(d.index)
    base['range']=(d.high-d.low)/d.close
    base['volume_change']=np.log1p(d.volume).diff()
    base.loc[ret.BTCUSDT.rolling(24).count().reindex(d.index).ne(24),'BTCUSDT']=np.nan
    f=pd.concat([base,hg],axis=1)
    old=pd.read_parquet(ROOT/'artifacts/inputs.parquet')
    valid=np.isfinite(f).all(axis=1)&targets(d).notna()
    prev=np.isfinite(old).all(axis=1)&targets(d).notna()
    if not valid.loc[START:].equals(prev.loc[START:]):raise ValueError('sample differs from v2')
    return f,base.shape[1]

def stage():
    for sub in ['artifacts','results','data']:(RUN/sub).mkdir(parents=True,exist_ok=True)
    files=['data/btc.parquet','results/lob_days.csv','artifacts/inputs.parquet',
           *['artifacts/'+x+'.npy' for x in ('chart','tech','news')],
           *['artifacts/'+p.name for p in (ROOT/'artifacts').glob('*.npz')]]
    for f in files:
        if not (RUN/f).exists():shutil.copyfile(ROOT/f,RUN/f)
    os.chdir(RUN)

def main():
    import teacher,policy,verify
    stage()
    for stage_name in args.steps:
        print('STEP',stage_name,flush=True)
        if stage_name=='study1':
            import study1
            study1.main()
        elif stage_name=='teacher':teacher.main(inputs)
        elif stage_name=='policy':policy.main()
        elif stage_name=='student':
            import student
            student.main()
        elif stage_name=='audit':
            import audit
            audit.main()
        elif stage_name=='verify':
            verify.ROOT=RUN
            verify.check()
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    steps=['teacher','study1','policy','student','audit','verify']
    parser.add_argument('steps',nargs='*',default=steps)
    args=parser.parse_args()
    if not set(args.steps)<=set(steps):parser.error('invalid step')
    main()
