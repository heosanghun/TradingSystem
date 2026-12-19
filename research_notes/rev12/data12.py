from train12 import *
from engine11 import dataset
from holdout import scores
import zipfile
A12=HOME/'public'
def read(kind,month):
    p=A12/f'{kind}-{month}.zip'
    with zipfile.ZipFile(p) as z:
        skip=int(not z.open(z.namelist()[0]).read(1).isdigit())
    cols=[0,1,2] if kind=='rate' else [0,1,2,3,4,5,7]
    df=pd.read_csv(p,usecols=cols,header=None,skiprows=skip)
    df.index=pd.to_datetime(df.pop(0),unit='us' if kind in ('spot','spotmin') and month>='2025' else 'ms',utc=True)
    df.columns=['interval','rate'] if kind=='rate' else ['open','high','low','close','volume','quote']
    assert df.index.is_monotonic_increasing and df.index.is_unique and np.isfinite(df.values).all()
    return df
def pack(name):
    if name=='paper':
        f,u=dataset('paper')
        ix=f.index
    else:
        ix=pd.date_range('2026-11-01',periods=720,freq='h',tz='UTC')
        full=pd.concat([read('spot',x) for x in pd.date_range('2025-10-01','2026-11-01',freq='MS').strftime('%Y-%m')])
        assert full.index.equals(pd.date_range(full.index[0],ix[-1],freq='h',tz='UTC'))
        f=full.loc[ix]
        with np.load(RES12/'2026-11.npz') as z:
            assert z['missing']==0
            np.testing.assert_allclose(z['close'],f.close,atol=1e-7,rtol=0)
            np.testing.assert_allclose(z['minute'][:,:,0].sum(1),f.volume,atol=1e-6,rtol=0)
            pred=scores(z['windows'],ix)
            w=goal(full.close,ix,pred)
            for cut in (240,480):
                np.testing.assert_allclose(goal(full.close.loc[:ix[cut-1]],ix[:cut],pred.iloc[:cut]),w.iloc[:cut])
            u=dict(obs=hourly_features(full).loc[ix].values,archived=w.values,tape=z['minute'])
    months=ix.strftime('%Y-%m').unique()
    def load(kind):return pd.concat([read(kind,x) for x in months])
    um=load('um');minute=load('minute');rate=load('rate');mark=load('mark')
    if name=='paper':
        gaps=ix.difference(mark.index)
        for date in gaps.strftime('%Y-%m-%d').unique():
            mark=pd.concat([mark,read('markday',date)]).sort_index()
    assert ix.equals(mark.index) and ix.equals(um.index)
    assert pd.date_range(ix[0],periods=60*len(ix),freq='min').equals(minute.index)
    assert rate.index.floor('h').equals(ix[::8]) and (rate.interval==8).all()
    assert ((rate.index-rate.index.floor('h')).total_seconds()<1).all()
    mismatch=ix[abs(um.close.values-minute.close.values[59::60])>1e-5]
    print('untradable last minutes: ',mismatch)
    assert all(minute.loc[t+pd.Timedelta(minutes=59),'volume']==0 for t in mismatch)
    assert all(str(t)=='2023-11-10 15:00:00+00:00' for t in mismatch)
    # The conflicting hourly last price is not used for fills or accounting.
    rate.to_csv(RES12/f'{name}_funding.csv')
    rate.index=rate.index.floor('h')
    x=dict(spot=f.close.values,mark=mark.close.values,mark_open=mark.open.values,mark_high=mark.high.values,
        rates=rate.rate.reindex(ix,fill_value=0.).values,um=minute[['volume','quote']].values.reshape(-1,60,2),
        **{k:u[k] for k in ['obs','archived','tape']})
    assert all(np.isfinite(v).all() for v in x.values())
    np.savez_compressed(RES12/f'{name}.npz',**x)
    print(name,len(f),len(rate),len(mark),len(minute),'active targets',sum(x['archived']>0))
if __name__=='__main__':
    frozen()
    for fn,h,url in json.loads((RES12/'verified_sources.json').read_text()):
        assert sha(A12/fn)==h
    for name in ['paper','nov']:pack(name)
