from engine13 import *
import zipfile
A12=V12/'public'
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

def extension():
    root=V12.parent/'rev11/results/check'
    f=pd.read_parquet(root/'frame.parquet')
    ix=f.index
    assert ix.equals(pd.date_range('2024-01-01','2024-07-31 23:00',freq='h',tz='UTC'))
    with np.load(root/'tape.npz') as z:u={k:z[k] for k in ['tape','archived','obs']}
    months=ix.strftime('%Y-%m').unique()
    def load(k):
        for m in months:
            p=A12/f'{k}-{m}.zip'
            assert sha(p)==p.with_suffix('.sha256').read_text().strip()
        return pd.concat([read(k,m) for m in months])
    mark=load('mark');rate=load('rate');um=load('minute')
    assert ix.equals(mark.index) and ix[::8].equals(rate.index.floor('h'))
    assert pd.date_range(ix[0],periods=len(ix)*60,freq='min',tz='UTC').equals(um.index)
    rate.index=rate.index.floor('h')
    u.update(spot=f.close.values,mark=mark.close.values,mark_open=mark.open.values,mark_high=mark.high.values,
            rates=rate.rate.reindex(ix,fill_value=0.).values,um=um[['volume','quote']].values.reshape(-1,60,2))
    return ix,u
