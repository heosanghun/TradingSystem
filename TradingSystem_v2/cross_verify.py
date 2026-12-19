"""Read all archive hashes and rerun the 2026 top-ten book validation, hour by hour."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, csv, json
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from cross60 import ROOT,RUN
from spot_pack import validate,NAME,linked
from spot_archive import ensure
OUT=RUN/'results'
def checked(x):
    kind,p,h=x
    with p.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    ensure(sha==h,str(p))
    return kind,p.name,p.stat().st_size,sha
def archives():
    files=[]
    for p in (ROOT.parent/'data/LOB').glob('BTCUSDT-trades-????-??.zip'):
        files.append(('binance',p,Path(str(p)+'.CHECKSUM').read_text().split()[0]))
    for path,kind in [('trades_daily','supplement'),('trades_2026','recent')]:
        for p in (ROOT/'data'/path).glob('*.zip'):
            files.append((kind,p,Path(str(p)+'.CHECKSUM').read_text().split()[0]))
    for row in pd.read_csv(ROOT/'results/chd_spot/index.csv').itertuples():
        files.append(('chd',ROOT/row.file,row.sha256))
    for row in pd.read_csv(ROOT/'results/local_lob/parquet.csv').itertuples():
        files.append(('other',ROOT.parent/'data/LOB'/row.file,row.sha256))
    for name in ('top10','longest'):
        sha,f=(ROOT/'results/chd_spot'/(name+'.sha256')).read_text().split()
        files.append(('merged',ROOT/'data/chd_spot'/f,sha))
    with ThreadPoolExecutor(3) as pool:
        hashes=pd.DataFrame(pool.map(checked,files),columns=['source','file','bytes','sha256'])
    hashes.to_csv(OUT/'verified_files.csv',index=False)
    print(hashes.groupby('source').bytes.agg(['count','sum']),flush=True)
    hist=pd.read_csv(OUT/'trades/hours.csv',parse_dates=['hour'],index_col='hour')
    minute=pd.read_parquet(ROOT.parent/'data/cache/btcusdt_1m_20200801_20231231.parquet')
    bars=pd.read_parquet(ROOT/'data/btc.parquet')
    ensure(hist.index.is_unique and hist.index.is_monotonic_increasing,'trades')
    ensure((hist[['missing_ids','boundary_gap']].to_numpy()>=0).all(),'reversed trade IDs')
    grid=pd.date_range('2020-10-01','2024-01-01',freq='h',inclusive='left',tz='UTC')
    z=pd.DataFrame(index=grid)
    z['minute_count']=minute.close.resample('h').count()
    z['btc_close']=bars.close
    z['tick_close']=hist.close
    z['ticks']=hist.trades
    z['close_match']=np.isclose(z.btc_close,z.tick_close,atol=.00001,rtol=0)
    z['ohlc_match']=np.logical_and.reduce([np.isclose(bars[k].reindex(grid),hist[k].reindex(grid),
          atol=.00001,rtol=0) for k in ('open','high','low','close')])
    z['id_gaps']=hist.missing_ids+hist.boundary_gap
    z['bar_count']=bars.num_trades
    z['count_match']=z.ticks==z.bar_count
    z['snapshot_day']=z.index.strftime('%Y-%m-%d').isin(pd.read_csv(ROOT/'results/lob_days.csv').day)
    z.to_csv(OUT/'alignment.csv',index_label='utc')
    print('aligned',len(z),z.notna().sum(),z[['ohlc_match','count_match','snapshot_day']].sum(),flush=True)
def book():
    file=pq.ParquetFile(ROOT/'data/chd_spot'/NAME)
    rows=list(csv.DictReader((ROOT/'results/chd_spot/index.csv').open(encoding='utf8')))
    used=[r for r in rows if r['status']=='통과']
    ensure(len(used)==file.num_row_groups,'groups')
    batches=[];prev=None
    for g,r in enumerate(used):
        ensure(g==int(r['row_group']),'row group')
        ensure(linked(prev,r)==bool(prev and prev['segment']==r['segment']),'segment break')
        a=file.read_row_group(g)
        validate(a,r)
        ensure((a['segment_id'].to_numpy()==int(r['segment'])).all(),'segment')
        prev=r
        ns=a['received_time'].to_numpy()
        cut=(ns[0]//3600000000000)*3600000000000+np.arange(1,61)*60000000000
        ids=np.searchsorted(ns,cut,side='left')-1
        ok=(ids>=0)&((cut-ns[ids])<=5000000000)
        def get(k):return a[k].to_numpy()[ids]
        b,ask=get('bid_px1'),get('ask_px1')
        features=dict(cut=cut,segment=int(r['segment']),lag_ms=(cut-ns[ids])/1e6,mid=(ask+b)/2,
                      spread=2e4*(ask-b)/(ask+b))
        for n in (1,5,10):
            bid,offer=[sum(get(f'{side}_qty{i}') for i in range(1,n+1)) for side in ['bid','ask']]
            features['imb'+str(n)]=(bid-offer)/(bid+offer)
        batches.append(pd.DataFrame(features)[ok])
        if g%400==0:print('validated',g,flush=True)
    df=pd.concat(batches,ignore_index=True)
    df['cut']=pd.to_datetime(df.cut,utc=True,unit='ns')
    ensure(df.cut.is_unique and df.cut.is_monotonic_increasing,'clock')
    df.to_parquet(RUN/'artifacts/book_minutes.parquet')
    print('verified book events',file.metadata.num_rows,'minute observations',len(df),flush=True)
if __name__=='__main__':
    archives()
    book()
