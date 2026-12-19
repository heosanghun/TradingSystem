"""Reading historical bars and constructing strictly trailing decisions."""
from common11 import *
def alt_data():
    marks={};quotes={};meta={}
    for symbol in SYMS:
        path=ROOT/f'data/cache/{symbol.lower()}usdt_1h_20200725_20231231.parquet'
        h=pd.read_parquet(path)
        assert h.index.is_unique and h.index.is_monotonic_increasing
        ix=pd.date_range('2020-07-25','2023-12-31 23:00',freq='h',tz='UTC')
        z=h.reindex(ix)
        miss=z.loc['2021-10':].close.isna()
        assert list(miss[miss].index)==[pd.Timestamp('2023-03-24 13:00',tz='UTC')]
        # Closed market: carry the last mark, never assume turnover.
        marks[symbol]=z.close.ffill()
        quotes[symbol]=z.quote_volume.fillna(0).resample('D').sum()
        meta[path.name]=sha(path)
    a=pd.DataFrame(marks)
    dc=a.resample('D').last()
    q=pd.DataFrame(quotes)
    for year in [2022,2024]:
        for symbol in SYMS:
            file=ROOT/f'data/cache/p07_sources/{symbol}_{year}.json'
            raw=json.loads(file.read_text())
            ix=pd.to_datetime([x[0] for x in raw],unit='ms',utc=True)
            assert ix.is_unique and ix.equals(pd.date_range(ix[0],ix[-1],freq='D',tz='UTC'))
            assert all(x[6]-x[0]==86399999 for x in raw)
            prices=pd.Series([float(x[4]) for x in raw],index=ix)
            if year==2022:np.testing.assert_allclose(dc.loc[ix,symbol],prices,atol=1e-8,rtol=0)
            else:
                ix=ix[ix<pd.Timestamp('2024-08-01',tz='UTC')]
                dc=dc.reindex(dc.index.union(ix));q=q.reindex(dc.index)
                dc.loc[ix,symbol]=prices.loc[ix]
                q.loc[ix,symbol]=[float(x[7]) for x in raw][:len(ix)]
            meta[file.name]=sha(file)
    assert dc.notna().all().all() and q.notna().all().all()
    # 2024 diagnostic has only daily alt prices. Mark at latest available close until the next day ends.
    full=a.reindex(pd.date_range(a.index[0],pd.Timestamp('2024-07-31 23:00',tz='UTC'),freq='h',tz='UTC'))
    full.loc[dc.index+pd.Timedelta(hours=23)]=dc.values
    return full.ffill(),dc,q,meta
def pullback(dc):
    above=dc>dc.rolling(200).mean()
    dip=dc<dc.shift().rolling(10).min()
    return (above&dip).rolling(5).max().fillna(0)/4
def get_tape(b):
    # Mirror Rev7's verified repair, without writing to its folders.
    p=ROOT/'data/cache/btcusdt_1m_20200801_20231231.parquet'
    d=pd.read_parquet(p).loc['2021-10':]
    ix=pd.date_range(b.index[0],periods=len(b)*60,freq='min')
    assert d.index.is_unique and d.index.is_monotonic_increasing
    d=d.reindex(ix)
    patch=pd.read_csv(D9.parent/'rev7/results/verified_tail.csv',index_col=0,parse_dates=True)
    assert patch.index.equals(ix[-60:]) and d.close.iloc[-59:].isna().all()
    np.testing.assert_allclose(patch.volume.sum(),b.volume.iloc[-1],atol=1e-6)
    d.loc[patch.index[1:],patch.columns]=patch.iloc[1:].to_numpy()
    np.testing.assert_allclose(d.close.ffill().values[59::60],b.close.values,atol=1e-5,rtol=0)
    a=d[['volume','quote_volume']].fillna(0).values.reshape(-1,60,2)
    assert np.isfinite(a).all() and a.min()>=0
    return a
def inputs11():
    b,extension,c=get_data()
    p=b.loc['2021-10-01':];x=extension.loc[:'2024-07']
    mh,dc,q,meta=alt_data()
    sig=pullback(dc)
    feat=hourly_features(pd.concat([b[kd.COLS],x[kd.COLS]]))
    aux=pd.read_parquet(V8/'results/scores.parquet')
    t=get_tape(p)
    batches=[]
    for i in range(1,8):
        path=D9.parent/f'rev7/market/2024-{i:02d}.npz'
        with np.load(path) as pack:
            assert int(pack['missing'])==0
            np.testing.assert_allclose(pack['close'],x.loc[f'2024-{i:02d}'].close,rtol=0,atol=1e-7)
            batches.append(pack['minute'])
    for name,frame,tape in [('paper',p,t),('check',x,np.concatenate(batches))]:
        ix=frame.index;days=ix[ix.hour==0]
        assert len(ix)==len(tape)==(19728 if name=='paper' else 5112)
        assert ix.equals(pd.date_range(ix[0],ix[-1],freq='h',tz='UTC'))
        raw=base(c.loc[:ix[-1]],frame)
        archived=goal(c.loc[:ix[-1]],ix,aux.loc[ix])
        old=pd.read_parquet(V8/f"results/{'paper' if name=='paper' else 'extension'}_hybrid.parquet")
        np.testing.assert_allclose(old.target,archived,atol=1e-12,rtol=0)
        folder=R11/name;folder.mkdir(exist_ok=True)
        for k in (len(ix)//4,len(ix)//2,len(ix)-199):
            last=ix[k-1]
            np.testing.assert_array_equal(base(c.loc[:last],frame.iloc[:k]),raw.iloc[:k])
            np.testing.assert_array_equal(pullback(dc.loc[:last.normalize()]),sig.loc[:last.normalize()])
            np.testing.assert_array_equal(hourly_features(pd.concat([b[kd.COLS],x[kd.COLS]]).loc[:last]).loc[ix[:k]],feat.loc[ix[:k]])
        assert np.isfinite(feat.loc[ix]).all().all()
        frame[['close']].to_parquet(folder/'frame.parquet')
        np.savez_compressed(folder/'tape.npz',tape=tape,raw=raw.values,archived=archived.values,obs=feat.loc[ix].values,alt=mh.loc[ix].values,dc=dc.loc[days].values,q=q.loc[days].values,signals=sig.loc[days].values)
        print(name,len(ix),ix[0],ix[-1],int((tape[:,:,0]==0).sum()),flush=True)
    (R11/'data.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':
    check11()
    inputs11()
