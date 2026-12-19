"""Stress test the frozen discrete rule across contemporaneous USDT crypto pairs."""
from shared import *
def main():
    b,later,prices=get_data()
    test=b.loc['2021-10-01':]
    symbols=[sym for sym in CFG['assets'] if sym.endswith('USDT') and sym not in ('BTCUSDT','EURUSDT','GBPUSDT')]
    assert len(symbols)==13
    all_rows=[]
    for name in ['BTCUSDT']+symbols:
        if name=='BTCUSDT':
            f=test
            base=reference(prices,f.index)
        else:
            raw=pd.read_parquet(ROOT/f'data/cache/{name.lower()}_1h_20200725_20231231.parquet')
            assert raw.index.is_unique and raw.index.is_monotonic_increasing
            f=raw.reindex(test.index).copy()
            missing=f.index[f.close.isna()]
            assert list(missing)==[pd.Timestamp('2023-03-24 13:00',tz='UTC')]
            f['tradable']=f.volume.gt(0)&f.close.notna()
            prev=f.close.where(f.tradable).ffill()
            for k in ['open','high','low','close']:f.loc[~f.tradable,k]=prev.loc[~f.tradable]
            f.loc[~f.tradable,'volume']=0.
            assert f[['open','high','low','close','volume']].notna().all().all()
            base=reference(raw.close,f.index)
        baseline,_=score(f,np.ones(len(f)))
        fixed,_=score(f,base)
        row=dict(pair=name,invalid_hours=int((~f.tradable).sum()),entries=fixed['entries'])
        for key in ('cum_return_pct','sharpe','mdd_pct','cash_pct'):
            row['rule_'+key]=fixed[key]
            row['BH_'+key]=baseline[key]
        all_rows.append(row)
    df=pd.DataFrame(all_rows)
    df.to_csv(OUT/'cross.csv',index=False)
    print(df[['pair','rule_cum_return_pct','BH_cum_return_pct','rule_sharpe','BH_sharpe','entries']].round(2).to_string(index=False))
    a=df.iloc[1:]
    print('Positive, above BH, better Sharpe, smaller drawdown, median return')
    print((a.rule_cum_return_pct>0).sum(),(a.rule_cum_return_pct>a.BH_cum_return_pct).sum(),
           (a.rule_sharpe>a.BH_sharpe).sum(),(a.rule_mdd_pct>a.BH_mdd_pct).sum(),a.rule_cum_return_pct.median())
if __name__=='__main__':main()
