"""Frozen comparisons. Original paper period is exploratory; later archive was reused."""
from base import *
from policy import decisions
def metrics(period,df,history,scores):
    rows=[]
    log=pd.DataFrame(index=df.index)
    def run(label,w,stress=False):
        for name,v,scale in [('base',w,1),('double',w,2),('lag',np.r_[0.,w[:-1]],1)][:3 if stress else 1]:
            m,bt=score(df,v,scale)
            if name=='base':
                log[label+'_target']=w
                log[label+'_net']=bt.bar_net_returns
            rows.append(dict(period=period,model=label,scenario=name,**m))
    run('BH',np.ones(len(df)))
    rule=decisions(history,df.index)
    run('P61',rule,True)
    if period in ('paper','reused'):
        stored=pd.read_parquet(ROOT/f'runs/baselines/trend_entry/P61_seed42/{period}_decisions.parquet').reindex(df.index).ffill()
        np.testing.assert_allclose(stored.rule.to_numpy(),rule,rtol=0,atol=1e-9)
        run('archive_student',stored.student.to_numpy())
    if scores is not None:
        assert scores.index.equals(df.index)
        for s in range(3):
            run('overlay_s'+str(s),decisions(history,df.index,scores[s]))
        combined=decisions(history,df.index,scores.mean(axis=1))
        assert np.all((combined>=0)&(combined<=rule+1e-12))
        run('P61_S3',combined,True)
        # Discrete spot benchmark on original action set, not used to select the strategy.
        run('half_step',np.round(2*combined)/2)
        for end in [len(df)//3,2*len(df)//3,len(df)-25]:
            prefix=decisions(history.loc[:df.index[end-1]],df.index[:end],scores.iloc[:end].mean(axis=1))
            np.testing.assert_allclose(prefix,combined[:end],rtol=0,atol=1e-12)
    log.to_parquet(OUT/f'{period}_paths.parquet')
    out=pd.DataFrame(rows)
    out.to_csv(OUT/f'{period}_metrics.csv',index=False)
    print(out[['period','model','scenario','cum_return_pct','cagr_pct','sharpe','sortino','mdd_pct','cash_pct','entries']].round(4).to_string(index=False),flush=True)

def main():
    b=bars()
    old=pd.read_csv(ROOT/'data/cache/p05_sources/BTCUSDT_1h.csv',index_col='timestamp_utc',parse_dates=True).loc[:'2020-07']
    later=pd.read_parquet(ROOT/'data/cache/p01_sources/confirmed_ohlcv.parquet')
    history=pd.concat([old.close,b.close,later.close])
    assert history.index.is_unique and history.index.is_monotonic_increasing
    raw=pd.read_parquet(OUT/'scores.parquet')
    signals=raw.query('split == "test"').pivot(index='time',columns='seed',values='z')
    metrics('paper',b.loc['2021-10-01':],history,signals)
    metrics('reused',later,history,None)
if __name__=='__main__': main()
