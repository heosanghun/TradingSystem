"""Check the post-archive entry gate from local minute prices. No inference or trade reconstruction."""
from base import *
from policy import decisions
def post_archive():
    c=pd.read_parquet(ROOT/'data/cache/p01_sources/confirmed_ohlcv.parquet').close
    m=pd.read_parquet(ROOT/'TradingSystem_v2/data/trades_2026/minutes.parquet').close
    assert m.index.equals(pd.date_range(m.index[0],m.index[-1],freq='min')) and m.notna().all()
    hourly=m.resample('h').last()
    overlap=hourly.loc[:c.index[-1]]
    assert len(overlap)==1200 and np.array_equal(overlap,c.loc[overlap.index])
    new=hourly.loc['2026-11-01':]
    assert len(new)==984
    targets=decisions(pd.concat([c,new]),new.index)
    # A zero gate implies no position for any possible S3 probability vector.
    assert not targets.any()
    obs=dict(hours=len(new),matches=len(overlap),active=int(sum(targets>0)),price_change_pct=(new.iloc[-1]/c.iloc[-1]-1)*100)
    print('Gate only',obs)
    (OUT/'recent_gate.json').write_text(json.dumps(obs,indent=2))

if __name__=='__main__': post_archive()
