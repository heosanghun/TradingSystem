"""Exploratory BTC spot replay, no account access. All times are UTC.
Use the last bid/ask snapshot as a proxy, no partial fills or impact model.
No return is credited across missing minutes. Flat at the end of each segment.
"""
import numpy as np
import pandas as pd
from recover_spot import CACHE, OUT, ensure
from book_minute_eval import examples

ONE = pd.Timedelta(minutes=1)


def simulate(z, signal, delay, fee_bp, ledger=None):
    # At t use the probability from t-delay. A one-minute delay is a stress test.
    group=(z.index.to_series().diff().ne(ONE) | z.segment.ne(z.segment.shift())).cumsum()
    w=signal.astype(float).groupby(group).shift(delay,fill_value=0)
    prev=w.groupby(group).shift(1,fill_value=0)
    close=group.ne(group.shift(-1))
    change=(w-prev).abs()
    entry_cost=change*(fee_bp+z.spread/2)
    exit_cost=w*close*(fee_bp+z.exit_spread/2)
    gross=w*z.next_bp
    net=gross-entry_cost-exit_cost
    ensure(net.notna().all() and net.gt(-10000).all(),"net returns")
    eq=np.r_[1,np.cumprod(1+net.to_numpy()/1e4)]
    if ledger is not None:
        # Include the exit fee even when the following minute is in cash.
        opening=(w>prev)
        ending=(w<prev) | ((w>0)&close)
        ids=opening.cumsum()
        by_trade=pd.DataFrame(dict(gross_bp=gross, cost_bp=entry_cost+exit_cost,
            log_growth=np.log1p(net/1e4),holding_minutes=w)).groupby(ids).sum()
        by_trade=by_trade.loc[by_trade.index>0].copy()
        by_trade["entry_utc"]=z.index[opening]
        by_trade["exit_utc"]=z.index[ending]+pd.to_timedelta(w[ending].to_numpy(),unit="min")
        by_trade["net_pct"]=100*np.expm1(by_trade.pop("log_growth"))
        ensure(((by_trade.exit_utc-by_trade.entry_utc)/ONE==by_trade.holding_minutes).all(),
               "holding interval")
        np.testing.assert_allclose(np.prod(1+by_trade.net_pct/100),eq[-1],rtol=1e-9,atol=0)
        ledger.append(by_trade.reset_index(drop=True))
    return dict(n=len(z), invested=int(w.sum()),entries=int((w>prev).sum()),
                one_way_fee_bp=fee_bp,delay_minutes=delay,gross_mean_bp=gross.mean(),
                cost_mean_bp=(entry_cost+exit_cost).mean(),net_mean_bp=net.mean(),
                pnl_pct=100*(eq[-1]-1),mdd_pct=100*(eq/np.maximum.accumulate(eq)-1).min())


def main():
    pred=pd.read_parquet(CACHE/"rolling.parquet")
    book=pd.read_parquet(CACHE/"expanded.parquet")
    samples=examples(book)
    z=samples.loc[pred.index].copy()
    z["exit_spread"]=book.set_index("cut").spread.loc[z.index+ONE].to_numpy()
    ensure(z.index.is_unique and np.array_equal(z.up,pred.up),"prediction alignment")
    out=[]
    ledger=[]
    for label,signal in [("cash",pred.up*0),("hold_segments",pred.up*0+1),
                         ("price",pred.price_cal>.5),("depth",pred.depth_cal>.5)]:
        for delay in ([0] if label in ("cash","hold_segments") else [0,1]):
            for fee in [0,5,10]:
                track=ledger if label=="depth" and fee==5 and delay==0 else None
                out.append(dict(strategy=label,**simulate(z,signal,delay,fee,track)))
    ledger[0].to_csv(OUT/"depth_trades_5bp.csv",index=False)
    df=pd.DataFrame(out)
    df.to_csv(OUT/"minute_costs.csv",index=False)
    print(df[df.one_way_fee_bp==5].to_string(index=False))


if __name__=="__main__":
    main()
