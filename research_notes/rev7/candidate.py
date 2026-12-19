"""Locked research candidate. This module cannot place orders or search for parameters."""
from tempered import target
from engine import D, OUT, pd, np, json, require, replay, sha

def evaluate(prices,frame,tape,pred):
    """Evaluate a full UTC period from cash, given causal S3 predictions and minute market data.
    Prices and frame use candle-open timestamps. A minute tape row is (volume, quote_volume).
    The caller must independently establish the training cutoff and the provenance of the S3 scores.
    """
    idx=frame.index
    require(len(idx)>=24 and len(idx)%24==0 and str(idx.tz)=='UTC' and idx[0]==idx[0].normalize()
            and idx.equals(pd.date_range(idx[0],periods=len(idx),freq='h')),'invalid evaluation clock')
    require(prices.index.is_unique and prices.index.is_monotonic_increasing and
            (idx[0]-prices.index[0])>=pd.Timedelta(days=365),'history')
    require(pred.index.equals(idx) and list(pred.columns)==['s0','s1','s2'] and
            np.isfinite(pred.values).all() and (pred.abs()<=1.00001).all().all(),'S3 missing or invalid')
    require(tape.shape==(len(idx),60,2) and np.isfinite(tape).all() and np.min(tape)>=0,'market tape')
    np.testing.assert_allclose(frame.close,prices.loc[idx],atol=1e-7,rtol=0)
    w=target(prices.loc[:idx[-1]],idx,pred.mean(axis=1))
    for mode in ('base','standard','stress'):
        m,r,log=replay(frame,tape,w,mode,record=True,continuous=True)
        yield mode,m,r,log

if __name__=='__main__':
    from engine import market
    lock=json.loads((D/'candidate.json').read_text(encoding='utf8'))
    for name,digest in lock['files'].items():
        require(sha(D/name)==digest,'changed research files '+name)
    prices,sets=market()
    pred=pd.read_parquet(OUT/'pred.parquet')
    require(sha(OUT/'pred.parquet')==lock['historical_predictions'],'prediction mismatch')
    table=pd.read_csv(OUT/'half.csv')
    for period,(frame,tape) in sets.items():
        for mode,m,r,log in evaluate(prices,frame,tape,pred.loc[frame.index]):
            row=table[(table.period==period)&(table.scenario==mode)].iloc[0]
            for k,v in m.items():np.testing.assert_allclose(row[k],v,atol=1e-7,rtol=1e-10)
            print(period,mode,'verified',round(m['cum_return_pct'],5),len(log))
