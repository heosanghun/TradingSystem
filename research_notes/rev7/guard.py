"""Exploratory risk filter for false entries when the long-term trend is down."""
from clocks import candidates
from engine import *
from policy7 import minimum_ratio
def guarded(prices,index,z):
    c=prices.loc[:index[-1]].asfreq('h').ffill()
    # Compare rolling and latest closed UTC trend flags at the time of entry.
    daily=c[c.index.hour==23]
    slow=(daily>daily.rolling(200).mean()).reindex(index,method='ffill')
    hourly=(c>c.rolling(200*24).mean()).loc[index]
    out={}
    for name,w in candidates(prices,index,z).drop(columns='latest').items():
        active=w.gt(0)
        episode=(active&~active.shift(fill_value=False)).cumsum()
        for gate,flag in [('D200',slow),('H200',hourly)]:
            # Entry permission only; resist repeated whipsaw around the moving average.
            allowed=(active&flag).groupby(episode).cummax()
            out[name+'_'+gate]=w.where(allowed,0.)
    return pd.DataFrame(out)
def main():
    prices,sets=market()
    scores=pd.read_parquet(OUT/'pred.parquet').mean(axis=1)
    data=[]
    for period,(frame,tape) in sets.items():
        w=guarded(prices,frame.index,scores.loc[frame.index])
        w.to_parquet(OUT/f'{period}_guard_targets.parquet')
        series=pd.DataFrame(index=frame.index)
        for name in w:
            for sc in ['base','standard','stress']:
                m,r,_=replay(frame,tape,w[name],sc,continuous=True)
                data.append(dict(model=name,period=period,scenario=sc,**m,min_ratio=minimum_ratio(m),cleared=sum(m[k]>v for k,v in SPEC['goal'].items())))
                if sc=='base':series[name]=r
        series.to_parquet(OUT/f'{period}_guard_returns.parquet')
        df=pd.DataFrame(data)
        df.to_csv(OUT/'guard.csv',index=False)
        print(df[(df.period==period)&(df.scenario=='base')][['model','cum_return_pct','cagr_pct','sharpe','sortino','mdd_pct','entries','cleared']].round(4).to_string(index=False),flush=True)
if __name__=='__main__':main()
