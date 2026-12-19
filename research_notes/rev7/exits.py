"""Secondary exploratory study after first 51 candidates. Keep all outcomes."""
from engine import *
from policy7 import envelopes,adjusted,minimum_ratio

def exits(f,prices):
    # All inputs are past or just-closed candles. Delay execution until following hour.
    idx=f.index
    close=prices.loc[:idx[-1]]
    daily=close[close.index.hour==23].asfreq('D')
    prior=daily.shift(1)
    rv=np.log(daily).diff().rolling(30).std().shift()
    ci=close.loc[idx]
    def byday(x):return x.shift(freq='-23h').reindex(idx,method='ffill')
    out={}
    for n in [5,10,20]:
        daily_low=byday(prior.rolling(n).min())
        out[f'close{n}']=ci.lt(daily_low)
        hourly_low=close.asfreq('h').ffill().shift().rolling(24*n).min()
        out[f'channel{n}']=ci.lt(hourly_low.loc[idx])
        ma=byday(prior.rolling(n).mean())
        out[f'average{n}']=ci.lt(ma)
    # Distance from high measured in prior daily volatility units.
    peak=close.asfreq('h').ffill().rolling(7*24).max().loc[idx]
    for n in [1.5,2.,2.5,3.]:
        out[f'high7_{n}']=ci.lt(peak*np.exp(-n*byday(rv)))
    return out

def protect(target,hit):
    schedule=target.reindex(hit.index).ffill().fillna(0)
    on=schedule>0
    episodes=(on&~on.shift(fill_value=False)).cumsum()
    triggered=(on&hit).groupby(episodes).cummax()
    first=triggered&~triggered.shift(fill_value=False)
    return target.mask(triggered.loc[target.index],0),first

def main():
    prices,sets=market()
    pred=pd.read_parquet(OUT/'pred.parquet')
    variants=['hourly30_0.55_gate','daily30_0.55_gate','blend7_30_0.35_gate']
    rows=[]
    for period,(frame,tape) in sets.items():
        z=pred.loc[frame.index].mean(axis=1)
        allplans=adjusted(envelopes(prices,frame.index)[variants],z)
        checks=exits(frame,prices)
        series=pd.DataFrame(index=frame.index)
        for name in variants:
            for key,h in checks.items():
                w,early=protect(allplans[name],h)
                for sc in ['base','standard','stress']:
                    a,r,_=replay(frame,tape,w,sc,early=early)
                    if sc=='base':series[name+'_'+key]=r
                    rows.append(dict(model=name+'_'+key,period=period,scenario=sc,**a,min_ratio=minimum_ratio(a),
                        cleared=sum(a[k]>v for k,v in SPEC['goal'].items())))
        series.to_parquet(OUT/f'{period}_exit_returns.parquet')
        df=pd.DataFrame(rows)
        df.to_csv(OUT/'exits.csv',index=False)
        a=df[(df.period==period)&(df.scenario=='base')]
        print(period,len(a),sum(a.cleared==5),a.sort_values('min_ratio',ascending=False)[['model','cum_return_pct','cagr_pct','sharpe','sortino','mdd_pct','entries']].head(8).round(3).to_string(index=False))
if __name__=='__main__':main()
