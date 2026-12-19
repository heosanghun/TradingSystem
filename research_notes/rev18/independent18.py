"""Independent recurrence for P61 and spot fills, with no import of any research strategy."""
import numpy as np, pandas as pd, math
from attribute18 import H,R,measure,fields
root=H.parents[1]
def target(c,ix):
    # Rebuild each UTC daily offset using a state machine, independently of the vectorized archive.
    signals=[];c=c.loc[:ix[-1]].asfreq('h').ffill()
    for j in range(24):
        y=c.loc[c.index.hour==j];lr=np.log(y);sigma=lr.diff().rolling(30).std()
        f=pd.DataFrame(dict(p=y,min20=y.shift().rolling(20).min(),max55=y.shift().rolling(55).max(),
          max10=y.shift().rolling(10).max(),min5=y.shift().rolling(5).min(),avg50=y.rolling(50).mean(),
          avg200=y.rolling(200).mean(),ret30=lr.diff(30),ret7=lr.diff(7),sd=sigma,low10=y.shift().rolling(10).min()))
        channel=trend=bull_break=waiting=rebound=halt=on=False
        q=[]
        for row in f.itertuples():
            if row.p>row.max55:channel=True
            if row.p<row.min20:channel=False;waiting=True
            if row.p<=row.avg200 or not(row.ret30>0 and row.p>row.avg200):
                bull_break=trend=False
            elif channel:bull_break=True
            if bull_break and row.ret7>1.645*row.sd*math.sqrt(7):trend=True
            if waiting and row.p>row.max10:
                waiting=False
                if row.p>row.avg50:rebound=True
            if row.p<row.min5:rebound=False
            if not on:halt=False
            on=bool((trend or rebound) and np.isfinite(row.sd))
            if on and row.p<row.low10:halt=True
            q.append(on and not halt)
        signals.append(pd.Series(q,index=y.index).reindex(ix,method='ffill').values)
        if j==23:
            # The daily sleeve does not stop at the 10-day low. Derive separate uncut exposure below.
            daily=f
    y=daily
    channel=trend=bull_break=waiting=rebound=False;weights=[]
    for row in y.itertuples():
        if row.p>row.max55:channel=True
        if row.p<row.min20:channel=False;waiting=True
        if not (row.p>row.avg200 and row.ret30>0):bull_break=trend=False
        elif channel:bull_break=True
        if bull_break and row.ret7>1.645*row.sd*math.sqrt(7):trend=True
        if waiting and row.p>row.max10:
            waiting=False
            if row.p>row.avg50:rebound=True
        if row.p<row.min5:rebound=False
        weights.append(round(2*min(1,.25/max(row.sd*math.sqrt(365),1e-6)))/2 if (trend or rebound) and np.isfinite(row.sd) else 0.)
    first=pd.Series(weights,index=y.index).reindex(ix).ffill().fillna(0).values
    vol=np.log(c).diff().rolling(720).std().reindex(ix)*math.sqrt(8760)
    second=((.55/vol).clip(upper=1)*4).round().to_numpy()/4*(np.sum(signals,axis=0)>=12)
    second[:23]=0
    return first,second
def execute(px,tape,w,mode):
    cap=1e6;units=0;step=1e-5;nav=[];count=0
    delay,rate,slip=(1,.05,.0003) if mode=='standard' else (5,.025,.0006)
    for i,close in enumerate(px):
        if i:
            mark=px[i-1];value=cap+units*step*mark
            goal=w[i-1] if i<len(px)-1 else 0.
            diff=math.floor(goal*value/mark*1e5)-units
            side=np.sign(diff);pending=abs(diff)
            if goal==0 or units*step*mark<10 or abs(diff*step*mark/value)>=.05:
                for minute in range(delay,60):
                    if pending*step*mark<10:break
                    pv,pq=tape[i,minute-1]
                    if min(pv,pq)<=0:continue
                    ref=pq/pv;bound=ref*1.01
                    available=cap/(bound*1.001) if side>0 else units*step
                    request=min(pending,math.floor(1e5*min(pv*rate,1e4/bound,available)))
                    if request*step*ref<10:continue
                    vol,cost=tape[i,minute]
                    if min(vol,cost)<=0:continue
                    price=cost/vol*(1+side*slip)
                    if price<ref*.99 or price>bound:continue
                    qty=min(request,math.floor(vol*rate*1e5))
                    if qty*step*price<10:continue
                    cap-=qty*step*price*side+qty*step*price*.001
                    units+=qty*side;pending-=qty;count+=1
        assert units>=0 and cap>=-1e-6
        nav.append(cap+units*step*close)
    return np.array(nav),count,units*step*px[-1]
def main():
    ix=pd.date_range('2021-10-01',periods=19728,freq='h',tz='UTC')
    bars=pd.read_parquet(root/'data/cache/btcusdt_1h_20200801_20231231.parquet')
    early=pd.read_csv(root/'data/cache/p05_sources/BTCUSDT_1h.csv',index_col='timestamp_utc',parse_dates=True).loc[:'2020-07']
    close=pd.concat([early.close,bars.close]).asfreq('h').ffill()
    px=close.loc[ix].to_numpy()
    spot=pd.read_parquet(root/'data/cache/btcusdt_1m_20200801_20231231.parquet')
    tail=pd.read_csv(H.parent/'rev7/results/verified_tail.csv',index_col=0,parse_dates=True)
    tape=spot.loc['2021-10':].combine_first(tail).reindex(pd.date_range(ix[0],periods=len(ix)*60,freq='min'))[['volume','quote_volume']].fillna(0).to_numpy().reshape(-1,60,2)
    one,two=target(close,ix);mix=(one+two)/2
    archive=pd.read_parquet(R/'legacy_paths.parquet').decision_weight.reindex(ix).ffill().to_numpy()
    assert np.isfinite(archive).all() and np.min(archive)>=0
    rows=[]
    for mode in ['standard','stress']:
        b=pd.read_parquet(R/f'paper_{mode}_0000_ledger.parquet')
        np.testing.assert_array_equal(mix,b.target)
        for name,w in [('daily',one),('rolling',two),('P61',mix),('legacy_student',archive),('hold',np.ones(len(ix)))]:
            # Matched exit schedule, and separate replication of the original terminal rule.
            for closure in ['matched24','native']:
                if name not in ('P61','legacy_student') and closure=='native':continue
                q=w.copy()
                if closure=='matched24':q[-25:]=0
                nav,n,remaining=execute(px,tape,q,mode)
                if name=='P61' and closure=='native':
                    np.testing.assert_allclose(nav,b.nav,atol=1e-5,rtol=0)
                    print(mode,'max abs NAV difference',max(abs(nav-b.nav)))
                net=np.diff(np.r_[1e6,nav])/np.r_[1e6,nav[:-1]]
                rows.append(dict(mode=mode,name=name,closure=closure,**dict(zip(fields,measure(net))),fills=n,remaining=remaining))
                assert remaining<10,(name,mode,remaining)
    a=pd.DataFrame(rows);a.to_csv(R/'independent.csv',index=False)
    print(a[['mode','name','closure','cum_return_pct','sharpe','mdd_pct']].round(5).to_string(index=False))
if __name__=='__main__':main()
