import numpy as np
import pandas as pd
from inputs import SPEC,require,reference
from policy import daily_budget

def envelopes(history,index):
    """Underlying P61 trigger, with volatility capacities, rounded to spot weights."""
    closes=history.loc[:index[-1]]
    day=closes.loc[closes.index.hour==23].asfreq('D')
    hours=closes.asfreq('h').ffill()
    dr=np.log(day).diff()
    hr=np.log(hours).diff()
    vday=dr.rolling(30).std()*np.sqrt(365)
    vhour=(hr.rolling(720).std()*np.sqrt(8760)).reindex(day.index)
    vd=(dr.clip(upper=0).pow(2).rolling(30).mean()*730).pow(.5)
    vol={'daily30':vday,'hourly30':vhour,'downside30':vd,'blend7_30':.5*(vday+dr.rolling(7).std()*np.sqrt(365))}
    budget=daily_budget(day)
    on=budget>0
    clock=index[index.hour==23]
    base=(budget*2).round()/2
    # Low10 and trail cut an episode until the next new P61 entry.
    ep=(on & ~on.shift(1,fill_value=False)).cumsum()
    prev=day.shift(1)
    stop=day.lt(prev.rolling(10).min())
    dd=1-day/day.groupby(ep).cummax()
    trailing=dd.gt((2.5*vday.shift(1)/np.sqrt(365)).clip(.04,.12))
    gates={'gate':on,'low10':on&~(stop&on).groupby(ep).cummax(),
           'trail':on&~(trailing&on).groupby(ep).cummax(),
           'momentum':on & (day>day.rolling(10).mean())}
    signals={'reference':base}
    for s in SPEC['variants']['scale']:signals['scale_'+str(s)]=(base*s).clip(upper=1)
    for kind,v in vol.items():
        for annual in SPEC['variants']['annual_vol']:
            cap=(annual/v.clip(lower=.01)).clip(upper=1)
            cap=(cap*4).round()/4
            for key,flag in gates.items():
                signals[f'{kind}_{annual}_{key}']=cap.where(flag,0)
    plans=pd.DataFrame(signals).reindex(clock).fillna(0)
    require(np.isfinite(plans.values).all() and plans.min().min()>=0 and plans.max().max()<=1,'Bounds')
    return plans
def adjusted(plans,z):
    """S3 only trims the long exposure; exact same risk multiplier as rev5."""
    require(z.index.is_monotonic_increasing and z.index.is_unique and z.abs().max()<=1 and np.isfinite(z).all(),'S3')
    risk=1+z.rolling(24,min_periods=24).mean().clip(-1,0).reindex(plans.index)
    require(risk.notna().all(),'incomplete S3')
    return plans.mul(risk,axis=0)
def metrics(r):
    x=np.asarray(r,float)
    e=np.r_[1.,np.cumprod(1+x)]
    require(np.isfinite(e).all() and min(e)>0,'invalid portfolio')
    ratio=np.sqrt(8760)*x.mean()
    sd=x.std(ddof=1);dn=np.sqrt(np.mean(np.minimum(x,0)**2))
    return dict(cum_return_pct=(e[-1]-1)*100,cagr_pct=(e[-1]**(8760/len(x))-1)*100,
          sharpe=ratio/sd if sd>1e-12 else 0,sortino=ratio/dn if dn>1e-12 else 0,
          mdd_pct=100*(e/np.maximum.accumulate(e)-1).min())
def minimum_ratio(m):
    return min((v/m[k] if m[k]<0 else 0) if k=='mdd_pct' else m[k]/v for k,v in SPEC['goal'].items())
