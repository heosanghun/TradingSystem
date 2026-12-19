"""Exploratory staggered P61, using all 24 UTC closing offsets without picking an hour."""
from engine import *
from policy7 import minimum_ratio
from policy import daily_budget
def candidates(prices,index,z):
    # Recompute the identical daily gate for 24 different end-of-day boundaries.
    c=prices.loc[:index[-1]].asfreq('h').ffill()
    vols=np.log(c).diff().rolling(30*24).std()*np.sqrt(8760)
    tape={}
    for offset in range(24):
        sub=c.loc[c.index.hour==offset]
        on=daily_budget(sub).gt(0)
        episode=(on&~on.shift(1,fill_value=False)).cumsum()
        low=sub.lt(sub.shift().rolling(10).min())
        cut=(low&on).groupby(episode).cummax()
        tape[offset]=(on&~cut).reindex(index,method='ffill').astype(float)
    votes=pd.DataFrame(tape,index=index)
    breadth=votes.mean(axis=1)
    latest=pd.Series(votes.to_numpy()[np.arange(len(index)),index.hour],index=index)
    multiplier=1+z.rolling(24).mean().clip(-1,0)
    amp=(.55/vols.loc[index]).clip(upper=1).mul(4).round()/4
    size=(amp*multiplier).fillna(0.)
    policies={'fraction':breadth,'latest':latest}
    for k in (6,12,18):
        policies['votes'+str(k)]=breadth.ge(k/24).astype(float)
    active=pd.Series(np.nan,index=index)
    active.loc[breadth.ge(.5)]=1.
    active.loc[breadth.lt(.25)]=0.
    policies['majority_hold']=active.ffill().fillna(0.)
    out=pd.DataFrame(policies).mul(size,axis=0)
    # 24 cohorts updated in turn; freeze risk budgets until that cohort closes again.
    out['staggered']=pd.concat([size.loc[index.hour==h].reindex(index).ffill().fillna(0)*votes[h] for h in range(24)],axis=1).mean(axis=1)
    return out
def main():
    prices,datasets=market()
    pred=pd.read_parquet(OUT/'pred.parquet')
    rows=[]
    for period,(f,tape) in datasets.items():
        w=candidates(prices,f.index,pred.loc[f.index].mean(axis=1))
        series=pd.DataFrame(index=f.index)
        w.to_parquet(OUT/f'{period}_clock_targets.parquet')
        for key in w:
            for sc in ['base','standard','stress']:
                m,r,_=replay(f,tape,w[key],sc,band=.05,continuous=True)
                rows.append(dict(model=key,period=period,scenario=sc,**m,min_ratio=minimum_ratio(m),cleared=sum(m[k]>v for k,v in SPEC['goal'].items())))
                if sc=='base':series[key]=r
        series.to_parquet(OUT/f'{period}_clock_returns.parquet')
        df=pd.DataFrame(rows)
        df.to_csv(OUT/'clocks.csv',index=False)
        print(period,df[(df.period==period)&(df.scenario=='base')][['model','cum_return_pct','cagr_pct','sharpe','sortino','mdd_pct','entries','orders','partial']].round(4).to_string(index=False))
if __name__=='__main__':main()
