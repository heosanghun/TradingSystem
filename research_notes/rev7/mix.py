"""Last exploratory family. Combine the daily reference and rolling clocks in one funded account."""
from clocks import candidates
from engine import *
from policy7 import envelopes,adjusted,minimum_ratio

def make(prices,index,z):
    day=adjusted(envelopes(prices,index)[['reference']],z).reference.reindex(index).ffill().fillna(0)
    rolling=candidates(prices,index,z)
    combos={}
    # During a typical entry the baseline uses half and the rolling arm uses full capacity.
    for key in ['staggered','votes12','votes18']:
        roll=rolling[key]
        combos[key+'_equal']=(day+roll)/2
        combos[key+'_defensive']=(2*day+roll)/3
        combos[key+'_balanced']=(day+roll/2).clip(upper=1.)
    return pd.DataFrame(combos)
def main():
    prices,sets=market()
    s=pd.read_parquet(OUT/'pred.parquet').mean(axis=1)
    rows=[]
    for period,(f,tape) in sets.items():
        targets=make(prices,f.index,s.loc[f.index])
        series=pd.DataFrame(index=f.index)
        targets.to_parquet(OUT/f'{period}_mix_targets.parquet')
        for name,v in targets.items():
            for sc in ['base','standard','stress']:
                m,r,log=replay(f,tape,v,sc,record=True,continuous=True)
                rows.append(dict(model=name,period=period,scenario=sc,**m,min_ratio=minimum_ratio(m),
                            cleared=sum(m[k]>threshold for k,threshold in SPEC['goal'].items())))
                if sc=='base':
                    series[name]=r
                    log.to_csv(OUT/f'{period}_{name}_trades.csv',index=False)
        series.to_parquet(OUT/f'{period}_mix_returns.parquet')
        df=pd.DataFrame(rows)
        df.to_csv(OUT/'mix.csv',index=False)
        print(period,df[(df.period==period)&(df.scenario=='base')][['model','cum_return_pct','cagr_pct','sharpe','sortino','mdd_pct','entries','partial','cleared']].round(4).to_string(index=False),flush=True)
if __name__=='__main__':main()
