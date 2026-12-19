"""Diagnose why better drawdown probabilities need not give better trading."""
from base9 import *
def main():
    scores=pd.read_parquet(R/'risk_scores.parquet').dropna()
    net=pd.read_parquet(R/'risk_returns.parquet')
    _,later,prices=get_data()
    w=target(prices,later.index,later.close*0).loc[scores.index]
    losses=scores[kd.ARMS].sub(scores.event,axis=0).pow(2)
    returns=later.close.shift(-24)/later.close-1
    obs=pd.DataFrame(dict(advantage=losses.hard-losses.full,shuffle_adv=losses.shuffle_all-losses.full,
        event=scores.event,rawret=returns.loc[w.index],probability=scores.full,nonKD=scores.hard),index=w.index)
    groups={'all':np.ones(len(w),bool),'off':w.eq(0),'active':w.gt(0),'daily_active':w.gt(0)&(w.index.hour==23),
        'event':obs.event.eq(1),'clear':obs.event.eq(0)}
    for year in (2024,2025,2026):groups[str(year)]=w.index.year==year
    rows=[]
    for name,mask in groups.items():
        z=obs.loc[mask]
        rows.append(dict(group=name,count=len(z),total_gain_pct=100*z.advantage.sum()/obs.advantage.sum(),**z.mean().to_dict()))
    table=pd.DataFrame(rows)
    table.to_csv(R/'attribution.csv',index=False)
    # Descriptive alignment check. 24 possible UTC sampling offsets are not independent experiments.
    per=obs.groupby(obs.index.hour)[['advantage','shuffle_adv']].mean()
    per.to_csv(R/'offset_check.csv')
    print(table.round(6).to_string(index=False));print('positive daily offsets',(per>0).sum().to_dict())
    # A calibration check using only labels that have matured BEFORE the decision, not contemporaneous outcomes.
    # Additive 180-day rolling residual with a 30-day prior at zero; fixed across all arms.
    diff=scores[kd.ARMS].rsub(scores.event,axis=0)
    past=diff.shift(25).rolling(180*24,min_periods=1)
    change=(past.sum()/(past.count()+720)).fillna(0.)
    adj=(scores[kd.ARMS]+change).clip(0,1)
    for cut in [100,1561,len(obs)//2]:
        u=diff.iloc[:cut-24].tail(4320)
        np.testing.assert_allclose(change.iloc[cut],u.sum()/(len(u)+720),atol=1e-12)
    adj.to_parquet(R/'calibrated.parquet')
    calibrated=adj.sub(scores.event,axis=0).pow(2)
    res=controls(calibrated,kd.P['comparisons'],'brier')
    res.to_csv(R/'calibration_tests.csv',index=False)
    print(res.query('block==30').round(6).to_string(index=False))
if __name__=='__main__':main()
