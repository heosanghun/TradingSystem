"""Report Monte Carlo uncertainty for near-boundary probability-only comparisons.
Keep the original 10,000-sample tables intact. No choice between different p-values.
"""
from base9 import *
def main():
    folder=R/'probability_only'
    p=pd.read_parquet(folder/'scores.parquet')
    y=pd.read_parquet(R/'risk_scores.parquet').event
    past=p.rsub(y,axis=0).shift(25).rolling(4320,min_periods=1)
    calibrated=(p+(past.sum()/(past.count()+720)).fillna(0)).clip(0.,1.)
    contrasts=[('risk',q) for q in ('hard','smooth','permuted','rotated','full')]
    rows=[]
    for name,df in [('raw',p),('calibrated',calibrated)]:
        loss=df.sub(y,axis=0).dropna().pow(2)
        for a in paired(loss,contrasts,'brier',30,100000):rows.append(dict(**a,transform=name))
    t=pd.DataFrame(rows)
    # In all original tests Sharpe p-values exceed every Brier p-value.
    # Retain 10 other tests conservatively by assigning them p=1.
    z=t.p.sort_values()
    t.loc[z.index,'holm20_bound']=np.minimum(1,np.maximum.accumulate(z.values*np.arange(20,10,-1)))
    t.to_csv(folder/'sensitivity_100k.csv',index=False)
    print(t[['transform','control','gain','low','high','p','holm20_bound']].round(6).to_string(index=False))
if __name__=='__main__':main()
