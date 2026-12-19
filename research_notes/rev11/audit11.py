"""Supplementary comparisons. Do not replace the original pre-scoring checks."""
from engine11 import *
from data11 import alt_data,pullback
from inference11 import paired_daily as test_pairs
def dislocation(c,b):
    # Freeze beta and scale at t-1. Buy only large negative residuals after two days.
    x=np.log(c).diff()
    y=np.log(b).diff()
    beta=x.rolling(90).cov(y).div(y.rolling(90).var(),axis=0).shift(1)
    eps=x-beta.mul(y,axis=0)
    extreme=eps.rolling(2).sum() < -2*np.sqrt(2)*eps.rolling(60).std().shift(2)
    return extreme.rolling(3).max().fillna(0)/4
def main():
    check11()
    _,_,prices=get_data()
    _,dc,_,_=alt_data()
    bench=prices.resample('D').last().reindex(dc.index)
    new=dislocation(dc,bench)
    scores=pd.read_parquet(V8/'results/scores.parquet')
    tests=[];out=[];audit=[];wins=[];alpha_test=[]
    for name in ('paper','check'):
        f,u=dataset(name);ix=f.index;days=ix[ix.hour==0]
        other=new.loc[days].values
        for at in (len(days)//3,len(days)-14):
            stamp=days[at]
            pd.testing.assert_frame_equal(dislocation(dc.loc[:stamp],bench.loc[:stamp]),new.loc[:stamp])
        q=scores.loc[ix]
        for mode in ('standard','stress'):
            panel=pd.DataFrame(index=ix)
            comp={}
            archived=pd.read_parquet(R11/name/'net.parquet')
            cases=[('archive','archive',False,None),('plain','plain',False,None),('dip','archive',True,other),('standalone','only',True,other)]
            for label,arm,mix,signals in cases:
                a=run(f,u,arm,mix,mode,sig=signals)
                if label in ('archive','plain'):np.testing.assert_array_equal(a['r'],archived[mode+'_'+label].values)
                if label in ('dip','standalone','archive'):
                    comp[label]=a
                    out.append(dict(period=name,mode=mode,label=label,**stat(a['r']),**concentration(a['r'],ix,episodes(a['active']),'')))
                    starts=pd.date_range(ix[0],periods=21 if name=='paper' else 1,freq='MS')
                    for t in starts:
                        mask=(ix>=t)&(ix<t+pd.DateOffset(months=7))
                        wins.append(dict(period=name,cost=mode,strategy=label,start=str(t.date()),**concentration(a['r'][mask],ix[mask],episodes(a['active'][mask]),'')))
                    if label=='dip':
                        a['ledger'].to_csv(R11/name/f'{mode}_shock_ledger.csv',index=False)
                panel[label]=a['r']
            for k in ['S0','S1','S2','S3','S4']:
                b=q.filter(like=k+'_').mean(axis=1)
                v=dict(u);v['archived']=target(prices.loc[:ix[-1]],ix,b).values
                a=run(f,v,'archive',False,mode)
                panel[k]=a['r']
                out.append(dict(period=name,mode=mode,label=k,**stat(a['r']),**concentration(a['r'],ix,episodes(a['active']),'')))
            panel.to_parquet(R11/name/f'{mode}_supplement.parquet')
            z=daily(panel.standalone)
            alpha_test.append(dict(period=name,mode=mode,corr=z.corr(daily(panel.archive)),**alpha(z,bench.pct_change().loc[days])))
            for row in test_pairs(panel,[('archive','S0'),('archive','plain'),('S3','S4'),('dip','archive')],30):
                tests.append(dict(period=name,mode=mode,**row))
        # Check a truncated replay and perturb later tape, sidestepping the scheduled terminal liquidation.
        for arm,mix in [('kd',True),('archive',False)]:
            a=run(f,u,arm,mix,'standard')
            for cut in (len(ix)//4,len(ix)//2,len(ix)-255):
                sub={k:v[:cut//24] if k in ['dc','q','signals'] else v[:cut] for k,v in u.items()}
                b=run(f.iloc[:cut],sub,arm,mix,'standard')
                np.testing.assert_array_equal(b['r'][:-2],a['r'][:cut-2])
                np.testing.assert_array_equal(b['target'][:-2],a['target'][:cut-2])
                audit.append([name,arm,cut])
        led=a['ledger']
        # The first submitted size must not change if we change that minute's market VWAP.
        first=led.iloc[0];v=dict(u);v['tape']=u['tape'].copy()
        v['tape'][int(first.hour_index),int(first.minute),1]*=1.0001
        trial=run(f,v,'archive',False,'standard')['ledger'].iloc[0]
        assert first.requested==trial.requested and first.price!=trial.price
    pd.DataFrame(out).to_csv(R11/'supplement.csv',index=False)
    pd.DataFrame(tests).to_csv(R11/'supplement_tests.csv',index=False)
    pd.DataFrame(wins).to_csv(R11/'supplement_windows.csv',index=False)
    pd.DataFrame(alpha_test).to_csv(R11/'supplement_alpha.csv',index=False)
    (R11/'prefix_checks.json').write_text(json.dumps(audit))
    print(pd.DataFrame(out).query('mode=="standard"').iloc[:,:8].round(4).to_string(index=False))
    print('passed',len(audit))
if __name__=='__main__':main()
