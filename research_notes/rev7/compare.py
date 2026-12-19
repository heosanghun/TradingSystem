from engine import *
from policy7 import envelopes,adjusted,minimum_ratio

def main():
    sel=json.loads((OUT/'selection.json').read_text())
    for name,d in sel['files'].items():require(sha(D/name)==d,'Changed policy')
    core=sel['chosen']
    prices,datasets=market()
    pred=pd.read_parquet(OUT/'pred.parquet')
    prior=pd.read_csv(OUT/'prior.csv')
    signals=[];res=[]
    for period,(f,tape) in datasets.items():
        require(f.index.equals(pd.date_range(f.index[0],f.index[-1],freq='h')),'clock')
        z=pred.loc[f.index]
        env=envelopes(prices,f.index)
        targets=adjusted(env,z.mean(axis=1))
        if period=='paper':
            orig=pd.read_parquet(D.parent/'rev5/results/paper_path.parquet')
            np.testing.assert_allclose(targets.reference,orig.legacy_S3_decision.loc[targets.index],rtol=0,atol=1e-6)
        targets['no_s3']=env[core]
        for s in z: targets[s]=adjusted(env[[core]],z[s])[core]
        targets.to_csv(OUT/(period+'_targets.csv'))
        series=pd.DataFrame(index=f.index)
        for name in targets:
            for sc in ['base','standard','stress']:
                traced=name in ('reference',core,'no_s3') and sc=='base'
                m,r,log=replay(f,tape,targets[name],sc,band=0 if name=='reference' else .05,record=traced)
                if traced:log.to_csv(OUT/f'{period}_{name}_trades.csv',index=False)
                if sc=='base':series[name]=r
                res.append(dict(period=period,scenario=sc,model=name,**m,
                      cleared=sum(m[k]>v for k,v in SPEC['goal'].items()),min_ratio=minimum_ratio(m)))
        series.to_parquet(OUT/(period+'_returns.parquet'))
        pd.DataFrame(res).to_csv(OUT/'experiments.csv',index=False)
        df=pd.DataFrame(res)
        x=df[(df.period==period)&(df.scenario=='base')&df.model.isin(prior.model)]
        show=df[(df.period==period)&df.model.isin(['reference',core,'no_s3'])].copy()
        cols=['model','scenario','cum_return_pct','cagr_pct','sharpe','sortino','mdd_pct','entries','partial','cleared']
        print(period,show[cols].round(4).to_string(index=False),flush=True)
        print('Exploratory, not fitted:',(x.cleared==5).sum(),x.sort_values('min_ratio',ascending=False)[cols].head(4).round(3).to_string(index=False),flush=True)
if __name__=='__main__':main()
