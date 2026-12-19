"""Robustness checks and interval estimates. No filtering of unfavourable observations."""
from base import *
from policy import decisions
from ts.eval.significance import ledoit_wolf_and_block_bootstrap_test as paired
from dataclasses import asdict

from tail import post_archive
def main():
    post_archive()
    x=pd.read_parquet(OUT/'paper_paths.parquet')
    paper=bars().loc['2021-10-01':]
    assert paper.index.equals(x.index)
    rows=[]
    for name in ['P61_S3','P61','half_step','half_without_S3']:
        w=x[name+'_target'].to_numpy() if name!='half_without_S3' else np.round(x.P61_target.to_numpy()*2)/2
        assert np.all((np.diff(w,prepend=0)==0)|(x.index.hour==23))
        if name=='half_without_S3': print('different targets',sum(w!=x.half_step_target))
        for mode,v,mult in [('base',w,1),('double',w,2),('lag',np.r_[0,w[:-1]],1),('double_lag',np.r_[0,w[:-1]],2)]:
            a,r=score(paper,v,mult)
            rows.append(dict(model=name,test=mode,**a))
            if mode=='base':
                if name!='half_without_S3': np.testing.assert_allclose(x[name+'_net'],r.bar_net_returns,rtol=0,atol=1e-14)
                else: x[name+'_net']=r.bar_net_returns
    res=pd.DataFrame(rows)
    res.to_csv(OUT/'stress.csv',index=False)
    print(res[['model','test','cum_return_pct','sharpe','sortino','mdd_pct','entries']].round(4).to_string(index=False))
    q=x.filter(regex='_net$').groupby(pd.Grouper(freq='QE')).agg(lambda r:100*((1+r).prod()-1))
    q.to_csv(OUT/'quarters.csv')
    print(q[['P61_S3_net','BH_net']].round(2).to_string())
    a=x.P61_S3_net.to_numpy()
    groups=np.cumsum((x.P61_S3_target>0)&(x.P61_S3_target.shift(fill_value=0)==0))
    detail=[]
    for key,part in x.groupby(groups):
        if key==0: continue
        keep=groups!=key
        unexposed=np.where(keep,a,0)
        sr=np.sqrt(8760)*np.mean(unexposed)/np.std(unexposed,ddof=1)
        detail.append(dict(entry=part.index[0],last_target=part.index[part.P61_S3_target>0][-1],
                     trade_net_pct=100*((1+part.P61_S3_net).prod()-1),
                     omitted_return_pct=100*(np.prod(1+unexposed)-1),omitted_sharpe=sr))
    tr=pd.DataFrame(detail)
    tr.to_csv(OUT/'episodes.csv',index=False)
    print(tr.to_string(index=False))
    tests=[]
    for label in ['P61','BH']:
        res=asdict(paired(a,x[label+'_net'].to_numpy(),label,n_bootstrap=5000,block_size=24))
        tests.append(res)
        print(label,res['bootstrap_p_value'],res['ci95_delta_sr_low'],res['ci95_delta_sr_high'],flush=True)
    (OUT/'tests.json').write_text(json.dumps(tests,indent=2))
if __name__=='__main__': main()
