"""Count independently of the backtest engine and evaluate frozen model path choices."""
from shared import *
def bootstrap(r,block):
    # Paired circular resampling. Block sums and second moments avoid hourly expansion.
    n=len(r); b=5000
    rng=np.random.default_rng(8000+block)
    def sr(s,q):
        var=(q-s*s/n)/(n-1)
        return np.where(var>1e-16,(s/n)*np.sqrt(8760/np.maximum(var,1e-16)),np.nan)
    obs=sr(r.sum(0),(r*r).sum(0))
    doubled=np.concatenate([r,r],axis=0)
    moments=np.c_[doubled,doubled**2]
    cs=np.vstack([np.zeros((1,moments.shape[1])),np.cumsum(moments,axis=0)])
    starts=rng.integers(0,n,size=(b,(n+block-1)//block))
    lengths=np.minimum(block,n-np.arange(starts.shape[1])*block)
    draws=[]
    for ss in np.array_split(starts,50):
        vals=(cs[ss+lengths]-cs[ss]).sum(1)
        draws.append(sr(*np.split(vals,2,axis=1)))
    stats=np.vstack(draws)
    results=[]
    for j,name in enumerate(['fixed','policy','shuffled_hidden','task'],1):
        dif=obs[0]-obs[j]
        dist=stats[:,0]-stats[:,j]
        dist=dist[np.isfinite(dist)]
        p=(1+np.sum(np.abs(dist-dif)>=abs(dif)))/(len(dist)+1)
        lo,hi=np.quantile(dist,[.025,.975])
        results.append(dict(reference=name,block=block,delta=dif,lo=lo,hi=hi,p=p,valid=len(dist)))
    adj=0.
    for rank,item in enumerate(sorted(results,key=lambda x:x['p'])):
        adj=max(adj,(4-rank)*item['p'])
        item['holm']=min(1.,adj)
    return results

def evaluate(name,df,prices,z):
    assert z.index.equals(df.index)
    w=reference(prices,df.index)
    arch=pd.read_parquet(PREV/f'results/{name}_paths.parquet')
    assert np.array_equal(w,np.round(2*arch.P61_target.to_numpy())/2)
    paths=pd.DataFrame(index=df.index)
    metrics=[]
    def add(model,v,seed='combined'):
        for scenario in (['baseline','delay_and_double_cost'] if seed=='combined' else ['baseline']):
            a,m=score(df,v if scenario=='baseline' else np.r_[0.,v[:-1]],1 if scenario=='baseline' else 2)
            np.testing.assert_allclose(100*(np.prod(1+m.bar_net_returns)-1),a['cum_return_pct'],atol=1e-9)
            if scenario=='baseline' and seed=='combined':
                paths[model]=m.bar_net_returns
                paths[model+'_decision']=v
                if model=='fixed' and name=='paper':
                    np.testing.assert_allclose(paths[model],arch.half_step_net,rtol=0,atol=1e-12)
            metrics.append(dict(period=name,model=model,seed=seed,scenario=scenario,**a))
    add('fixed',w)
    add('BH',np.ones(len(df)))
    for key in PLAN['losses']:
        add(key,size(w,z[key].mean(axis=1)))
        for seed in PLAN['seeds']:add(key,size(w,z[key][seed]),str(seed))
    if name=='paper':
        add('legacy_S3',size(w,z['legacy_S3'].mean(axis=1)))
        add('teacher',size(w,z['teacher'].mean(axis=1)))
    paths.to_parquet(OUT/f'{name}_path.parquet')
    tests=[]
    for block in [24,720]:
        tests.extend([dict(period=name,**t) for t in bootstrap(paths[['full','fixed','policy','shuffled_hidden','task']].to_numpy(),block)])
    return metrics,tests

def main():
    b,later,prices=get_data()
    d=pd.read_parquet(OUT/'predictions.parquet')
    old=pd.read_parquet(PREV/'results/scores.parquet').query('split == "test"')
    d=d.merge(old[['time','seed','teacher','z']].rename(columns={'z':'legacy_S3','teacher':'old_teacher'}),on=['time','seed'],how='left',validate='one_to_one')
    paper=d[d.time<later.index[0]]
    np.testing.assert_allclose(paper.teacher,paper.old_teacher,rtol=0,atol=1e-7)
    fidelity=[]
    for k in ['legacy_S3']+list(PLAN['losses']):
        part=paper[['fold','seed','teacher',k]]
        by=[g.teacher.corr(g[k]) for _,g in part.groupby(['fold','seed'])]
        fidelity.append(dict(model=k,correlation=part.teacher.corr(part[k]),mean_fold_corr=np.mean(by),
                      mae=np.mean(abs(part[k]-part.teacher)),rmse=np.sqrt(np.mean((part[k]-part.teacher)**2)),
                      sign_agreement=np.mean(np.sign(part[k])==np.sign(part.teacher))))
    fid=pd.DataFrame(fidelity)
    fid.to_csv(OUT/'fidelity.csv',index=False)
    print(fid.round(4).to_string(index=False))
    results=[];tests=[]
    for name,df in [('paper',b.loc['2021-10-01':]),('reused',later)]:
        segment=d[d.time.between(df.index[0],df.index[-1])]
        z=segment.set_index(['time','seed']).sort_index().unstack('seed')
        rows,comp=evaluate(name,df,prices,z)
        results.extend(rows);tests.extend(comp)
    metrics=pd.DataFrame(results)
    metrics.to_csv(OUT/'metrics.csv',index=False)
    report=pd.DataFrame(tests)
    report.to_csv(OUT/'tests.csv',index=False)
    print(metrics.query('seed=="combined" and scenario=="baseline"')[['period','model','cum_return_pct','cagr_pct','sharpe','sortino','mdd_pct','entries']].round(4).to_string(index=False))
    print(report.round(4).to_string(index=False))
if __name__=='__main__':main()
