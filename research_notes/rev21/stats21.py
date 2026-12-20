"""No training. Use aligned daily panels and paired directional episodes, not fills."""
from run21 import *
from math import comb
def signp(w,l):
    n=w+l
    return min(1.,2*sum(comb(n,i) for i in range(min(w,l)+1))/2**n)
def concentration(v):
    p=np.sort(np.maximum(v,0))[::-1]
    return ((100*p[0]/p.sum(),100*p[:5].sum()/p.sum(),p.sum()**2/(p@p)) if p.sum()>0 else (np.nan,np.nan,0))
def groups(root,mode):
    # Identical grouping rule as Rev20. A week of inactivity separates opportunities.
    frames={a:pd.read_parquet(root/(mode+'_'+a+'_ledger.parquet')) for a in ARMS}
    idx=frames['kd'].index
    active=np.logical_or.reduce([(f.target>0)|(f.btc>=.0001) for f in frames.values()])
    ids=np.flatnonzero(active);rows=[]
    for g in np.split(ids,np.flatnonzero(np.diff(ids)>169)+1):
        if not len(g):continue
        i=g[0];j=min(len(idx),g[-1]+2)
        returns={a:100*f.directional_net.iloc[i:j].sum()/(f.nav.iloc[i-1] if i else 1e6) for a,f in frames.items()}
        rows.append(dict(mode=mode,start=idx[i],end=idx[j-1],**returns))
    return pd.DataFrame(rows,columns=['mode','start','end',*ARMS])
def boot(d,L):
    n=len(d);rng=np.random.default_rng(20000+L)
    cs=np.vstack([np.zeros(d.shape[1]),np.cumsum(np.tile(d.values,(2,1)),axis=0)])
    sizes=np.minimum(L,n-np.arange(0,n,L));res=[]
    for _ in range(40):
        i=rng.integers(n,size=(250,len(sizes)))
        res.append(100*np.expm1((cs[i+sizes]-cs[i]).sum(axis=1)))
    return pd.DataFrame(np.vstack(res),columns=d.columns)
def analyze(root):
    panel=pd.read_parquet(root/'net.parquet')
    assert panel.index.equals(pd.date_range(panel.index[0],periods=len(panel),freq='h')) and np.isfinite(panel.values).all() and panel.min().min()>-1
    d=np.log1p(panel).resample('D').sum()
    assert len(d)*24==len(panel)
    gs=[];ct=[];paired=[];tests=[]
    for m in MODES:
        g=groups(root,m);gs.append(g)
        for a in ARMS:
            v=g[a].to_numpy(float);p=concentration(v)
            y=d[m+'_'+a];r=np.add.reduceat(y.to_numpy(),np.arange(0,len(y),30))
            ct.append([m,a,len(v),*p,v.sum()-np.sort(v)[-1:].sum(),v.sum()-np.sort(v)[-5:].sum(),*concentration(r)])
        delta=(g.kd-g.direct).to_numpy(float)
        w=int((delta>1e-8).sum());l=int((delta< -1e-8).sum())
        paired.append([m,len(g),w,l,signp(w,l),*concentration(delta),delta.sum(),delta.sum()-np.sort(delta)[-1:].sum(),delta.sum()-np.sort(delta)[-5:].sum()])
    for L in [7,30,60]:
        if len(d)<2*L:continue
        sim=boot(d,L);ret=100*np.expm1(d.sum())
        for m in MODES:
            a=m+'_kd'
            for arm in ARMS[1:]:
                b=m+'_'+arm;obs=ret[a]-ret[b];v=sim[a]-sim[b];lo,hi=np.quantile(v,[.025,.975])
                p=(1+np.count_nonzero(abs(v-obs)>=abs(obs)))/10001
                gap=d[a]-d[b];drop=gap.nlargest(5).index
                trim=100*(np.exp(d[a].drop(drop).sum())-np.exp(d[b].drop(drop).sum()))
                count=int((gap.groupby(np.arange(len(gap))//30).sum().abs()>1e-10).sum())
                tests.append([m,arm,L,obs,lo,hi,p,count,trim])
    t=pd.DataFrame(tests,columns='mode control block gap low high p active30 ex_top5gap'.split())
    q=pd.DataFrame(paired,columns='mode groups wins losses p top1share top5share effective sum_pp ex_best ex_best5'.split())
    t['holm']=t.groupby('block').p.transform(stats20.holm)
    q['holm']=stats20.holm(q.p)
    c=pd.DataFrame(ct,columns='mode arm groups top1share top5share effective ex_best ex_best5 block_top1 block_top5 block_effective'.split())
    return {'tests':t,'paired':q,'groups':pd.concat(gs,ignore_index=True),'concentration':c}
def save(root,prospective=False):
    z=analyze(root)
    for n,df in z.items():df.to_csv(root/(n+'.csv'),index=False)
    q=z['paired'];a=z['tests'];t=a[a.block==30];c=z['concentration'].query("arm=='kd'")
    print(root.name,q.round(4).to_string(index=False),t.query("control=='direct'").round(5).to_string(index=False),sep='\n')
    verdict={'significant_positive':int(((t.holm<.05)&(t.low>0)).sum()),'total':len(t)}
    verdict['day_test']=bool(len(t)==12 and len(a)==36 and (t.low>0).all() and (t.holm<.05).all() and (t.ex_top5gap>0).all() and (t.active30>=10).all() and (a.gap>0).all())
    verdict['trade_test']=bool(((q.wins+q.losses)>=10).all() and (q.wins>q.losses).all() and (q.holm<.05).all() and (q.ex_best5>0).all() and (q.top1share<=40).all() and (q.effective>=4).all())
    verdict['spread']=bool((c.effective>=4).all() and (c.top1share<=40).all() and (c.ex_best5>0).all())
    metrics_df=pd.read_csv(root/'metrics.csv')
    cols=['cum','cagr','sharpe','sortino','mdd']
    verdict['beats_rev20']=bool(all((metrics_df[metrics_df['mode']==m].set_index('arm').loc['kd',cols]>metrics_df[metrics_df['mode']==m].set_index('arm').loc['rev20',cols]).all() for m in MODES))
    if prospective:
        import collect20 as f
        idx=pd.read_parquet(root/'net.parquet').index
        if not idx.equals(pd.date_range(f.cfg['start'],f.cfg['end_exclusive'],inclusive='left',freq='h',tz='UTC')) or f.utc().date().isoformat()<f.cfg['end_exclusive']:raise ValueError('not complete')
    verdict['prospective']=prospective
    verdict['confirmed']=bool(prospective and all(verdict[k] for k in ['day_test','trade_test','spread','beats_rev20']))
    (root/'verdict.json').write_text(json.dumps(verdict,indent=2))
    return verdict
if __name__=='__main__':
    if (H/'seal.json').exists():raise RuntimeError('sealed')
    for n in old.cfg['historical']:print(save(R/n))

