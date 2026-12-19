"""Independent factorial and paired block calculations. No trading engine imports."""
from pathlib import Path
import numpy as np,pandas as pd,itertools,json
H=Path(__file__).resolve().parent;R=H/'results'
cfg=json.loads((H/'design.json').read_text(encoding='utf-8-sig'))
fields='cum_return_pct cagr_pct sharpe sortino mdd_pct'.split()
def measure(r):
    x=np.asarray(r);eq=np.r_[1.,np.cumprod(1+x)]
    sd=x.std(ddof=1);dn=np.sqrt(np.mean(np.minimum(x,0)**2));mean=np.sqrt(8760)*x.mean()
    return np.array([100*(eq[-1]-1),100*np.expm1(np.log(eq[-1])*8760/len(x)),mean/sd if sd>1e-12 else 0,mean/dn if dn>1e-12 else 0,100*np.min(eq/np.maximum.accumulate(eq)-1)])
def holm(p):
    ids=np.argsort(p);q=np.zeros(len(p));q[ids]=np.minimum(1,np.maximum.accumulate(np.asarray(p)[ids]*np.arange(len(ids),0,-1)))
    return q
def analyze():
    rows=[];tests=[];incr=[];panel=[];direct=[];months=[]
    for sample,mode in itertools.product(cfg['periods'],cfg['costs']):
        f=pd.read_parquet(R/f'{sample}_{mode}_net.parquet')
        m=pd.read_csv(R/f'{sample}_{mode}_grid.csv',dtype={'tag':str}).set_index('tag')
        meta=dict(sample=sample,cost=mode)
        assert len(f.columns)==36 and f.index.equals(pd.date_range(f.index[0],periods=len(f),freq='h'))
        panel.append(m.reset_index())
        z={a:measure(f[a]) for a in f}
        for a in z:
            np.testing.assert_allclose(z[a],m.loc[a,fields].astype(float),rtol=0,atol=1e-8)
            np.testing.assert_allclose(m.loc[a,['direction','basis','funding']].sum()/10000,z[a][0],atol=1e-7,rtol=0)
        for origin in ['0000','2020']:
            diff=[[] for _ in range(4)]
            for order in itertools.permutations(range(4)):
                k=origin
                for i in order:
                    after=k[:i]+'1'+k[i+1:]
                    diff[i].append(z[after]-z[k]);k=after
                assert k=='1111'
            gains=np.mean(diff,axis=1)
            np.testing.assert_allclose(gains.sum(axis=0),z['1111']-z[origin],rtol=0,atol=1e-10)
            for i,delta in enumerate(gains):
                rows.append(dict(**meta,origin=origin,component='ABCD'[i],**dict(zip(fields,delta)),lowest=min(x[0] for x in diff[i]),highest=max(x[0] for x in diff[i])))
        for a,b in [('0000','1000'),('1000','1100'),('1100','1110'),('1110','1111'),('0101','1101'),('1101','1111'),('2121','1111')]:
            incr.append(dict(**meta,before=a,after=b,**dict(zip(fields,z[b]-z[a]))))
        direct.append(dict(**meta,interaction_kd_hedge=z['1111'][0]-z['1110'][0]-z['1101'][0]+z['1100'][0],
         interaction_upper_kd=z['1111'][0]-z['0111'][0]-z['1101'][0]+z['0101'][0]))
        monthly=np.log1p(f).resample('MS').sum()
        for col in ['0000','1111','1101','2121']:
            for k,q in monthly[col].items():
                months.append(dict(**meta,month=k,tag=col,monthly_pct=100*np.expm1(q),without_month=100*np.expm1(monthly[col].sum()-q)))
        # Resample the same calendar blocks for both arms. Difference in compounded terminal wealth.
        arms=['1111']+[s.split('-')[1] for s in cfg['comparisons']]
        d=np.log1p(f[arms]).resample('D').sum().to_numpy()
        n=len(d);assert n*24==len(f)
        cs=np.vstack([np.zeros(len(arms)),np.cumsum(np.tile(d,(2,1)),axis=0)])
        full=100*np.expm1(d.sum(axis=0))
        for L in (7,30,60):
            rg=np.random.default_rng(18041+L)
            sizes=np.minimum(L,n-np.arange(0,n,L))
            draws=[]
            for _ in range(40):
                start=rg.integers(0,n,(250,len(sizes)))
                draws.append(100*np.expm1((cs[start+sizes]-cs[start]).sum(axis=1)))
            v=np.vstack(draws)
            for j in range(1,len(arms)):
                gap=full[0]-full[j];sampled=v[:,0]-v[:,j]
                np.testing.assert_allclose(gap,z['1111'][0]-z[arms[j]][0],rtol=0,atol=1e-8)
                p=(1+sum(np.abs(sampled-gap)>=abs(gap)))/10001.
                lo,hi=np.quantile(sampled,[.025,.975])
                tests.append(dict(**meta,block=L,control=arms[j],gap=gap,low=lo,high=hi,p=p))
    t=pd.DataFrame(tests);t['holm36']=t.groupby('block').p.transform(holm)
    for key,data in [('attribution',rows),('steps',incr),('tests',t),('all',pd.concat(panel)),('interaction',direct),('months',months)]:
        pd.DataFrame(data).to_csv(R/(key+'.csv'),index=False)
    print(pd.DataFrame(rows).query("origin=='0000'").pivot(index=['sample','cost'],columns='component',values='cum_return_pct').round(5))
    print(t.query("block==30 and sample=='paper'").round(5).to_string(index=False))
    print('min Holm',t.groupby('block').holm36.min())
if __name__=='__main__':analyze()
