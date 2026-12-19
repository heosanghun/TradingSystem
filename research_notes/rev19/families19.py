"""Historical candidate audit. Compare on joint UTC calendar, retain each archive's costs."""
import offline
from analysis19 import *
R=H/'results';D=H.parent
def daily(q):
    assert q.index.is_monotonic_increasing and not q.index.has_duplicates and np.isfinite(q.values).all()
    return np.log1p(q).resample('D').sum()
def analyze_book(a):
    n,k=a.shape;tot=a.sum().values
    cs=np.vstack([np.zeros(k),np.cumsum(np.tile(a.to_numpy(),(2,1)),axis=0)])
    rows=[]
    for block in [7,30,60]:
        rng=np.random.default_rng(19190+block);sizes=np.minimum(block,n-np.arange(0,n,block))
        v=[]
        for z in range(100):
            starts=rng.integers(n,size=(50,len(sizes)))
            v.append((cs[starts+sizes]-cs[starts]).sum(axis=1))
        sample=np.vstack(v)
        for ref in ['zero','R19_standard_early_hard','R19_standard_early_no_kd']:
            i=a.columns.get_loc('R19_standard_early_kd')
            y=sample if ref=='zero' else sample-sample[:,[a.columns.get_loc(ref)]]
            pt=tot if ref=='zero' else tot-tot[a.columns.get_loc(ref)]
            sd=y.std(axis=0,ddof=1);ok=sd>1e-9
            sup=(abs(y[:,ok]-pt[ok])/sd[ok]).max(axis=1)
            c=np.quantile(sup,.95)
            rows.append([block,ref,k,ok.sum(),pt[i]*100,(pt[i]-sd[i]*c)*100,(pt[i]+sd[i]*c)*100,(1+(sup>=abs(pt[i])/sd[i]).sum())/(1+len(sup))])
    return pd.DataFrame(rows,columns='days reference paths valid log_gain_x100 low high maxT_p'.split())
def main():
    orig=pd.read_parquet(R/'paper.parquet')
    parts=[daily(pd.read_parquet(D/'rev18_recheck/p_paths.parquet')).add_prefix('old_')]
    for p in sorted((D/'rev7/results').glob('paper*returns.parquet')):
        parts.append(daily(pd.read_parquet(p)).add_prefix('R7_'))
    parts.append(daily(pd.read_parquet(D/'rev18/results/paper_standard_net.parquet')).add_prefix('R18_'))
    parts.append(daily(orig).add_prefix('R19_'))
    alt=[];blend=pd.DataFrame(index=orig.index)
    for cost in cfg['costs']:
        z=orig[cost+'_early_kd']
        for step in [0,1,5]:
            if step:
                y=pd.read_parquet(D/'rev17/results/panel'/f'{cost}_{step}_net.parquet')
                assert y.index.equals(z.index)
                parts.append(daily(y).add_prefix(f'panel_{cost}_{step}_'))
                eq=(1e6*(1+z).cumprod()+95000*(1+y.kd).cumprod())/1095000
            else:eq=(1+z).cumprod()
            r=eq/eq.shift(fill_value=1)-1
            blend[cost+str(step)]=r
            d=daily(r);w=[]
            for start in pd.date_range(d.index[0],periods=21,freq='MS'):
                v=d.loc[(d.index>=start)&(d.index<start+pd.DateOffset(months=7))]
                w.append(100*np.expm1(v.sum()-v.rolling(90).sum().max()))
            alt.append([cost,step,100*(eq.iloc[-1]-1),100*(eq/eq.cummax().clip(lower=1)-1).min(),100*np.expm1(d.sum()-d.nlargest(5).sum()),sum(i>0 for i in w),np.median(w)])
    q=pd.DataFrame(alt,columns='cost step net mdd without5 positive_windows_after90 median_after90'.split())
    q.to_csv(R/'diversification.csv',index=False);print(q.round(4).to_string(index=False))
    parts.append(daily(blend[['standard1','standard5','stress1','stress5']]).add_prefix('mix_'))
    f=pd.concat(parts,axis=1)
    assert len(f)==822 and not f.columns.duplicated().any() and not f.isna().any().any()
    print('all, distinct daily',f.shape,f.round(12).T.drop_duplicates().shape[0])
    f.to_parquet(R/'selection_daily.parquet')
    t=analyze_book(f);t.to_csv(R/'selection.csv',index=False);print(t.round(5).to_string(index=False))
if __name__=='__main__':main()

