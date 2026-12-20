import core22 as c
from panel22 import *
if __name__=='__main__':
    if (H/'seal.json').exists():raise RuntimeError('sealed')
    ix,u=c.old.e.load_data('paper');s=c.old.signals(ix,u)
    nav=pd.read_parquet(R/'dev/nav.parquet')
    r=[]
    for capital in [960000,970000]:
        for factor in [1.04,1.06,1.08]:
            for mode in MODES:
                p=[72,.24,.28,0.,336,-.12,factor]
                z=c.get(ix,u,s,mode,p,'paper',budget=capital)
                value=z['balances'][:,3]+(1e6-capital)+nav[mode+'_kd'].values-NAV
                r.append([capital,factor,mode,*c.old.metrics(value/np.r_[1e6,value[:-1]]-1)])
    x=pd.DataFrame(r,columns='budget factor mode cum cagr sharpe sortino mdd ex5 ex90'.split());print(x.round(4).to_string(index=False))
    x.to_csv(R/'allocation.csv',index=False)

