import pandas as pd, numpy as np
from pathlib import Path
def detail(root):
    results=[]
    for mode in ('standard','stress'):
        p=root/'results'/('paper_'+mode)
        x=pd.read_parquet(str(p)+'_net.parquet')
        m=np.expm1(np.log1p(x).resample('MS').sum())*100
        a=m[['0000','0001','1101','1110','1111']].copy()
        b=pd.read_parquet(str(p)+'_1111_ledger.parquet')
        d=b[['directional_net','basis_net','funding']].resample('MS').sum().div(b.nav.resample('MS').last().shift(1,fill_value=1e6),axis=0)*100
        np.testing.assert_allclose(d.sum(axis=1),a['1111'],rtol=0,atol=1e-8)
        z=a.join(d);z['hedge_gap']=a['1111']-a['1110']
        z['flip']=(z['0000']<=1e-8)&(z['1111']>1e-8)
        z['mode']=mode;z.index=z.index.strftime('%Y-%m')
        results.append(z)
    return pd.concat(results).rename_axis('month').reset_index()
if __name__=='__main__':
    m=detail(Path('.'));m.to_csv('monthly.csv',index=False)
    for key,x in m.groupby('mode'):
        y=x[x.flip]
        print(key,'positive',x[['0000','0001','1101','1110','1111']].gt(1e-8).sum().to_dict(),'strict',x['1111'].gt(0).sum())
        print('flip',len(y),'flat',sum(abs(y['0000'])<1e-8),'no hedge pos',sum(y['1110']>1e-8),'lost',sum((x['0000']>1e-8)&(x['1111']<=1e-8)))
        print('min med max',y['1111'].agg(['min','median','max']).values, 'thresholds',[(k,sum(y['1111']>k),sum(x['1111']>k),sum(x['0000']>k)) for k in [.1,.5,1]])
        if key=='standard':print(y.drop(columns=['mode','flip','1101','0001']).round(5).to_string(index=False))

