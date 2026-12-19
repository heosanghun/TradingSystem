"""Data-only audit of persisted outputs. No training or trading engine dependencies."""
import offline
from analysis19 import *
R=H/'results'
def main():
    a=[];b=[];rows=[]
    for n in cfg['historical_only']:
        x=pd.read_parquet((H/'dry' if n=='nov' else R)/(n+'.parquet'))
        assert x.shape[1]==20
        for mode in cfg['costs']:
            ref=pd.read_parquet(H.parent/'rev17/results'/n/(mode+'_net.parquet'))
            assert ref.index.equals(x.index)
            for arm in cfg['arms']:
                y=x[mode+'_early_'+arm]
                np.testing.assert_allclose(y,ref[arm],rtol=0,atol=1e-12)
                rows.append([n,mode,arm,'early',len(y),float(abs(y-ref[arm]).max())])
            y=x[mode+'_none_kd']
            np.testing.assert_allclose(y,ref.direction,rtol=0,atol=1e-12)
            rows.append([n,mode,'kd','none',len(y),float(abs(y-ref.direction).max())])
        m,t=analyze(n,x);a.append(m);b.append(t)
        print(n,'30 days',sum((t.block==30)&(t.holm<.05)),decision(t),flush=True)
    pd.DataFrame(rows,columns=['sample','cost','arm','hedge','hours','error']).to_csv(R/'verified.csv',index=False)
    m=pd.concat(a);t=pd.concat(b);t['holm_all']=t.groupby('block').p.transform(holm)
    m.to_csv(R/'metrics.csv',index=False);t.to_csv(R/'tests.csv',index=False)
    print(t.query('block==30 and control=="hard" and cost=="standard"').round(5).to_string(index=False))
    print(m.query('strategy=="standard_early_kd"').round(5).to_string(index=False))
    print(t.groupby('block').agg(n=('p','size'),min_p=('holm_all','min')))
if __name__=='__main__':main()

