import core22 as c
from panel22 import *
def report():
    if (H/'seal.json').exists():raise RuntimeError('sealed')
    for src,dest in [('dev','initial'),('auxiliary','initial_auxiliary')]:
        p=R/src
        if not (R/dest).exists():
            assert p.parent.resolve()==R.resolve()
            p.rename(R/dest)
        run('dev',R/src,ASSETS if src=='dev' else AUX,(336,.25))
    nav=pd.read_parquet(R/'dev/nav.parquet')
    rows=[]
    for mode in MODES:
        with np.load(R/'budget_curves.npz') as f:
            for j in [8,9]:
                value=c.BUDGET*(1+f[str(j)+'_'+mode]).cumprod()+nav[mode+'_kd'].values
                rows.append([mode,j,*c.old.metrics(value/np.r_[1e6,value[:-1]]-1)])
    print(pd.DataFrame(rows).round(4).to_string())
if __name__=='__main__':report()

