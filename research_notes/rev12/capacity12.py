"""Sensitivity to unavailable L2 liquidity. Do not change main fills retroactively."""
from engine12 import *
def check_capacity():
    frozen()
    ix,u=inputs12('paper')
    t=pd.read_csv(RES12/'depth_alignment.csv')
    out=[]
    for mode in ['standard','stress']:
        missing=t[(t.cost==mode)&t.sweep_bp.isna()]
        bad=[(a.value-ix[0].value)//60000000000 for a in pd.to_datetime(missing['at'],utc=True)]
        omit=frozenset(divmod(int(x),60) for x in bad)
        for k,arm,carry in [('archive','archive',False),('kd_mix','kd',True),('only','only',True)]:
            z=run12(ix,u,arm,carry,mode,exclude=omit)
            out.append(dict(cost=mode,model=k,unavailable_minutes=len(omit),**stat(z['net'])))
            if k=='kd_mix':
                raw=run12(ix,u,arm,carry,mode)
                np.testing.assert_array_equal(raw['net'],pd.read_parquet(RES12/'paper/net.parquet')[mode+'_kd_mix'])
                # Reconcile funding from opening position, signed rate and exchange mark.
                np.testing.assert_allclose(np.r_[0,raw['balances'][:-1,2]]*u['mark_open']*u['rates'],raw['funding'],rtol=0,atol=1e-9)
    df=pd.DataFrame(out)
    df.to_csv(RES12/'capacity.csv',index=False);print(df.round(5).to_string(index=False))
if __name__=='__main__':check_capacity()
