"""Secondary after the primary read. No primary or future strategy selection."""
from study16 import *
def run():
    verify16()
    rows=[]
    for name in ['paper','check','extra','proxy','nov']:
        ix,u=load_data(name)
        for mode in ['standard','stress']:
            s=shadow(ix,u,name,mode,'kd')
            frame=pd.read_parquet(P/name/(mode+'_net.parquet'))
            for weight in [.55,.65,.75]:
                n=24 if name=='check' else last_hours(name)
                try:a=execution(ix,u,None,mode,source=s,exit_hours=n,weight=weight)
                except AssertionError as err:
                    import traceback
                    if 'assert pair==0' not in traceback.extract_tb(err.__traceback__)[-1].line:raise
                    rows.append(dict(sample=name,cost=mode,weight=weight,status='failed_terminal'));continue
                if weight==.65:np.testing.assert_array_equal(a['net'],frame.kd)
                b=account(ix,u,a)
                if weight==.75:
                    b.to_parquet(P/name/(mode+'_w75.parquet'))
                    a['orders'].to_csv(P/name/(mode+'_w75_fills.csv'),index=False)
                rows.append(dict(sample=name,cost=mode,weight=weight,status='ok',min_cash_share=(b.cash/b.nav).min(),**report(a)))
        print(name,flush=True)
    pd.DataFrame(rows).to_csv(P/'posthoc_weights.csv',index=False)
if __name__=='__main__':run()
