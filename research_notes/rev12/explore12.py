"""Post-diagnostic experiments only. No change to primary criteria."""
from engine12 import *
def test():
    frozen()
    stu.OUT10=RES12
    blocks,cols=stu.build_training()
    prior={}
    for i in range(1,len(blocks)+1):
        y=np.concatenate([b[2][b[-1]] for b in blocks[:i]])
        if len(y):prior['n'+str(len(y))]=float(y.mean())
    print('prior',prior,flush=True)
    (RES12/'past_rate.json').write_text(json.dumps(prior))
    results=[]
    for name in ['paper','nov']:
        idx,u=inputs12(name);p=RES12/name
        for mode in ['standard','stress']:
            net=pd.read_parquet(p/'net.parquet')
            panel={};held={}
            for a in ['archive',*ARMS]:
                if name=='paper':
                    base=run12(idx,u,a,True,mode)
                    np.testing.assert_array_equal(base['net'],net[mode+'_'+a+'_mix'])
                for transfer in [False,True]:
                    k=('transfer_' if transfer else 'prior_')+a
                    x=run12(idx,u,a,True,mode,prior=prior,netting=transfer)
                    panel[k]=x['net'];held[k]=x['held']
                    orders=x['orders'];dec=x['reviews']
                    row=dict(cost=mode,period=name,model=k,**stat(x['net']),fees=orders.fee.sum(),slippage=orders.slippage.sum(),funding=x['funding'].sum(),
                             transfers=(orders.leg=='transfer').sum(),trims=(dec.retained<1.).sum())
                    results.append(row)
                    if a=='kd' or a=='archive':
                        orders.to_csv(p/f'{mode}_{k}_orders.csv',index=False)
                        dec.to_csv(p/f'{mode}_{k}_decisions.csv',index=False)
                        if name=='paper':
                            cut=len(idx)-250
                            other=run12(idx[:cut],{t:v[:cut] for t,v in u.items()},a,True,mode,False,prior,transfer)
                            np.testing.assert_array_equal(other['net'],panel[k][:cut])
            pd.DataFrame(panel,index=idx).to_parquet(p/(mode+'_extra.parquet'))
            pd.DataFrame(held,index=idx).to_parquet(p/(mode+'_active.parquet'))
    tab=pd.DataFrame(results)
    tab.to_csv(RES12/'extra.csv',index=False)
    print(tab.query("period=='paper'").iloc[:,:8].round(4).to_string(index=False))
if __name__=='__main__':test()
