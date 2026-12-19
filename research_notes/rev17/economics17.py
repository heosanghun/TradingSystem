"""Post-primary separate accounting tests. No reference or future rules reselected."""
from btc17 import *
def run():
    verify17()
    data=[];ws=[];alltest=[]
    for name in ['paper','check','extra','proxy','nov']:
        ix,u=load_data(name)
        n=24 if name=='check' else last_hours(name)
        for mode in ['standard','stress']:
            frame=pd.read_parquet(R17/name/(mode+'_net.parquet'))
            panels={}
            old=signal(ix,u,name,mode,conditional=False)
            for label,buf,reuse in [('guard',False,False),('buffer',True,False),('convert',False,True),('both',True,True),('screen',True,True)]:
                src=old if label!='screen' else signal(ix,u,name,mode)
                z=replay17(ix,u,None,mode,exit_hours=n,source=src,buffer=buf,reuse=reuse)
                if label=='guard':np.testing.assert_array_equal(z['net'],frame.dynamic_only.values)
                b=account(ix,u,z)
                o=z['orders'];rev=o.query("leg=='transfer' and side>0")
                data.append(dict(sample=name,cost=mode,variant=label,reverse_qty=rev.qty.sum(),min_cash=(b.cash/b.nav)[b.pair>0].min(),
                     **metric(z['net']),fees=o.fee.sum(),impact=o.slippage.sum(),funding=b.funding.sum()))
                panels[label]=z['net']
                if label in ['both','screen']:
                    b.to_parquet(R17/name/(mode+'_'+label+'_ledger.parquet'))
                    o.to_csv(R17/name/(mode+'_'+label+'_fills.csv'),index=False)
                if name=='paper':
                    for w in windows(ix,z['net'],z['held']):ws.append(dict(cost=mode,arm=label,**w))
            panels['rev16']=frame.rev16.values
            f=pd.DataFrame(panels,index=ix)
            f.to_parquet(R17/name/(mode+'_economic.parquet'))
            t=statistics(f,[('both',['rev16','guard','buffer','convert'])]);t['sample']=name;t['cost']=mode;alltest.append(t)
            pd.DataFrame(data).to_csv(R17/'economic.csv',index=False)
            print(name,mode,flush=True)
    pd.DataFrame(ws).to_csv(R17/'economic_windows.csv',index=False)
    pd.concat(alltest).to_csv(R17/'economic_tests.csv',index=False)
if __name__=='__main__':run()
