from btc17 import *
def run():
    verify17();tests=[];summ=[];prefix=[];gaps=[]
    for name in ['paper','check','extra','proxy','nov']:
        ix,u=load_data(name)
        for mode in ['standard','stress']:
            folder=R17/name
            ref=pd.read_parquet(folder/(mode+'_economic.parquet'))
            n=24 if name=='check' else last_hours(name)
            panel={}
            for arm in ['kd','hard','permuted','shifted','no_kd']:
                src=None if arm=='no_kd' else signal(ix,u,name,mode,arm,False)
                z=replay17(ix,u,None,mode,exit_hours=n,source=src,reuse=True,buffer=True)
                panel[arm]=z['net']
                b=account(ix,u,z)
                o=z['orders']
                # Independent unit reconciliation of the signed transfers.
                qty=o.side*o.qty
                spot=np.cumsum(np.bincount(o.hour,weights=qty*((o.leg=='btc').astype(int)-(o.leg=='transfer').astype(int)),minlength=len(ix)))
                fut=np.cumsum(np.bincount(o.hour,weights=qty*(o.leg!='btc'),minlength=len(ix)))
                np.testing.assert_allclose(spot,b.btc,atol=1e-8)
                np.testing.assert_allclose(fut,b.pair,atol=1e-8)
                summ.append(dict(sample=name,cost=mode,arm=arm,**metric(z['net']),fees=o.fee.sum(),impact=o.slippage.sum(),funding=b.funding.sum(),basis=b.basis_net.sum(),spot=b.directional_net.sum()))
                if arm=='kd':
                    np.testing.assert_array_equal(z['net'],ref.both.values)
                    if name=='paper':
                        for j in [3654,11830,13229,17500]:
                            cut={k:a[:j] for k,a in u.items()}
                            ss=signal(ix[:j],cut,name,mode,conditional=False,terminal=False)
                            a=replay17(ix[:j],cut,None,mode,terminal=False,source=ss,buffer=True,reuse=True)
                            np.testing.assert_array_equal(a['net'],z['net'][:j])
                            prefix.append(dict(cost=mode,end=ix[j-1],passed=True))
            f=pd.DataFrame(panel,index=ix);f.to_parquet(folder/(mode+'_both_controls.parquet'))
            t=statistics(f,[('kd',['hard','permuted','shifted','no_kd'])]);t['sample']=name;t['cost']=mode;tests.append(t)
            g=episodes(u[mode+'_parent']>0)
            edge=np.unique(np.r_[0,np.flatnonzero(np.diff(g,prepend=0)>0)+1,len(ix)])
            for i,j in zip(edge,edge[1:]):
                r=100*np.log1p(f.iloc[i:j]).sum()
                gaps.append(dict(sample=name,cost=mode,start=ix[i],end=ix[j-1],**{c:r.kd-r[c] for c in f if c!='kd'}))
        print(name)
    for name,a in [('summary',summ),('prefix',prefix),('tests',pd.concat(tests)),('episodes',gaps)]:
        pd.DataFrame(a).to_csv(R17/('both_'+name+'.csv'),index=False)
if __name__=='__main__':run()
