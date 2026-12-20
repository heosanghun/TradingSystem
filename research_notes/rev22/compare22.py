from panel22 import *
def concentration(d):
    v=np.sort(np.maximum(0,d))[::-1]
    return (100*v[0]/v.sum(),v.sum()**2/(v@v),d.sum()-v[:5].sum()) if v.sum()>0 else (np.nan,0,d.sum())
if __name__=='__main__':
    if (H/'seal.json').exists():raise RuntimeError('sealed')
    allrows=[]
    for aset in [ASSETS,AUX]:
        ix,u,_=data(aset);b=ix.get_loc('2021-10-01 00:00:00+00:00')
        ids=np.arange(b-1,len(ix)-PERIOD,PERIOD)
        for n in (72,168,336,720):
            for alpha in (.25,.5,1.):
                _,acts=orders(ix,u,aset,ids,(n,alpha))
                for mode in MODES:
                    returns={}
                    for arm in ['kd','direct','rule']:
                        _,pnl,_,_=replay(ix,u,aset,ids,acts[arm],mode,arm,b)
                        returns[arm]=pnl.sum(1)
                    v=returns['kd'];delta=v-returns['direct']
                    allrows.append([len(aset),n,alpha,mode,v.sum(),returns['direct'].sum(),returns['rule'].sum(),*concentration(v),*concentration(delta)])
    t=pd.DataFrame(allrows,columns='assets horizon alpha mode kd direct rule top effective trim5 dtop deffective dtrim5'.split())
    t.to_csv(R/'panel_candidates.csv',index=False)
    print(t.groupby(['horizon','alpha'])[['kd','direct','rule','trim5','dtrim5']].mean().round(1))

