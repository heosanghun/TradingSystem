from engine12 import *
from inference11 import concentration as conc
def main():
    frozen()
    rows=[];audit=[]
    for name in ('paper','nov'):
        idx,u=inputs12(name)
        out=RES12/name;out.mkdir(exist_ok=True)
        pnl={};held={}
        for mode in ['standard','stress']:
            for arm,mix in [('archive',False),('archive',True),('only',True),('kd',False)]+[(a,True) for a in ARMS]:
                k=arm+('_mix' if mix and arm!='only' else '')
                key=mode+'_'+k
                x=run12(idx,u,arm,mix,mode)
                if name=='paper' and k=='archive':
                    np.testing.assert_allclose(x['net'],pd.read_parquet(R11/'paper/net.parquet')[key].values,rtol=0,atol=1e-12)
                net=pnl[key]=x['net'];active=held[key]=x['held']
                orders=x['orders'];dec=x['reviews']
                orders.to_csv(out/(key+'_orders.csv'),index=False)
                dec.to_csv(out/(key+'_decisions.csv'),index=False)
                pd.DataFrame(np.c_[x['balances'],x['funding'],x['target']],index=idx,columns='cash btc pair nav funding target'.split()).to_parquet(out/(key+'_nav.parquet'))
                c=conc(net,idx,episodes(active),'') if name=='paper' else {}
                row=dict(period=name,cost=mode,model=k,**stat(net),fees=orders.fee.sum(),slippage=orders.slippage.sum(),
                        funding=x['funding'].sum(),fills=len(orders),reviews=len(dec),trims=int((dec.retained<1).sum()),**c)
                print(name,mode,k,round(row['cum_return_pct'],4),row['trims'],len(orders),flush=True)
                rows.append(row)
                if k in ('kd_mix','only') and mode=='standard':
                    for cut in [len(idx)//3,len(idx)//2,len(idx)-75]:
                        y=run12(idx[:cut],{t:v[:cut] for t,v in u.items()},arm,mix,mode,False)
                        for field in ['target','net','balances']:np.testing.assert_array_equal(y[field],x[field][:cut])
                        audit.append([name,k,cut])
                    if len(orders):
                        i,j=orders.iloc[0][['hour','minute']].astype(int)
                        v=dict(u);v['tape']=u['tape'].copy();v['tape'][i,j,1]*=1.00001
                        b=run12(idx,v,arm,mix,mode)['orders'].iloc[0]
                        assert b.requested==orders.iloc[0].requested and b.price!=orders.iloc[0].price
        pd.DataFrame(pnl,index=idx).to_parquet(out/'net.parquet')
        pd.DataFrame(held,index=idx).to_parquet(out/'held.parquet')
    pd.DataFrame(rows).to_csv(RES12/'metrics.csv',index=False)
    (RES12/'checks.json').write_text(json.dumps(audit))
if __name__=='__main__':main()
