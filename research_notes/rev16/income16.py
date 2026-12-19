"""Secondary basis accounts and dependence-robust return diagnostics."""
from study16 import *
from scipy.stats import norm
def hac(y,x,lag=30):
    X=np.column_stack([np.ones(len(y)),x])
    inv=np.linalg.pinv(X.T@X)
    beta=inv@X.T@y
    a=X*(y-X@beta)[:,None]
    s=a.T@a
    for j in range(1,min(len(y),lag+1)):
        cov=a[j:].T@a[:-j]
        s+=(1-j/(lag+1))*(cov+cov.T)
    std=np.sqrt(max(0.,(inv@s@inv)[0,0]))
    return dict(daily_alpha_bp=beta[0]*1e4,low_bp=(beta[0]-1.96*std)*1e4,high_bp=(beta[0]+1.96*std)*1e4,
        p=2*norm.sf(abs(beta[0])/std) if std>1e-12 else 1.,beta_btc=beta[1],beta_direct=beta[2])
def run():
    verify16()
    out=P/'income';out.mkdir(exist_ok=True)
    sums=[];signs=[];t=[];wins=[]
    for name in ['paper','check','extra','proxy','nov']:
        ix,u=load_data(name)
        for mode in ['standard','stress']:
            b=pd.read_parquet(P/name/(mode+'_kd_ledger.parquet'))
            hedge=b.basis_net+b.funding
            nav=b.nav.shift(1,fill_value=1e6)
            direct=b.directional_net/nav
            market=pd.Series(u['spot'],index=ix).pct_change().fillna(0)
            frame=pd.DataFrame({'ledger':hedge/nav,'cash':0.},index=ix)
            q=u.copy();q[mode+'_parent']=np.zeros(len(ix))
            for arm in ['fund','fund21']:
                a=execution(ix,q,None,mode,exit_hours=24,sleeve=arm)
                assert not a['balances'][:,1].any()
                z=account(ix,u,a);frame[arm]=a['net']
                z.to_parquet(out/f'{name}_{mode}_{arm}.parquet')
                a['orders'].to_csv(out/f'{name}_{mode}_{arm}.csv',index=False)
                if name=='paper':
                    for w in windows(ix,a['net'],a['held']):wins.append(dict(cost=mode,arm=arm,**w))
            if name=='paper':
                f=pd.read_parquet(P/'alts'/(mode+'_net.parquet'))
                frame['alt']=f.kd.values;frame['unfiltered']=f.market.values
            for col in frame:
                if col=='cash':continue
                y=daily(frame[col]).values
                controls=np.column_stack([daily(market).values,daily(direct).values])
                sums.append(dict(sample=name,cost=mode,arm=col,**metric(frame[col].values),**hac(y,controls),
                             largest30=np.max(np.log1p(frame[col]).rolling(720).sum())*100))
            rows=paired_daily(frame,[(s,'cash') for s in frame if s!='cash'],30)
            for row in rows:
                if row['metric']=='cum_gap_pp':t.append(dict(sample=name,cost=mode,**row))
            frame.to_parquet(out/f'{name}_{mode}_net.parquet')
            g=pd.read_csv(P/name/'episode_gaps.csv').query('cost==@mode')
            import itertools
            for ctl in ['hard','shifted','permuted','no_kd','single']:
                v=g[ctl].values;v=v[abs(v)>1e-7]
                null=np.array(list(itertools.product([-1,1],repeat=len(v))))@v if len(v)<18 else None
                signs.append(dict(sample=name,cost=mode,control=ctl,n=len(v),wins=sum(v>0),log_gap=v.sum(),
                    without_best=v.sum()-v.max(initial=0),p=np.mean(abs(null)>=abs(v.sum())-1e-10) if null is not None else None))
        print(name,flush=True)
    for file,data in [('stats',sums),('episodes',signs),('bootstrap',t),('windows',wins)]:
        pd.DataFrame(data).to_csv(out/(file+'.csv'),index=False)
if __name__=='__main__':run()
