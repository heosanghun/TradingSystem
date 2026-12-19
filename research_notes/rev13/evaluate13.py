import sys
from train13 import *
from checkdata13 import extension
sys.path.insert(0,str(V12.parent/'rev11'))
from inference11 import daily,episodes,paired_daily,concentration
def metrics(r):
    r=np.asarray(r)
    eq=np.r_[1.,np.cumprod(1+r)]
    sd=r.std(ddof=1);dn=np.sqrt(np.mean(np.minimum(0.,r)**2))
    return dict(cum_return_pct=(eq[-1]-1)*100,cagr_pct=(eq[-1]**(8760/len(r))-1)*100,
        sharpe=r.mean()*np.sqrt(8760)/sd if sd>1e-12 else 0.,
        sortino=r.mean()*np.sqrt(8760)/dn if dn>1e-12 else 0.,
        mdd_pct=100*(eq/np.maximum.accumulate(eq)-1).min())
def main():
    verify()
    rows=[];tests=[];audit=[];windows=[];states=[]
    for period in ('paper','check','nov'):
        ix,u=extension() if period=='check' else market(period)
        out=R/period;out.mkdir(exist_ok=True)
        for mode in ('standard','stress'):
            panel={};live={}
            if period=='paper':
                old=pd.read_parquet(RES12/period/(mode+'_extra.parquet'))
                assert old.index.equals(ix)
                for k in ['transfer_hard','transfer_kd']:panel['rev12_'+k[9:]]=old[k].values
            for arm in ['base',*ARMS,'now_only']:
                policy=None if arm=='base' else controller(ix,'kd' if arm=='now_only' else arm,arm=='now_only')
                a=replay(ix,u,policy,mode)
                if arm=='base':
                    if period=='paper':np.testing.assert_array_equal(a['net'],old.transfer_archive.values)
                    btc=pd.Series(a['balances'][:,1]*u['spot']>=10,index=ix).resample('D').max()
                    parent=daily(pd.Series(a['net'],index=ix))
                    benchmark=a
                orders=a['orders'];dec=a['reviews']
                key=mode+'_'+arm
                dec.to_csv(out/(key+'_decisions.csv'),index=False)
                orders.to_csv(out/(key+'_orders.csv'),index=False)
                panel[arm]=a['net'];live[arm]=a['held']
                pd.DataFrame(np.c_[a['balances'],a['target'],a['funding']],index=ix,columns='cash btc pair nav target funding'.split()).to_parquet(out/(key+'_nav.parquet'))
                series=daily(pd.Series(a['net'],index=ix))
                up=btc&(parent>0);down=btc&(parent<0)
                def ratio(sel):
                    return 100*series[sel].sum()/parent[sel].sum() if sel.any() else np.nan
                counts=dec.action.value_counts()
                spent=orders.fee.sum()+orders.slippage.sum()
                row=dict(period=period,cost=mode,arm=arm,**metrics(a['net']),fees=orders.fee.sum(),impact=orders.slippage.sum(),total_cost=spent,
                     reviews=len(dec),hold=counts.get(0,0),immediate=counts.get(1,0),wait=counts.get(2,0),target_changes=int((np.abs(a['target']-u['archived'])>1e-10).sum()),
                     up_days=int(up.sum()),down_days=int(down.sum()),up_capture=ratio(up),loss_capture=ratio(down))
                rows.append(row)
                print(period,mode,arm,round(row['cum_return_pct'],4),row['immediate'],row['wait'],flush=True)
                if period=='paper' and arm in ('base','kd','hard'):
                    for t in pd.date_range(ix[0],periods=21,freq='MS'):
                        mask=(ix>=t)&(ix<t+pd.DateOffset(months=7))
                        windows.append(dict(cost=mode,arm=arm,start=t,**concentration(a['net'][mask],ix[mask],episodes(a['held'][mask]),'')))
                if arm in ('kd','hard') and mode=='standard':
                    for cut in (len(ix)//3,len(ix)//2,len(ix)-96):
                        b=replay(ix[:cut],{k:v[:cut] for k,v in u.items()},policy,mode,False)
                        for field in ('net','target','balances'):np.testing.assert_array_equal(b[field],a[field][:cut])
                        audit.append([period,arm,cut])
            frame=pd.DataFrame(panel,index=ix)
            frame.to_parquet(out/(mode+'_net.parquet'))
            if period=='nov':continue
            for block in [7,30,60]:
                for family,pairs in [('primary',[('kd',k) for k in ('hard','permuted','shifted')]),('timing',[('kd','now_only')])]:
                    for row in paired_daily(frame,pairs,block):
                        tests.append(dict(period=period,cost=mode,family=family,**row))
            if period=='paper':
                for k in ['rev12_kd','rev12_hard']:
                    series=daily(frame[k])

                    h=pd.read_csv(RES12/'extra.csv')
                    z=h[(h.period=='paper')&(h.cost==mode)&(h.model==k.replace('rev12_','transfer_'))].iloc[0]
                    rows.append(dict(period=period,cost=mode,arm=k,**metrics(frame[k]),up_capture=ratio(up),loss_capture=ratio(down),total_cost=z.fees+z.slippage))
    W=pd.DataFrame(windows);T=pd.DataFrame(tests);V=pd.DataFrame(rows)
    for f,t in [('metrics',V),('tests',T),('windows',W)]:t.to_csv(R/(f+'.csv'),index=False)
    (R/'cuts.json').write_text(json.dumps(audit))
    P=T.query("period=='paper' and family=='primary' and block==30")
    s=P[P.cost=='standard']
    assert len(s)==6
    passed=bool((s.low>0).all() and (s.holm<.05).all() and (P.gap>0).all())
    gaps=[]
    for mode in ['standard','stress']:
        m=V[(V.cost==mode)&(V.period=='paper')].set_index('arm')
        cols='cum_return_pct cagr_pct sharpe sortino mdd_pct'.split()
        gaps.append((m.loc['kd',cols]-m.loc['rev12_hard',cols]).to_dict())
    verdict=dict(kd_superiority=passed,maintain=bool(all(min(g.values())>=0 for g in gaps)),gaps=gaps,prospective=False,live=False)
    (R/'verdict.json').write_text(json.dumps(verdict,indent=2))
if __name__=='__main__':main()
