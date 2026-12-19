from pathlib import Path
from grid18 import H,R,D,e,src,inputs,check,digest
from attribute18 import measure,fields
import pandas as pd,numpy as np,itertools,json,sys,inspect
root=D.parent
check()
early,late,_=src.get_data()
opened=pd.concat([early.open,late.open])
records=[];diag=[];exit24=[]
for sample in ('paper','check','extra'):
    ix,u=e.load_data(sample)
    for mode in ['standard','stress']:
        ret=pd.read_parquet(R/f'{sample}_{mode}_net.parquet')
        for key in ['0000','1111','2121','1101']:
            path=R/f'{sample}_{mode}_{key}'
            o=pd.read_csv(str(path)+'_fills.csv')
            b=pd.read_parquet(str(path)+'_ledger.parquet')
            assert b.index.equals(ix)
            sign=o.side.to_numpy();units=o.qty.to_numpy()
            h=o.hour.to_numpy();j=o.minute.to_numpy()
            def sumh(w):return np.bincount(h,weights=w,minlength=len(ix))
            v,q=u['tape'][h,j].T
            vf,qf=u['um'][h,j].T
            paired=(o.leg!='btc').values;moved=(o.leg=='transfer').values
            delta=.0003 if mode=='standard' else .0006
            spot=np.where(moved,0,q/v)*(1+sign*delta)
            fut=np.divide(qf,vf,out=np.zeros(len(o)),where=paired)*(1-sign*delta)
            fee=units*(spot*.001+fut*.0005)
            for expect,got in [(spot,o.price),(fut,o.future),(fee,o.fee)]:
                np.testing.assert_allclose(expect,got,atol=1e-7,rtol=0)
            sh=np.cumsum(sumh(sign*units*paired))
            long=np.cumsum(sumh(sign*units*~moved))
            funds=np.r_[0,sh[:-1]]*u['rates']*u['mark_open']
            value=1e6+np.cumsum(sumh(sign*units*(fut-spot)-fee)+funds)+long*u['spot']-sh*u['mark']
            err=np.max(abs(value-b.nav));assert err<1e-5
            np.testing.assert_allclose(value,1e6*(1+ret[key]).cumprod(),rtol=0,atol=1e-5)
            r=ret[key];month=np.log1p(r).resample('MS').sum()
            hourly=np.log1p(r)
            mx=hourly.rolling(90*24).sum();t=mx.idxmax()
            stats=dict(sample=sample,cost=mode,tag=key,orders=len(o),nav_error=err,
             best_month=str(month.idxmax()),month_pct=100*np.expm1(month.max()),without_best_month=100*np.expm1(month.sum()-month.max()),
             best90_end=t,without_best90=100*np.expm1(hourly.sum()-mx.max()),positive_months=(month>0).sum(),months=len(month))
            records.append(stats)
        for k in ('0000','1111'):
            for year,sub in ret[k].groupby(ret.index.year):
                interval=u['spot'][ix.year==year];start=np.flatnonzero(ix.year==year)[0]
                denom=u['spot'][start-1] if start else opened.loc[ix[0]]
                diag.append(dict(sample=sample,cost=mode,tag=k,year=year,market_pct=100*(interval[-1]/denom-1),**dict(zip(fields,measure(sub)))))
        if sample=='paper':
            for tag in ['0000','1111']:
                if tag=='1111':
                    s=e.signal(ix,u,'paper',mode)
                    s['target'][-25:]=0
                    p=u
                else:
                    p=dict(u)
                    p[mode+'_parent']=pd.read_parquet(R/f'paper_{mode}_0000_ledger.parquet').target.to_numpy().copy()
                    p[mode+'_parent'][-25:]=0
                    s=None
                z=e.replay17(ix,p,None,mode,source=s,sleeve='early' if s else 'none',exit_hours=24)
                exit24.append(dict(cost=mode,tag=tag,**dict(zip(fields,measure(z['net'])))))
                if tag=='0000':
                    a=pd.read_csv(R/'independent.csv')
                    np.testing.assert_allclose(a[(a['mode']==mode)&(a.name=='P61')&(a.closure=='matched24')].cum_return_pct.iloc[0],exit24[-1]['cum_return_pct'],atol=1e-8,rtol=0)
            # Executing the original primary again checks the imported dependencies too.
            source=e.signal(ix,u,'paper',mode)
            z=e.replay17(ix,u,None,mode,source=source)
            np.testing.assert_array_equal(z['net'],ret['1111'].values)
pd.DataFrame(records).to_csv(R/'ledger_checks.csv',index=False)
pd.DataFrame(diag).to_csv(R/'years.csv',index=False)
pd.DataFrame(exit24).to_csv(R/'matched_exit.csv',index=False)
mods=set()
for mod in list(sys.modules.values()):
    path=getattr(mod,'__file__',None)
    if not path or not Path(path).is_absolute():continue
    p=Path(path).resolve()
    if p.suffix=='.py' and (p.is_relative_to(root) and not p.is_relative_to(root/'.venv') or p.is_relative_to(Path('C:/workspace/TradingSystem_rev3'))):mods.add(p)
assert not any('_gh_refs' in str(p) for p in mods)
for p in mods:
 if not p.is_relative_to(H):assert not any(t in p.read_text(encoding='utf-8-sig') for t in ['paper_alignment','calibrate_to_thesis','sharpe_report_cap']),p
pd.DataFrame([(str(p),digest(p)) for p in sorted(mods)],columns=['module','sha256']).to_csv(R/'loaded.csv',index=False)
print(len(mods),'local modules checked',sum(q['orders'] for q in records),'fills',max(q['nav_error'] for q in records))
print(pd.DataFrame(exit24).to_string(index=False))
print('VERIFY OK')
