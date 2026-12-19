"""Prospective offline run only after the complete locked period and local data exist."""
from btc17 import *
from datetime import datetime,timezone
import sys
START='2026-12-20'
END='2027-12-20'
digest=sha
def build(start,end):
    import numpy as np,pandas as pd
    from data12 import read, A12, scores, goal, hourly_features
    import seconds12
    seconds12.out=R17/'forward_cache'
    seconds12.out.mkdir(exist_ok=True)
    one=seconds12.one
    ix=pd.date_range(start,end,inclusive='left',freq='h',tz='UTC')
    months=ix.strftime('%Y-%m').unique()
    history=pd.date_range(ix[0].normalize().replace(day=1)-pd.DateOffset(months=13),ix[-1],freq='MS').strftime('%Y-%m')
    def source(k,m):
        f=A12/f'{k}-{m}.zip'
        if digest(f)!=f.with_suffix('.sha256').read_text().strip():raise ValueError(str(f))
    for m in history:source('spot',m)
    spot=pd.concat([read('spot',m) for m in history])
    assert spot.index.equals(pd.date_range(spot.index[0],spot.index[-1],freq='h',tz='UTC'))
    spot=spot.loc[:ix[-1]]
    xx=[];tapes=[];ums=[];marks=[];rates=[]
    for m in months:
        for k in ('rate','second','minute','mark'):source(k,m)
        one(m)
        month=pd.date_range(m+'-01',pd.Timestamp(m+'-01')+pd.offsets.MonthBegin(),inclusive='left',tz='UTC',freq='h')
        mask=month.isin(ix)
        with np.load(seconds12.out/f'{m}.npz') as z:
            assert not int(z['missing']) and str(z['sha'])==digest(A12/f'second-{m}.zip')
            np.testing.assert_allclose(z['close'][mask],spot.close.loc[month[mask]],atol=1e-7,rtol=0)
            np.testing.assert_allclose(z['minute'][mask,:,0].sum(1),spot.volume.loc[month[mask]],atol=1e-6,rtol=0)
            xx.append(z['windows'][mask]);tapes.append(z['minute'][mask])
        u=read('minute',m);mark=read('mark',m);fund=read('rate',m)
        assert u.index.equals(pd.date_range(month[0],periods=60*len(month),freq='min',tz='UTC'))
        assert mark.index.equals(month) and fund.index.floor('h').equals(month[::8]) and fund.interval.eq(8).all()
        assert (fund.index-fund.index.floor('h')).total_seconds().max()<1
        fund.index=fund.index.floor('h')
        rates.append(fund.rate.reindex(month,fill_value=0.).values[mask])
        ums.append(u[['volume','quote']].values.reshape(-1,60,2)[mask])
        marks.append(mark.loc[month[mask]])
    q=scores(np.concatenate(xx),ix);ma=pd.concat(marks)
    w=goal(spot.close,ix,q)
    for cut in (len(ix)//2,len(ix)-24):
        np.testing.assert_allclose(w.iloc[:cut],goal(spot.close.loc[:ix[cut-1]],ix[:cut],q.iloc[:cut]))
    key=pd.read_csv(V12/'results/folds.csv').key.iloc[-1]
    return ix,dict(spot=spot.loc[ix].close.values,archived=w.values,obs=hourly_features(spot).loc[ix].values,
        mark=ma.close.values,mark_open=ma.open.values,mark_high=ma.high.values,um=np.concatenate(ums),rates=np.concatenate(rates),
        tape=np.concatenate(tapes),keys=np.repeat(key,len(ix)))

def package(name,ix,u):
    from engine12 import RES12,run12
    if name in ('extra','proxy','future'):
        # End-date rule for both directional and paired positions, fixed across all arms.
        u['archived']=u['archived'].copy()
        u['archived'][-25:]=0.
    keys=pd.read_csv(RES12/'folds.csv')
    u['keys']=keys.key.values[pd.to_datetime(keys.start,utc=True).searchsorted(ix,side='right')-1]
    prior=json.loads((RES12/'past_rate.json').read_text())
    pack={k:v for k,v in u.items() if k!='keys'}
    pack['clock']=ix.as_unit('ns').asi8
    for mode in ['standard','stress']:
        z=run12(ix,u,'hard',True,mode,terminal=(name!='interim'),prior=prior,netting=True,exit_hours=24 if name in ('extra','proxy','future') else 2)
        if name=='paper':
            np.testing.assert_array_equal(pd.read_parquet(RES12/name/(mode+'_extra.parquet')).transfer_hard.values,z['net'])
        pack[mode+'_parent']=z['target']
        pack[mode+'_net']=z['net']
    pack.pop('clock')
    return ix,pack
def live_snapshot(ix,u,mode):
    s=signal(ix,u,'future',mode,'kd',terminal=False)
    a=replay17(ix,u,None,mode,terminal=False,source=s)
    q=u.copy();q[mode+'_parent']=np.zeros(len(ix))
    f=replay17(ix,q,None,mode,sleeve='fund',terminal=False)
    return account(ix,u,a),account(ix,u,f)
def main():
    verify17()
    for path,h in json.loads((HOME17/'lock17.json').read_text()).items():
        assert sha(HOME17/path)==h,path
    now=datetime.now(timezone.utc).date().isoformat()
    if sys.argv[1:]==['--dry-run']:
        import prepare14
        ix,u=package('nov',*build('2026-11-01','2026-12-01'))
        old,ref=load_data('nov')
        assert old.equals(ix)
        for field in ref:np.testing.assert_allclose(u[field],ref[field],rtol=0,atol=1e-9)
        for mode in ('standard','stress'):
            s=signal(ix,u,'nov',mode,'kd')
            a=replay17(ix,u,None,mode,source=s)
            np.testing.assert_array_equal(a['net'],pd.read_parquet(R17/'nov'/(mode+'_net.parquet')).kd.values)
        # Replay from observations with a non-empty decision stream.
        ix,u=load_data('paper')
        for mode in ['standard','stress']:
            stop=13400
            b,_=live_snapshot(ix[:stop],{k:a[:stop] for k,a in u.items()},mode)
            np.testing.assert_array_equal(b.nav,pd.read_parquet(R17/'paper'/(mode+'_kd_ledger.parquet')).nav.values[:stop])
        print('DRY RUN VERIFIED. No prospective observations included.');return
    if sys.argv[1:2]==['--through']:
        day=pd.Timestamp(sys.argv[2],tz='UTC')
        if not START<=day.date().isoformat()<min(now,END) or day!=day.normalize():raise ValueError('Only complete prospective UTC days')
        import prepare14
        ix,u=package('interim',*build(START,(day+pd.Timedelta(days=1)).date().isoformat()))
        target=R17/'interim'/str(day.date())
        target.mkdir(parents=True,exist_ok=False)
        for mode in ['standard','stress']:
            for arm,z in zip(['kd','fund'],live_snapshot(ix,u,mode)):
                z.to_parquet(target/(mode+'_'+arm+'.parquet'))
        print('Provisional mark only',target);return
    assert not sys.argv[1:]
    if now<END:print('PENDING',START,END);return
    import prepare14
    if (R17/'future').exists():raise FileExistsError('prospective run exists')
    ix,u=package('future',*build(START,END))
    evaluate('future',(ix,u))
    for mode in ['standard','stress']:
        panel={}
        for arm in ['kd','hard','permuted','shifted','no_kd']:
            ss=None if arm=='no_kd' else signal(ix,u,'future',mode,arm,False)
            a=replay17(ix,u,None,mode,exit_hours=24,source=ss,buffer=True,reuse=True)
            account(ix,u,a).to_parquet(R17/'future'/(mode+'_both_'+arm+'.parquet'))
            panel[arm]=a['net']
        statistics(pd.DataFrame(panel,index=ix),[('kd',['hard','permuted','shifted','no_kd'])]).to_csv(R17/'future'/(mode+'_both_stats.csv'),index=False)
    print((R17/'future/verdict.json').read_text())
if __name__=='__main__':main()
