"""Offline prospective replay. No partial-period decision and no orders."""
from pathlib import Path
from datetime import datetime,timezone
import sys,json,hashlib
D=Path(__file__).resolve().parent
START='2026-12-20'
END='2027-12-20'
def digest(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def verify_lock():
    for f,h in json.loads((D/'frozen.json').read_text()).items():
        if digest(D/f)!=h:raise ValueError(f'changed: {f}')
def build(start,end):
    import numpy as np,pandas as pd
    from data12 import read, A12, scores, goal, hourly_features
    from seconds12 import one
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
        with np.load(D/f'results/{m}.npz') as z:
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
    key=pd.read_csv(D/'results/folds.csv').key.iloc[-1]
    return ix,dict(spot=spot.loc[ix].close.values,archived=w.values,obs=hourly_features(spot).loc[ix].values,
        mark=ma.close.values,mark_open=ma.open.values,mark_high=ma.high.values,um=np.concatenate(ums),rates=np.concatenate(rates),
        tape=np.concatenate(tapes),keys=np.repeat(key,len(ix)))
def main():
    verify_lock()
    dry=sys.argv[1:]==['--replay-nov']
    if not dry and datetime.now(timezone.utc).date().isoformat()<END:
        print('PENDING: full prospective period not yet available',START,END);return
    import pandas as pd,numpy as np
    from engine12 import run12,RES12,frozen
    from inference11 import paired_daily,episodes,concentration
    frozen()
    ix,u=build(*(('2026-11-01','2026-12-01') if dry else (START,END)))
    tests=[];metrics=[];windows=[]
    from engine12 import stat
    for mode in ('standard','stress'):
        pnl={}
        for arm in ('archive','only','kd','hard','permuted','shifted','archive_mix'):
            x=run12(ix,u,'archive' if arm=='archive_mix' else arm,arm!='archive',mode)
            pnl[arm]=x['net']
            if dry:
                tag=arm if arm in ['only','archive','archive_mix'] else arm+'_mix'
                saved=pd.read_parquet(RES12/'nov/net.parquet')[mode+'_'+tag]
                np.testing.assert_array_equal(saved.values,x['net'])
            else:
                metrics.append(dict(cost=mode,arm=arm,**stat(x['net'])))
                for first in pd.date_range(ix[0],ix[-1],freq='MS'):
                    end=first+pd.DateOffset(months=7)
                    if end>ix[-1]+pd.Timedelta(hours=1):break
                    sel=(ix>=first)&(ix<end)
                    windows.append(dict(cost=mode,arm=arm,first=str(first),**concentration(x['net'][sel],ix[sel],episodes(x['held'][sel]),'')))
        if not dry:
            panel=pd.DataFrame(pnl,index=ix)
            panel.to_parquet(RES12/(mode+'_forward.parquet'))
            for t in paired_daily(panel,[('kd',b) for b in ['hard','permuted','shifted']],30):tests.append(dict(cost=mode,**t))
    if dry:print('November historical input-to-PnL check passed. Not prospective evidence.')
    else:
        for p,t in [('metrics',metrics),('windows',windows),('paired',tests)]:
            pd.DataFrame(t).to_csv(RES12/('forward_'+p+'.csv'),index=False)
if __name__=='__main__':main()
