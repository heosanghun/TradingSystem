"""Prospective offline run only after the complete locked period and local data exist."""
from engine14 import *
from datetime import datetime,timezone
import sys
START='2026-12-20'
END='2027-12-20'
digest=sha
def build(start,end):
    import numpy as np,pandas as pd
    from data12 import read, A12, scores, goal, hourly_features
    import seconds12
    seconds12.out=R/'forward_cache'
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

def main():
    verify()
    for filename in ('lock.json','forward_lock.json'):
        for f,h in json.loads((D/filename).read_text()).items():assert sha(D/f)==h,f
    dry=sys.argv[1:]==['--dry-run']
    if not dry and datetime.now(timezone.utc).date().isoformat()<END:
        print('PENDING: no complete prospective sample yet',START,END);return
    import prepare14
    ix,u=build(*(('2026-11-01','2026-12-01') if dry else (START,END)))
    if dry:
        old,ref=load_data('nov')
        assert old.equals(ix)
        for field in ['spot','archived','obs','um','tape','mark','mark_open','mark_high','rates']:
            np.testing.assert_allclose(u[field],ref[field],rtol=0,atol=1e-9)
        from models14 import predictor
        for mode in ['standard','stress']:
            u[mode+'_parent']=ref[mode+'_parent']
            u[mode+'_net']=ref[mode+'_net']
            a=replay(ix,u,predictor(ix,u,'kd'),mode)
            np.testing.assert_array_equal(a['net'],pd.read_parquet(R/'nov'/(mode+'_net.parquet')).kd.values)
        print('verified historical pipeline; no prospective evidence');return
    if (R/'future/verdict.json').exists():raise FileExistsError('Prospective verdict already exists.')
    prepare14.save('future',ix,u)
    from evaluate14 import evaluate
    evaluate('future')
    print((R/'future/verdict.json').read_text())
if __name__=='__main__':main()
