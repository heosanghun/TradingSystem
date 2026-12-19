"""Read-only reconstruction of the actual Rev12 winner and scheduled overlays."""
import sys
from pathlib import Path
H=Path(__file__).resolve().parent;OUT=H/'results'
sys.path.insert(0,str(H.parent/'rev12'))
from engine12 import run12,inputs12,RES12,frozen,sha,np,pd,json
from data12 import read,scores,goal,hourly_features,get_data,base
def make_extension(start,end,exact):
    b,f,prices=get_data()
    ix=pd.date_range(start,end,freq='h',inclusive='left',tz='UTC')
    months=ix.strftime('%Y-%m').unique()
    manifest={n:v for n,v,_ in json.loads((RES12/'all_sources.json').read_text())}
    def read_file(k,m):
        p=RES12.parent/f'public/{k}-{m}.zip'
        assert sha(p)==manifest[p.name]
        return read(k,m)
    def collect(k):return pd.concat([read_file(k,m) for m in months])
    mark=collect('mark');um=collect('minute');rate=collect('rate')
    if not mark.index.equals(ix):
        for t in ix.difference(mark.index).strftime('%Y-%m-%d').unique():
            mark=pd.concat([mark,read_file('markday',t)]).sort_index()
    assert ix.equals(mark.index) and rate.index.floor('h').equals(ix[::8]) and rate.interval.eq(8).all()
    assert (rate.index-rate.index.floor('h')).total_seconds().max()<1
    rate.index=rate.index.floor('h')
    m1=pd.date_range(ix[0],periods=len(ix)*60,freq='min',tz='UTC')
    assert um.index.equals(m1)
    bars=f.loc[ix]
    if exact:
        x=[];tape=[]
        for m in months:
            p=OUT/f'{m}.npz'
            if m<'2024-08':p=H.parent/f'rev7/market/{m}.npz'
            with np.load(p) as z:
                assert int(z['missing'])==0 and len(str(z['sha']))==64
                np.testing.assert_allclose(z['close'],bars.loc[m].close,atol=1e-7,rtol=0)
                np.testing.assert_allclose(z['minute'][:,:,0].sum(1),bars.loc[m].volume,rtol=0,atol=1e-6)
                x.append(z['windows']);tape.append(z['minute'])
        tape=np.concatenate(tape)
        pred=scores(np.concatenate(x),ix)
        target=goal(prices.loc[:ix[-1]],ix,pred)
        for k in [len(ix)//2,len(ix)-240]:
            np.testing.assert_allclose(target.iloc[:k],goal(prices.loc[:ix[k-1]],ix[:k],pred.iloc[:k]))
    else:
        # Secondary test of the same overlay on a different directional baseline.
        spot=collect('spotmin')
        assert spot.index.equals(m1)
        tape=spot[['volume','quote']].values.reshape(-1,60,2)
        np.testing.assert_allclose(spot.close.values[59::60],bars.close.values,atol=1e-6,rtol=0)
        target=base(prices.loc[:ix[-1]],bars)
    features=hourly_features(pd.concat([b,f]).loc[:ix[-1]]).loc[ix].values
    u=dict(spot=bars.close.values,tape=tape,um=um[['volume','quote']].values.reshape(-1,60,2),
        rates=rate.rate.reindex(ix,fill_value=0.).values,mark=mark.close.values,mark_open=mark.open.values,
        mark_high=mark.high.values,obs=features,archived=target.values)
    assert all(np.isfinite(v).all() for v in u.values())
    return ix,u
def save(name,ix,u):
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
        z=run12(ix,u,'hard',True,mode,prior=prior,netting=True,exit_hours=24 if name in ('extra','proxy','future') else 2)
        if name=='paper':
            np.testing.assert_array_equal(pd.read_parquet(RES12/name/(mode+'_extra.parquet')).transfer_hard.values,z['net'])
        pack[mode+'_parent']=z['target']
        pack[mode+'_net']=z['net']
    np.savez_compressed(OUT/(name+'.npz'),**pack)
    print('verified base inputs',name,len(ix),flush=True)
if __name__=='__main__':
    frozen()
    for name in sys.argv[1:] or ['paper','check','nov','extra','proxy']:
        if name in ('paper','nov'):ix,u=inputs12(name)
        elif name=='check':ix,u=make_extension('2024-01-01','2024-08-01',True)
        elif name=='extra':ix,u=make_extension('2024-08-01','2025-07-01',True)
        elif name=='proxy':ix,u=make_extension('2025-07-01','2026-11-01',False)
        else:raise ValueError(name)
        save(name,ix,u)
