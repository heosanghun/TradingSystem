"""Independent time-stamped depth execution study. Complete hours only. Each phase append-only."""
from policy23 import *
import datetime as dt,hashlib
S=P/'paper';S.mkdir(exist_ok=True)
def plan(now,trial):
    hour=now.floor('h')
    begin=pd.Timestamp('2026-12-20',tz='UTC')
    if not trial and (hour.hour!=1 or now.minute>45 or hour<begin or hour>=begin+pd.Timedelta(days=363)):raise ValueError('not a scheduled observation')
    day=(hour-begin).days
    phase=0 if trial else day%3
    name='trial' if trial else str(day//3)
    dest=S/(name+'_'+str(phase)+'.json')
    if dest.exists():raise ValueError('already recorded')
    path=S/(name+'_plan.json')
    if not path.exists() and phase==0:
        folder=P/'shadow_inputs'/str(int(hour.timestamp()))
        ix=pd.date_range(end=hour,periods=1001,freq='h')[:-1]
        vals=[]
        for a in NEW:
            d=pd.DataFrame(json.loads((folder/(a+'.json')).read_text()))
            assert pd.DatetimeIndex(pd.to_datetime(d[0],unit='ms',utc=True)).as_unit('ns').equals(ix.as_unit('ns'))
            assert (d[6]-d[0]==3599999).all()
            vals.append(d[[4,5,7,10]].to_numpy(float))
        u={k:np.stack([v[:,j] for v in vals],axis=1)for j,k in enumerate(['close','volume','quote_volume','taker_buy_quote_vol'])}
        # Only time through yesterday 23:59:59 UTC is available to the signal.
        obs=signals(ix,u,np.array([998]))
        rec={}
        for arm in ['kd','direct']:
            a,s=policy(obs,arm,json.loads((P/'policy.json').read_text()))
            rec[arm]=[dict(asset=NEW[j],delay=int(a[0,j]),budget=float(np.clip(175/max(obs[2][0,j],.02),1500,5000)),net_bp=float(s[0,j]))for j in np.flatnonzero(a[0])]
        with path.open('x') as f:json.dump(dict(asof=str(hour-pd.Timedelta(hours=1)),created=str(pd.Timestamp.now('UTC')),orders=rec),f)
    if not path.exists():raise ValueError('missed signal, no backfill')
    return phase,dest,json.loads(path.read_text())
def settle(now,trial):
    phase,dest,item=plan(now,trial)
    prev=dest.with_name(dest.stem[:-1]+str(phase-1)+'.json')
    if phase and not prev.exists():raise ValueError('missed observation')
    book={'kd':{},'direct':{}} if not phase else json.loads(prev.read_text())['positions']
    fills=[];info=[]
    for a in NEW:
        file=max((P/'observations').glob(a+'_*.json'))
        d=json.loads(file.read_text())
        assert pd.Timestamp(d['start'])>pd.Timestamp(item['created'])
        assert 0<=(now-pd.Timestamp(d['end'])).total_seconds()<=300
        assert abs((pd.Timestamp(d['end'])-pd.Timestamp(d['depthDate'])).total_seconds())<=5
        assert -5<=(now-pd.to_datetime(d['trades'][-1]['time'],unit='ms',utc=True)).total_seconds()<=900
        info.append([file.name,hashlib.sha256(file.read_bytes()).hexdigest()])
        for arm,requests in item['orders'].items():
            for req in requests:
                if a!=req['asset'] or phase not in [req['delay']-1,2]:continue
                side=-1 if phase==2 else 1
                x=np.array(d['depth']['asks' if side==1 else 'bids'][:25],float)
                assert len(x)==25 and np.all(x>0) and np.all(side*np.diff(x[:,0])>0)
                unit=STEPS[a]
                if side==1:
                    target=req['budget']/1.001
                    avail=np.minimum(x[:,0]*x[:,1],(target-np.r_[0,np.cumsum(x[:,0]*x[:,1])[:-1]]).clip(min=0))
                    qty=np.floor((avail/x[:,0]).sum()/unit+1e-9)*unit
                else:qty=book[arm].get(a,0.)
                if qty==0:continue
                amt=np.minimum(x[:,1],(qty-np.r_[0,x[:,1].cumsum()[:-1]]).clip(min=0))
                filled=np.floor(amt.sum()/unit+1e-8)*unit
                amt=np.minimum(x[:,1],(filled-np.r_[0,x[:,1].cumsum()[:-1]]).clip(min=0))
                cost=x[:,0]@amt
                if cost<10:continue
                book[arm][a]=book[arm].get(a,0.)+side*filled
                fills.append([arm,a,side,filled,cost,cost*.001,-side*cost-.001*cost])
    with dest.open('x') as f:json.dump(dict(recorded=str(now),sources=info,positions=book,fills=fills,partial=phase==2 and any(v>1e-8 for h in book.values() for v in h.values())),f,indent=2)
    print(dest.name,'observed',len(info),'simulated fills',len(fills))
if __name__=='__main__':
    import sys
    trial='trial' in sys.argv
    if not trial:
        from freeze23 import verify
        verify()
    now=pd.Timestamp.now('UTC')
    if 'settle' in sys.argv:settle(now,trial)
    else:print(plan(now,trial)[1])

