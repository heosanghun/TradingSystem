"""Hourly spot data, fixed close-time signal, one full hour before execution.
No account keys. No interpolation of turnover. Zero turnover prevents fills."""
from archives22 import *
import numpy as np,pandas as pd
R=H/'results'; R.mkdir(exist_ok=True)
MODES=['standard','stress']
STEPS=dict(SOL=.01,DOGE=1,DOT=.01,LTC=.001,LINK=.01,BCH=.001,TRX=1,AVAX=.01,ETH=.0001,BNB=.001,ADA=.1,XRP=.1)
PERIOD=72
def cache(a):return H.parents[1]/'data/cache'/(a.lower()+'usdt_1h_20200725_20231231.parquet')
def load_archive(a,m):
    p=H/'archives'/f'{a}USDT-1h-{m}.zip'
    rec=json.loads(p.with_suffix('.json').read_text())
    if sha(p)!=rec['sha256']:raise ValueError('invalid month '+p.name)
    d=pd.read_csv(p,header=None,usecols=[0,4,5,6,7,10])
    d.columns=['t','close','volume','end','quote_volume','taker_buy_quote_vol']
    unit='us' if m>='2025-01' else 'ms'
    assert (d.end-d.t==(3600*(10**6 if unit=='us' else 1000)-1)).all()
    d.index=pd.to_datetime(d.pop('t'),unit=unit,utc=True)
    assert (d.index.strftime('%Y-%m')==m).all() and (d.index==d.index.floor('h')).all()
    assert np.isfinite(d.values).all() and (d.close>0).all() and (d.volume>=0).all()
    return d.drop(columns='end')
def data(assets=ASSETS,window='dev'):
    dates={'dev':('2020-11-01','2024-01-01'),'new':('2023-11-01','2026-12-01'),'future':('2026-10-01','2027-12-20')}
    start,end=dates[window]
    ix=pd.date_range(start,end,tz='UTC',inclusive='left',freq='h')
    raw=[];gaps=[]
    for a in assets:
        files=[]
        if window!='future':files.append(pd.read_parquet(cache(a)))
        if window!='dev':
            assert assets==ASSETS
            files.extend(load_archive(a,m) for m in (months() if window=='new' else months('2026-10','2027-12')))
        b=pd.concat(files)
        assert b.index.is_monotonic_increasing and b.index.is_unique
        b=b.reindex(ix)
        missing=b.close.isna()
        if missing.sum()>(30 if window=="dev" else 12) or missing.iloc[0]:raise ValueError('too many missing hours '+a+' '+str(missing.sum()))
        for h in ix[missing]:gaps.append([a,h])
        raw.append(b)
    def join(k):return np.column_stack([b[k].ffill() if k=='close' else b[k].fillna(0) for b in raw])
    u={k:join(k) for k in ['close','quote_volume','volume','taker_buy_quote_vol']}
    assert np.isfinite(np.stack(list(u.values()))).all() and u['close'].min()>0
    return ix,u,gaps
def design(u):
    p=pd.DataFrame(u['close']);r=np.log(p).diff()
    q=pd.DataFrame(u['quote_volume'])
    x=[];extra=[]
    for n in [6,24,72,168,720]:
        v=r.rolling(n).std().clip(lower=.001)
        trend=np.log(p/p.shift(n))/(v*np.sqrt(n))
        x+=[trend,trend.sub(trend.median(axis=1),axis=0),np.log(v/.006)]
        extra+=[np.log(p/p.rolling(n).max())/(v*np.sqrt(n))]
    for n in [6,72]:
        flow=pd.DataFrame(u['taker_buy_quote_vol']).rolling(n).sum()/q.rolling(n).sum().replace(0,np.nan)
        x.extend([(flow.fillna(.5)-.5)*10,np.log((q.rolling(n).mean()+1)/(q.rolling(168).mean()+1))])
    extra.extend([r.rolling(24).max()/.02,r.rolling(24).min()/.02,np.log1p(q/1000000)])
    def pack(z):return np.nan_to_num(np.stack([x.to_numpy()for x in z],axis=-1),nan=0).clip(-4,4)
    return pack(x),pack(x+extra)
def trade(u,i,j,a,action,budget,mode,record=None):
    """No use of realized prices to pick the action or submission quantity.
    A buy at +2/+8, predetermined liquidation starting +50. Cash carried until end."""
    fee=.001;impact,rate=(.0003,.01) if mode=='standard' else (.0006,.005)
    step=STEPS[a];px=u['close'][:,j];vol=u['volume'][:,j];q=u['quote_volume'][:,j]
    enter=2 if action==1 else 8
    cash=budget;units=0.;fees=slip=0.;paid=0.;last=0;dust=0.
    path=np.zeros(PERIOD)
    for offset in [enter,*range(50,PERIOD+1)]:
        h=i+offset;side=1 if offset==enter else -1
        if side<0 and units<=1e-10:break
        ref=px[h-2]
        if vol[h-2]<=0:continue
        limit=min(rate*vol[h-2],9000/ref,cash/(1.09*ref) if side==1 else units)
        request=np.floor(limit/step+1e-9)*step
        if request<=0 or vol[h]<=0 or q[h]<=0:continue
        mid=q[h]/vol[h];fill=mid*(1+impact*side)
        amount=np.floor(min(request,rate*vol[h])/step+1e-9)*step
        if abs(fill/ref-1)>.08 or amount*fill<10:continue
        value=amount*fill;cost=value*fee;loss=mid*amount*impact
        cash-=value*side+cost;units+=amount*side
        fees+=cost;slip+=loss
        if side==1:paid=value
        assert cash>=-1e-6 and units>=-1e-7 and amount<=request+1e-8 and value<=10000.01
        if record is not None:record.append([a,i,h-2,h,side,request,amount,ref,mid,fill,cost,loss,cash,units])
        last=offset
        path[offset-1:]=cash+units*px[h:i+PERIOD+1]-budget
    if paid and units>1e-9:
        dust=units*px[i+PERIOD]
        if dust>=10:raise ValueError('unliquidated position '+a+' '+str(i))
        path[-1]-=dust
    assert abs(cash-budget-path[-1])<1e-6
    return path,paid,fees,slip,last,dust
def labels(ix,u,assets):
    ids=np.arange(743,len(ix)-PERIOD,24)
    y=np.zeros((len(ids),len(assets),2))
    for k,i in enumerate(ids):
        for j,a in enumerate(assets):
            for action in (1,2):
                values=[]
                for mode in MODES:
                    path,amt,_,_,_,_=trade(u,i,j,a,action,5000,mode)
                    # Signed upside and downside, adverse excursion, both after costs.
                    values.append(np.tanh((path[-1]+.08*min(0,path.min()))/175.) if amt else 0.)
                y[k,j,action-1]=np.mean(values)
    return ids,y

