"""Funded multi-asset replay. No end-of-bar data are used to size an order for that bar."""
from train11 import *
from functools import lru_cache
@lru_cache(maxsize=None)
def predict_for(arm,key):
    return load_policy(arm,key)
def dataset(name):
    sub=R11/name
    f=pd.read_parquet(sub/'frame.parquet')
    with np.load(sub/'tape.npz') as a:inputs={k:a[k] for k in a.files}
    rows=pd.read_csv(R11/'folds.csv')
    start=pd.to_datetime(rows.start,utc=True)
    key=rows.key.to_numpy()[start.searchsorted(f.index,side='right')-1]
    inputs['keys']=key
    return f,inputs
def run(f,u,arm,overlay,mode='standard',budget=50000.,sig=None):
    idx=f.index;n=len(f);px=f.close.to_numpy();ts=idx.as_unit('ns').asi8//10**9
    tape=u['tape'];obs=u['obs'];keys=u['keys']
    tick=np.array([.0001,.001,.1,.1])
    tgt=u['archived' if arm=='archive' else 'raw'][:n].copy()
    assert np.isfinite(tgt).all() and tgt.min()>=0 and tgt.max()<=1
    if arm=='only':tgt[:]=0.
    cap=10000.
    lag,rate,impact,alt_imp=(5,.025,.0006,.002) if mode=='stress' else (1,.05,.0003,.001)
    cash=capital=200000. if arm=='only' else 1e6
    equity=np.empty(n);live=np.zeros(n,bool);btc_live=np.zeros(n,bool)
    logs=[];reviews=[];partials=clips=lots=age=next_review=0
    units_alt=np.zeros(4);avg=peak=alt_value=0.;fraction=1.
    sig=u['signals'] if sig is None else sig
    for i in range(n):
        plan=0. if i in (0,n-1) else tgt[i-1]
        mark=px[i-1] if i else px[0]
        value=cash+lots*1e-5*mark+alt_value
        delta=math.floor(plan*value/mark*1e5)-lots
        if (plan==0 or lots*1e-5*mark<10 or abs(delta*1e-5*mark/value)>=.05) and abs(delta)*1e-5*mark>=10:
            sign=1 if delta>0 else -1
            left=abs(delta)
            for j in range(lag,60):
                prev,quote=tape[i,j-1]
                if not (prev>0 and quote>0):continue
                ref=quote/prev;limit=ref*1.01
                second=int(ts[i]+60*j);fee=fee_at(second,mode)
                funds=cash/(limit*(1+fee)) if sign==1 else lots*1e-5
                want=min(left,math.floor(min(cap/limit,prev*rate,funds)*1e5))
                if want*1e-5*ref<10:continue
                # Commitment precedes observation of this minute's price and quantity.
                v,q=tape[i,j]
                if not (v>0 and q>0):continue
                mid=q/v;fill=mid*(1+impact*sign)
                if fill>limit or fill<ref*.99:continue
                filled=min(want,math.floor(v*rate*1e5))
                units=filled*1e-5
                if units*fill<10:continue
                if filled<want:clips+=1
                paid=units*fill*fee
                cash-=units*fill*sign+paid
                if sign>0:avg=(avg*lots+filled*fill*(1+fee))/(lots+filled)
                lots+=sign*filled;left-=filled
                require(cash>=-1e-6 and lots>=0,'margin')
                logs.append([i,j,0,sign,units,fill,paid,abs(mid-fill)*units,cash,want*1e-5,prev,v])
                if left*1e-5*mark<10:break
            if left*1e-5*mark>=10 and (sign<0 or cash>=10):partials+=1
        if overlay:
            if i%24==23 and i>=24:
                day=i//24;prior=u['dc'][day-1];current=u['dc'][day]
                desired=np.zeros(4) if i==n-1 else 4*sig[day-1]*budget
                delta=desired/prior-units_alt
                delta[(desired>0)&(abs(delta)*prior<.2*budget)]=0.
                for k in np.argsort(delta):
                    if not delta[k]:continue
                    side=int(np.sign(delta[k]))
                    wanted=min(abs(delta[k]),.001*u['q'][day-1,k]/prior[k])
                    num=math.floor(wanted/tick[k]+1e-9)
                    price=current[k]*(1+side*alt_imp)
                    limit=cash/(price*1.001) if side>0 else units_alt[k]
                    amount=tick[k]*min(num,math.floor(min(limit,.001*u['q'][day,k]/price)/tick[k]+1e-9))
                    if amount*price<10:continue
                    cost=amount*price*.001
                    cash-=side*amount*price+cost;units_alt[k]+=side*amount
                    assert cash>=-1e-6 and units_alt[k]>=-1e-8
                    logs.append([i,60,k+1,side,amount,price,cost,abs(price-current[k])*amount,cash,num*tick[k],u['q'][day-1,k],u['q'][day,k]])
            alt_value=units_alt@u['alt'][i]
        equity[i]=cash+lots*1e-5*px[i]+alt_value
        held=lots*1e-5*px[i]>=10
        btc_live[i]=held;live[i]=held or alt_value>=10
        if not held:
            avg=peak=age=0;fraction=1.;next_review=i+1
        else:
            age+=1;peak=max(peak,px[i])
        if tgt[i]<=0:
            fraction=1.;next_review=i+1
        elif held and arm in ARMS and keys[i]!='off' and i>=next_review and i<n-2:
            x=np.r_[obs[i],lots*1e-5*px[i]/equity[i],np.log1p(age),np.log(px[i]/avg),np.log(px[i]/peak),tgt[i]]
            est,risk=predict_for(arm,keys[i])(x)
            fraction=1-float(np.clip((est-.005)/.04,0,.5));next_review=i+24
            reviews.append([idx[i],keys[i],x[-5],est,risk,fraction])
        tgt[i]*=fraction
    assert equity.min()>0
    r=equity/np.r_[capital,equity[:-1]]-1.
    log=pd.DataFrame(logs,columns='hour_index minute instrument side qty price fee impact cash requested previous_activity settled_activity'.split())
    if len(log):
        np.testing.assert_allclose(log.cash,capital-(log.side*log.qty*log.price+log.fee).cumsum(),rtol=0,atol=1e-5)
        assert (log.qty<=log.requested+1e-8).all()
        btc=log[log.instrument==0];other=log[log.instrument!=0]
        assert btc.minute.between(lag,59).all() and (btc.requested<=rate*btc.previous_activity+1e-9).all()
        assert (btc.qty<=rate*btc.settled_activity+1e-9).all() and (btc.qty*btc.price<=cap+1e-6).all()
        assert (other.qty*other.price<=.001*other.settled_activity+1e-6).all()
        log['settlement_utc']=idx[log.hour_index]+pd.to_timedelta(np.minimum(60,log.minute+1),unit='min')
        log['signal_close_utc']=idx[log.hour_index]-pd.to_timedelta(np.where(log.instrument==0,0,23),unit='h')
        assert (log.signal_close_utc<log.settlement_utc).all()
    dec=pd.DataFrame(reviews,columns='time key weight estimated_loss risk retain'.split())
    return dict(r=r,active=live,btc=btc_live,ledger=log,dec=dec,target=tgt,
       costs=dict(fees=log.fee.sum(),impact=log.impact.sum(),fills=len(log),partial_hours=partials,
        residual=lots*1e-5*px[-1]+alt_value,reviews=len(dec),trims=(dec.retain<1).sum()))
