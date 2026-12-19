"""Child orders chosen on the previous completed minute, execution evidence from the next."""
from base10 import *
def minute(frame,tape,w,mode,obs,policy):
    idx=frame.index
    require(idx.equals(w.index) and np.isfinite(w.values).all() and w.min()>=0 and w.max()<=1,'invalid target')
    require(mode in ('base','standard','stress'),'unknown scenario')
    lag,rate,impact=(5,.025,.0006) if mode=='stress' else (1,.05,.0003)
    cap=10000.
    n=len(w);px=frame.close.to_numpy();ts=idx.as_unit('ns').asi8//10**9
    cash=1e6;lots=0;equity=np.zeros(n);live=np.zeros(n,bool);tgt=w.to_numpy(copy=True)
    avg=peak=age=next_review=0;fraction=1.
    logs=[];partials=clips=0
    for i in range(n):
        plan=0. if i in [0,n-1] else tgt[i-1]
        mark=px[i-1] if i else px[0]
        value=cash+lots*1e-5*mark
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
                if sign>0:avg=(lots*avg+units*1e5*fill*(1+fee))/(lots+filled)
                lots+=sign*filled;left-=filled
                require(cash>=-1e-6 and lots>=0,'margin')
                logs.append([idx[i-1],pd.Timestamp(second,unit='s',tz='UTC'),sign,ref,prev,want*1e-5,v,mid,units,fill,paid,cash,lots*1e-5])
                if left*1e-5*mark<10:break
            if left*1e-5*mark>=10 and (sign<0 or cash>=10):partials+=1
        equity[i]=cash+lots*1e-5*px[i]
        live[i]=lots*1e-5*px[i]>=10
        if not live[i]:
            avg=peak=age=0;next_review=i+1;fraction=1.
        else:
            peak=max(peak,px[i]);age+=1
        if tgt[i]<=0:
            fraction=1.;next_review=i+1
        elif live[i] and policy is not None and i>=next_review and i<n-2:
            est,_=policy(np.r_[obs[i],lots*1e-5*px[i]/equity[i],np.log1p(age),np.log(px[i]/avg),np.log(px[i]/peak),tgt[i]])
            fraction=1-float(np.clip((est-.005)/.04,0,.5));next_review=i+24
        tgt[i]*=fraction
    r=equity/np.r_[1e6,equity[:-1]]-1
    log=pd.DataFrame(logs,columns='signal_open minute sign previous_price previous_volume requested traded_volume vwap qty price fee cash btc'.split())
    if len(log):
        delay=(log.minute-log.signal_open).dt.total_seconds()/60-60
        assert delay.min()>=lag and delay.max()<=59
        assert (log.requested<=rate*log.previous_volume+1e-9).all() and (log.qty<=log.requested+1e-9).all()
        assert (log.qty<=rate*log.traded_volume+1e-9).all() and (log.qty*log.price<=cap+1e-7).all()
        np.testing.assert_allclose(log.cash,1e6-(log.qty*log.price*log.sign+log.fee).cumsum(),atol=1e-6)
        np.testing.assert_allclose(log.btc,(log.qty*log.sign).cumsum(),atol=1e-8)
    costs=dict(children=len(log),fee_usdt=log.fee.sum(),impact_usdt=(log.qty*(log.price-log.vwap).abs()).sum(),
               partial_hours=partials,liquidity_clips=clips,terminal_usdt=lots*1e-5*px[-1])
    return r,episodes(live),log,costs

