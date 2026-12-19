"""Funded Rev12 replay with a scheduled hold/trim controller and a shared step for label branches."""
from pathlib import Path
import json,hashlib,math
import pandas as pd,numpy as np
HERE=Path(__file__).resolve().parent
R=HERE/'results';V12=HERE.parent/'rev12';RES12=V12/'results'
def sha(f):
    with f.open('rb') as src:return hashlib.file_digest(src,'sha256').hexdigest()
def verify():
    assert sha(HERE/'plan.json')==(HERE/'plan.sha256').read_text().strip()
    for path,h in json.loads((V12/'frozen.json').read_text()).items():assert sha(V12/path)==h
def require(ok,msg):
    if not ok:raise AssertionError(msg)
def market(name):
    assert name in ('paper','nov')
    with np.load(RES12/f'{name}.npz') as z:u=dict(z)
    ix=pd.date_range('2021-10-01' if name=='paper' else '2026-11-01',periods=len(u['spot']),freq='h',tz='UTC')
    return ix,u
def spot_step(i,tape,plan,value,mark,lots,avg,cash,start_min,rate,impact,logs=None):
    cap=1e4;clips=partials=0
    delta=math.floor(plan*value/mark*1e5)-lots
    if (plan==0 or lots*1e-5*mark<10 or abs(delta*1e-5*mark/value)>=.05) and abs(delta)*1e-5*mark>=10:
        sign=1 if delta>0 else -1
        left=abs(delta)
        for j in range(start_min,60):
            prev,quote=tape[i,j-1]
            if not (prev>0 and quote>0):continue
            ref=quote/prev;limit=ref*1.01
            fee=.001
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
            if logs is not None:logs.append([i,j,'btc',sign,units,fill,0.,paid,abs(mid-fill)*units,cash,want*1e-5,prev,v])
            if left*1e-5*mark<10:break
        if left*1e-5*mark>=10 and (sign<0 or cash>=10):partials+=1
    return lots,avg,cash
def replay(idx,u,policy=None,mode='standard',terminal=True,exit_hours=2):
    netting=carry=True;exclude=frozenset()
    start=-1;stop=-1;states=[]
    px=u['spot'];tape=u['tape'];um=u['um'];tgt=u['archived'].copy();n=len(idx)
    ts=idx.as_unit('ns').asi8//10**9
    solo=False
    lag,rate,impact=(5,.025,.0006) if mode=='stress' else (1,.05,.0003)
    cap=10000.;cash=capital=1e6
    lots=pair=age=next_review=idle=clips=partials=0
    avg=peak=0.;fraction=1.
    logs=[];dec=[];funding=np.zeros(n);eq=np.empty(n);held=np.zeros(n,bool);balances=np.zeros((n,4))
    for i in range(n):
        last=terminal and i==n-1
        plan=0. if not i or last else tgt[i-1]
        mark=px[i-1] if i else px[0]
        idle=idle+1 if i and tgt[i-1]==0 else 0
        # Cash includes daily variation margin continuously marked to the last observed hour.
        prev_mark=u['mark'][i-1] if i else 0.
        value=cash+(lots*1e-5+pair*.001)*mark
        want_pair=carry and i>0 and not (terminal and i>=n-exit_hours) and (solo or idle>=168) and plan==0 and lots*1e-5*mark<10
        notional=pair*.001*mark
        desired=(pair if .30*value<=notional<=.60*value else math.floor(.45*value/mark*1000)) if want_pair else 0
        start_min=lag
        # Funding settled on inventory already held. Not part of the decision or sizing.
        funding[i]=pair*.001*u['mark_open'][i]*u['rates'][i]
        cash+=funding[i]
        if pair:
            assert cash-pair*.001*(u['mark_high'][i]-prev_mark)>.05*pair*.001*u['mark_high'][i]
        transfer=max(0,math.floor((plan*value/mark-lots*1e-5)*1000)) if netting and plan>0 else 0
        if desired!=pair:
            side=1 if desired>pair else -1
            for j in range(lag,60):
                if (i,j) in exclude:continue
                sv,sq=tape[i,j-1];fv,fq=um[i,j-1]
                if min(sv,sq,fv,fq)<=0:continue
                sr=sq/sv;fr=fq/fv
                req=min(abs(desired-pair),int(1000*min(cap/(1.01*max(sr,fr)),rate*sv,rate*fv)))
                convert=transfer>0 and side<0
                if convert:req=min(req,transfer)
                if req<=0 or (req*.001*min(sr,fr)<100 and side>0):continue
                # Simultaneous matched fills approximate leg execution. No unmatched speculative position.
                v,q=tape[i,j];v2,q2=um[i,j]
                amt=min(req,int(1000*rate*min(v,v2)))
                if amt<1 or min(q,q2)<=0:continue
                svwap=q/v;fvwap=q2/v2
                s=svwap*(1+side*impact);f=fvwap*(1-side*impact)
                if abs(s/sr-1)>.01 or abs(f/fr-1)>.01:continue
                if s*amt*.001<10 or (side>0 and f*amt*.001<100):continue
                if convert:
                    avg=(avg*lots+amt*100*mark)/(lots+amt*100)
                    transfer-=amt;lots+=amt*100
                    s=svwap=0.
                qty=.001*amt;fee=qty*(.001*s+.0005*f)
                cash+=side*qty*(f-prev_mark-s)-fee
                pair+=side*amt
                assert pair>=0 and cash>=0 and qty*max(s,f)<=cap+.00001
                logs.append([i,j,'transfer' if convert else 'paired',side,qty,s,f,fee,qty*(svwap+fvwap)*impact,cash,req*.001,min(sv,fv),min(v,v2)])
                start_min=j+1
                if pair==desired:break
        if pair:
            cash+=pair*.001*(prev_mark-u['mark'][i])
            assert cash-pair*.001*(u['mark_high'][i]-u['mark'][i])>.05*pair*.001*u['mark_high'][i]
        value=cash+(lots*1e-5+pair*.001)*mark
        if not pair:lots,avg,cash=spot_step(i,tape,plan,value,mark,lots,avg,cash,start_min,rate,impact,logs)
        eq[i]=cash+(lots*1e-5+pair*.001)*px[i]
        assert cash>=-1e-6 and eq[i]>0
        btc=lots*1e-5*px[i]>=10
        held[i]=btc or pair>0
        balances[i]=[cash,lots*1e-5,pair*.001,eq[i]]
        if not btc:
            avg=peak=age=0;fraction=1.;next_review=i+1
        else:age+=1;peak=max(peak,px[i])
        eligible=btc and not pair and tgt[i]>0
        state=[lots*1e-5*px[i]/eq[i],np.log1p(age),np.log(px[i]/avg),np.log(px[i]/peak),tgt[i]] if eligible else [0.]*5
        states.append(state)
        if not eligible:
            start=stop=-1;next_review=i+1
        elif policy is not None and i>=next_review and (i+1)%3==0:
            x=np.r_[u['obs'][i],state]
            action,v0,v6=policy(i,x)
            assert action in (0,1,2)
            start=i+(6 if action==2 else 0)
            stop=i+24 if action else i
            next_review=i+24
            dec.append([idx[i],i,action,v0,v6,state[0],tgt[i]])
        if start<=i<stop:tgt[i]*=.8
    r=eq/np.r_[capital,eq[:-1]]-1
    orders=pd.DataFrame(logs,columns='hour minute leg side qty price future fee slippage cash requested prior settled'.split())
    if len(orders):
        assert (orders.qty<=orders.requested+1e-8).all() and (orders.requested<=rate*orders.prior+1e-8).all()
        assert (orders.qty<=orders.settled*rate+1e-8).all() and (orders.minute>=lag).all()
        orders['signal_cutoff']=idx[orders.hour];orders['settled_at']=idx[orders.hour]+pd.to_timedelta(orders.minute+1,unit='min')
        assert (orders.signal_cutoff<orders.settled_at).all()
        # Independent reconstruction using signed spot cash flows and short sale proceeds.
        v=orders.side*orders.qty*(orders.future-orders.price)-orders.fee
        rec=capital+np.cumsum(funding+np.bincount(orders.hour,weights=v,minlength=n))-balances[:,2]*u['mark']
        np.testing.assert_allclose(rec,balances[:,0],rtol=0,atol=1e-4)
    reviews=pd.DataFrame(dec,columns='hour index action now_bp wait_bp weight base'.split())
    if terminal:assert pair==0 and lots*1e-5*px[-1]<10
    return dict(net=r,held=held,orders=orders,reviews=reviews,target=tgt,balances=balances,funding=funding,states=np.array(states))
