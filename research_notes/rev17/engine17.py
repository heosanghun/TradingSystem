from pathlib import Path
import sys
HOME17=Path(__file__).resolve().parent
V16=HOME17.parent/'rev16'
R17=HOME17/'results';R17.mkdir(exist_ok=True)
sys.path.insert(0,str(V16))
from study16 import *
def verify17():
    verify16()
    assert sha(HOME17/'protocol.json')==(HOME17/'protocol.sha256').read_text().strip()
    for file,h in json.loads((V16/'lock16.json').read_text()).items():assert sha(V16/file)==h,file
def signal(ix,u,name,mode,arm='kd',conditional=True,terminal=True):
    raw=policy15(ix,u,arm,False)
    def choose(i,x):
        z=raw(i,x)
        z['original']=a=z['student']
        z['extra_bp']=2.*min(x[-5],x[-1])*SIZE[a]
        if conditional and a and z['gain_bp']<=z['extra_bp']:z['student']=0
        return z
    return simulate(ix,u,choose,mode,sleeve='base',exit_hours=last_hours(name),terminal=terminal)
def replay17(idx,u,policy=None,mode='standard',terminal=True,exit_hours=2,gate=True,fixed=False,sleeve="early",source=None,boost=True,weight=.75,dynamic=True,buffer=False,reuse=False,blocked=frozenset()):
    netting=carry=True;exclude=blocked
    start=-1;stop=-1;states=[];rho=0.;orders_sent=[];events=[];active=None;band=.05;cap_weight=1.
    parent=np.cumprod(1+u[mode+"_net"])
    px=u['spot'];tape=u['tape'];um=u['um'];tgt=u[mode+'_parent'].copy();n=len(idx)
    if source is not None:
        assert policy is None
        tgt=source['target'].copy()
        bands={int(row.due):row.band for row in source['reviews'].itertuples() if row.activated}
    ts=idx.as_unit('ns').asi8//10**9
    solo=False
    lag,rate,impact=(5,.025,.0006) if mode=='stress' else (1,.05,.0003)
    cap=10000.;cash=capital=1e6
    lots=pair=age=next_review=idle=clips=partials=0
    avg=peak=0.;fraction=1.
    logs=[];dec=[];funding=np.zeros(n);eq=np.empty(n);held=np.zeros(n,bool);balances=np.zeros((n,4))
    rate30=pd.Series(u['rates']).shift(1).rolling(720).sum().fillna(0).to_numpy()
    roundtrip=2*(.001+.0005+2*impact)
    assert sleeve in ('early','base','cycle','none','only','fund','fund21','cycle28')
    shock=pd.Series(px).pct_change().abs().shift().rolling(24,min_periods=1).max().fillna(0.).to_numpy()
    sizing=np.zeros((n,3))
    for i in range(n):
        last=terminal and i==n-1
        if source is not None:band=bands.get(i-1,.05)
        plan=0. if not i or last else tgt[i-1]
        mark=px[i-1] if i else px[0]
        idle=idle+1 if i and tgt[i-1]==0 else 0
        # Cash includes daily variation margin continuously marked to the last observed hour.
        prev_mark=u['mark'][i-1] if i else 0.
        value=cash+(lots*1e-5+pair*.001)*mark
        use=idle>=168
        if sleeve=='early':use=use or (idle>=24 and (pair>0 or rate30[i]>roundtrip))
        if sleeve=='cycle':use=idle>=24 and (idle-24)%432<240 and (pair>0 or rate30[i]>3*roundtrip)
        if sleeve=='none':use=False
        if sleeve=='fund':use=rate30[i]>(0 if pair else roundtrip)
        if sleeve=='fund21':use=(i%720)<504 and (pair>0 or rate30[i]>roundtrip*30/21)
        if sleeve=='cycle28':use=i>=720 and (i-720)%864<672
        if sleeve=='only':use=24<=idle<168 and (pair>0 or rate30[i]>roundtrip)
        recycle=reuse and plan==0 and i>0 and (pair>0 or (rate30[i]>roundtrip and lots*1e-5*mark>=10 and lots*1e-5*mark<.85*value))
        want_pair=carry and i>0 and not (terminal and i>=n-exit_hours) and (use or recycle) and plan==0 and (lots*1e-5*mark<10 or recycle)
        notional=pair*.001*mark
        lo,mid,hi=(weight-.10,weight,min(.85,weight+.10)) if boost else (.30,.45,.60)
        if dynamic:
            warning=shock[i]>.05 or (i>0 and abs(prev_mark/mark-1)>.01)
            mid=.60 if warning else (.80 if rate30[i]>roundtrip else .75)
            lo,hi=mid-.10,min(.875,mid+.10)
        if buffer:
            mid=.80 if rate30[i]>roundtrip else .75
            lo,hi=.60,.875
            if i and (abs(prev_mark/mark-1)>.01 or (pair and cash<.12*value)):
                mid=.60;lo=.50;hi=.70
        sizing[i]=[rate30[i],mid,hi]
        desired=(pair if lo*value<=notional<=hi*value else math.floor(mid*value/mark*1000)) if want_pair else 0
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
                to_hedge=recycle and side>0 and lots>=100
                if to_hedge:req=min(req,lots//100)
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
                if to_hedge:
                    lots-=amt*100
                    s=svwap=0.
                    convert=True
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
        if not pair or (recycle and lots>0):lots,avg,cash=spot_step(i,tape,plan,value,mark,lots,avg,cash,start_min,rate,impact,logs,band,orders_sent)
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
        band=.05
        if not eligible:
            if active is not None and not active['activated']:active['status']='cancelled_exit'
            start=stop=-1;next_review=i+1;active=None
        elif policy is not None and i>=next_review and (i+1)%3==0:
            x=np.r_[u['obs'][i],state]
            option=policy(i,x)
            j0=max(-1,i-720)
            relative=(eq[i]/capital/parent[i])/(eq[j0]/capital/parent[j0] if j0>=0 else 1.)-1
            action=option['student'];reason='hold' if not action else 'scheduled'
            if option.get('missing'):action=0;reason='cold'
            elif option.get('ambiguous'):action=0;reason='ambiguous'
            elif gate and relative<-.005:action=0;reason='relative_stop'
            start=i+DELAY[action];stop=i+24 if action else i
            rho=SIZE[action];next_review=i+24
            event=dict(decision=str(idx[i]+pd.Timedelta(hours=1)),i=i,**option,accepted=action,due=start,
                       trailing=relative,activated=False,sent=False,sold=False,status=reason,
                       weight=state[0],base=tgt[i],before=np.nan,target=np.nan,band=np.nan,filled_qty=0.,first_submit='',first_fill='')
            events.append(event)
            active=event if action else None
        if start<=i<stop:
            if i==start:
                cap_weight=min(state[0],tgt[i])*(1-rho)
                band=.05 if fixed else threshold(state[0],cap_weight)
                active.update(activated=True,before=state[0],target=cap_weight,band=band)
            tgt[i]=min(cap_weight,tgt[i]*(1-rho))
        elif i==stop:active=None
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
    reviews=pd.DataFrame(events)
    sent=pd.DataFrame(orders_sent,columns='hour minute side requested reference prior'.split())
    if len(sent):
        sent['submitted_at']=idx[sent.hour]+pd.to_timedelta(sent.minute,unit='min')
        assert not sent.duplicated(['hour','minute']).any()
        assert (sent.requested<=sent.prior*rate+1e-9).all()
        assert (sent.submitted_at>idx[sent.hour]).all()
    if len(reviews):
        for event in events:
            i=event['due']
            sells=sent[(sent.hour==i+1)&(sent.side<0)]
            fills=orders[(orders.hour==i+1)&(orders.leg=='btc')&(orders.side<0)]
            if not event['activated']:continue
            event.update(sent=len(sells)>0,sold=len(fills)>0,filled_qty=fills.qty.sum(),
                         first_submit=str(sells.iloc[0].submitted_at) if len(sells) else '',
                         first_fill=str(fills.iloc[0].settled_at) if len(fills) else '')
            if not event['sold']:event['status']='unfilled' if event['sent'] else 'blocked'
            else:event['status']='executed'
        reviews=pd.DataFrame(events)
    if terminal:assert pair==0 and lots*1e-5*px[-1]<10
    return dict(sizing=sizing,net=r,requests=sent,held=held,orders=orders,reviews=reviews,target=tgt,balances=balances,funding=funding,states=np.array(states))


