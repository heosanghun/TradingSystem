"""Separate spot long and UM short cash account, no directional student inputs."""
import numpy as np,pandas as pd,math
def basis(ix,u,mode,terminal=True):
    delay,rate,slip=(1,.05,.0003) if mode=='standard' else (5,.025,.0006)
    capital=cash=1e6;pair=target=0;opened=-1
    hist=pd.Series(u['rates']).shift(1)
    past=hist.rolling(720).sum().to_numpy();short=hist.rolling(168).sum().to_numpy()
    rt=2*(.0015+2*slip);orders=[];nav=[];funds=[]
    for i,at in enumerate(ix):
        mark=u['mark'][i-1] if i else 0.;s=u['spot'][i-1] if i else 1.
        if terminal and i>=len(ix)-24:target=0
        elif i>=720 and at.hour==0:
            if target and (i-opened>=720 or short[i]<0):target=0
            elif not pair and not target and past[i]+(mark/s-1)>rt and past[i]>0:
                target=math.floor(.5*cash/s*1000);opened=i
        funding=pair*.001*u['mark_open'][i]*u['rates'][i]
        funds.append(funding);cash+=funding
        if pair!=target:
            side=1 if target>pair else -1
            for j in range(delay,60):
                sv,sq=u['tape'][i,j-1];fv,fq=u['um'][i,j-1]
                if min(sv,sq,fv,fq)<=0:continue
                sr=sq/sv;fr=fq/fv
                req=min(abs(target-pair),int(1000*min(1e4/(1.01*max(sr,fr)),rate*min(sv,fv))))
                if req<=0:break
                v,q=u['tape'][i,j];v2,q2=u['um'][i,j]
                count=min(req,int(1000*rate*min(v,v2)))
                if count<1 or min(q,q2)<=0:continue
                sp=q/v*(1+side*slip);fp=q2/v2*(1-side*slip);qty=count*.001
                if max(abs(sp/sr-1),abs(fp/fr-1))>.01:continue
                if sp*qty<10 or (side>0 and fp*qty<100):continue
                fee=qty*(.001*sp+.0005*fp)
                pair+=side*count;cash+=side*qty*(fp-mark-sp)-fee
                orders.append([at,at+pd.Timedelta(minutes=j),at+pd.Timedelta(minutes=j+1),side,qty,sp,fp,fee])
                if pair==target:break
        cash+=pair*.001*(mark-u['mark'][i])
        assert cash>=0 and pair>=0 and cash-pair*.001*(u['mark_high'][i]-u['mark'][i])>.05*pair*.001*u['mark_high'][i]
        nav.append(cash+pair*.001*u['spot'][i])
    if terminal:assert not pair
    o=pd.DataFrame(orders,columns='cutoff submit settled side qty spot perp fee'.split())
    if terminal:
        rec=capital+sum(funds)+(o.side*o.qty*(o.perp-o.spot)-o.fee).sum()
        np.testing.assert_allclose(rec,nav[-1],rtol=0,atol=1e-5)
    return np.diff(np.r_[capital,nav])/np.r_[capital,nav[:-1]],o,sum(funds)

