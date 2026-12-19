"""Sensitivity only. Suppress spot fills in four known shallow minutes for every strategy."""
from study15 import *
import cash15
def limited(i,tape,plan,value,mark,lots,avg,cash,start_min,rate,impact,logs=None,band=.05,requests=None):
    cap=1e4;clips=partials=0
    delta=math.floor(plan*value/mark*1e5)-lots
    if (plan==0 or lots*1e-5*mark<10 or abs(delta*1e-5*mark/value)>=band) and abs(delta)*1e-5*mark>=10:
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
            if requests is not None:requests.append([i,j,sign,want*1e-5,ref,prev])
            if (i,j) in exclude:continue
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

def run():
    global exclude
    check()
    ix,u=load_data('paper')
    df=pd.read_csv(OUT/'depth_alignment.csv')
    stamps=pd.to_datetime(df.loc[df.sweep_bp.isna(),'at'],utc=True)
    exclude={(ix.get_loc(t.floor('h')),t.minute) for t in stamps}
    assert len(exclude)==4
    cash15.spot_step=limited
    rows=[]
    for mode in ['standard','stress']:
        for label in ['parent','early','hard','kd','permuted','shifted']:
            policy=None if label in ['parent','early'] else policy15(ix,u,label,False)
            z=simulate(ix,u,policy,mode,sleeve='base' if label=='parent' else 'early')
            assert not any((q.hour,q.minute) in exclude for q in z['orders'].query('leg=="btc"').itertuples())
            rows.append(dict(cost=mode,arm=label,**report(z)))
    pd.DataFrame(rows).to_csv(OUT/'skip_thin_minutes.csv',index=False)
if __name__=='__main__':run()
