"""Sweep real top 25 levels as an execution probe only. No simulated P&L used for selection."""
from pathlib import Path
import pandas as pd,numpy as np,json
P=Path(__file__).resolve().parent
def probe():
    rows=[]
    for file in sorted((P/'observations').glob('*.json')):
        item=json.loads(file.read_text())
        end=pd.Timestamp(item['end']);ts=pd.Timestamp(item['depthDate'])
        tr=item['trades'];tape=pd.to_datetime([v['time'] for v in tr],unit='ms',utc=True)
        q=item['depth'];bid,ask=[np.array(q[k][:25],float) for k in ['bids','asks']]
        assert bid.shape==ask.shape==(25,2) and (bid>0).all() and (ask>0).all()
        assert np.all(np.diff(bid[:,0])<0) and np.all(np.diff(ask[:,0])>0) and ask[0,0]>bid[0,0]
        mid=(bid[0,0]+ask[0,0])/2
        valid=abs((ts-end).total_seconds())<=5 and -5<=(end-tape.max()).total_seconds()<=900
        for cash in [1500,3000,5000]:
            shares=cash/mid
            for side,x in [(1,ask),(-1,bid)]:
                amt=np.minimum(x[:,1],(shares-np.r_[0,np.cumsum(x[:,1])[:-1]]).clip(min=0))
                vwap=x[:,0]@amt/amt.sum()
                rows.append([file.name,item['symbol'],ts,end,tape.max(),valid,cash,side,mid,amt.sum()/shares,vwap,side*1e4*(vwap/mid-1),len(tr),np.average([float(t['price']) for t in tr],weights=[float(t['qty']) for t in tr])])
    df=pd.DataFrame(rows,columns='source symbol exchange_http received last_trade fresh notional side mid fraction vwap impact_bp trades tape_vwap'.split())
    df.to_csv(P/'results/quotes.csv',index=False)
    print(df[df.fresh].groupby('notional').impact_bp.agg(['size','median','max']))
    print('partial',sum(df.fraction<.999999),'stale',sum(~df.fresh))
if __name__=='__main__':probe()

