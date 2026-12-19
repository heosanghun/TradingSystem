"""Independent audit with physical L2 snapshots by local receipt time and public prints."""
import pandas as pd,numpy as np,gzip
from pathlib import Path
D=Path(__file__).resolve().parent;R=D/'results';root=D.parents[1]/'TradingSystem_v2/data/l2'
prior=pd.read_csv(D.parent/'rev7/depth.csv').query("date<'2021-10-01' and usd==10000")
assert prior.bps.quantile(.99)<3
rows=[]
for mode in ['standard_kd','stress_kd','standard_both','stress_both','standard_rev16','stress_rev16']:
    orders=pd.read_csv(R/f'paper/{mode}_fills.csv')
    orders=orders[orders.leg!='transfer'].copy()
    orders['at']=pd.to_datetime(orders.settled_at,utc=True)-pd.Timedelta(minutes=1)
    orders['mode']=mode
    rows.append(orders.loc[orders['at'].dt.day==1])
data=pd.concat(rows).sort_values('at')
res=[]
for date,g in data.groupby(data['at'].dt.strftime('%Y-%m-%d')):
    first=g['at'].iloc[0];last=g['at'].iloc[-1]
    with gzip.open(root/f'book_snapshot_25_{date}_BTCUSDT.csv.gz') as stream:
        next(stream);stamp=None;book=None;prev=0
        line=next(stream)
        for row in g.itertuples():
            t=row.at.value//1000
            while line:
                _,_,ex,rec,body=line.split(b',',4)
                if int(rec)>t:break
                assert int(rec)>=prev
                prev=int(rec);stamp=prev;book=body
                line=next(stream,None)
            if not stamp or t-stamp>2e6:continue
            a=np.fromstring(book.strip().replace(b',,',b',nan,'),sep=',')
            if len(a)!=100 or not np.isfinite(a).all():continue
            q=a.reshape(25,4)
            if q[0,0]<q[0,2]:continue
            mid=(q[0,0]+q[0,2])*.5
            price,amount=(q[:,:2] if row.side==1 else q[:,2:]).T
            fills=np.minimum(amount,np.maximum(row.qty-np.r_[0,np.cumsum(amount[:-1])],0))
            bp=row.side*1e4*(fills@price/row.qty/mid-1) if fills.sum()>=row.qty-1e-9 else np.nan
            res.append([row.mode,row.at,row.qty,(t-stamp)/1e6,bp,row.price,row.side])
    prints={}
    with gzip.open(root/f'trades_{date}_BTCUSDT.csv.gz') as stream:
        next(stream)
        for line in stream:
            _,_,ex,rec,_,_,p,v=line.split(b',')
            minute=int(ex)//60000000
            if minute>last.value//60000000000+1:break
            if minute<first.value//60000000000:continue
            a=prints.setdefault(minute,[0.,0.]);a[0]+=float(v);a[1]+=float(v)*float(p)
    for row in res:
        if len(row)>7:continue
        v,q=prints.get(row[1].value//60000000000,[0.,0.])
        row.extend([v,row[6]*(row[5]/(q/v)-1)*10000 if v else np.nan])
o=pd.DataFrame(res,columns='cost at qty age_sec sweep_bp modeled_price side print_qty modeled_vs_print_bp'.split())
o.to_csv(R/'depth_alignment.csv',index=False)
print('prior p99',prior.bps.quantile(.99))
for k,g in o.groupby('cost'):
    print(k,len(data[data['mode']==k]),len(g),g.sweep_bp.count(),g.sweep_bp.quantile(.95),g.modeled_vs_print_bp.median())


