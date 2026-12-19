"""Historical fixed-fill cost audit. No book interpolation. Never feeds signals."""
import gzip
import pandas as pd,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
R=D.parent/'rev17/results/paper'
books=D.parents[1]/'TradingSystem_v2/data/l2'
def scan():
    parts=[]
    for mode in ['standard','stress']:
        for arm in ['kd','hard','no_kd']:
            o=pd.read_csv(R/f'{mode}_{arm}_fills.csv')
            o=o.loc[o.leg!='transfer'].copy()
            o['at']=pd.to_datetime(o.settled_at,utc=True)-pd.Timedelta(minutes=1)
            assert (o['at']>=pd.to_datetime(o.signal_cutoff,utc=True)).all()
            o['cost']=mode;o['arm']=arm;parts.append(o)
    q=pd.concat(parts,ignore_index=True)
    q['day']=q['at'].dt.strftime('%Y-%m-%d')
    q['status']='no_file'
    for day,sub in q.groupby('day'):
        p=books/f'book_snapshot_25_{day}_BTCUSDT.csv.gz'
        if not p.exists():continue
        print(day,len(sub),flush=True)
        with gzip.open(p,'rb') as f:
            header=next(f);line=next(f,None);rec=0;body=None
            assert b'local_timestamp' in header and header.index(b'asks[0]')<header.index(b'bids[0]')
            for r in sub.sort_values('at').itertuples():
                i=r.Index;t=r.at.value//1000
                while line:
                    _,_,ex,l,b=line.split(b',',4)
                    if int(l)>t:break
                    assert rec<=int(l)
                    rec=int(l);body=b
                    line=next(f,None)
                q.at[i,'status']='stale'
                if not rec or t-rec>2000000:continue
                q.at[i,'status']='invalid'
                try:a=np.array([float(v) if v else np.nan for v in body.strip().split(b',')]).reshape(25,4)
                except ValueError:continue
                if not np.isfinite(a).all() or (a<=0).any() or a[0,0]<a[0,2] or np.any(np.diff(a[:,0])<0) or np.any(np.diff(a[:,2])>0):continue
                price,size=(a[:,:2] if r.side==1 else a[:,2:]).T
                fills=np.minimum(size,np.maximum(0,r.qty-np.r_[0,np.cumsum(size[:-1])]))
                q.at[i,'status']='insufficient'
                if fills.sum()<r.qty-1e-9:continue
                px=fills@price/r.qty;mid=(a[0,0]+a[0,2])/2
                q.at[i,'status']='covered'
                q.at[i,'age_ms']=(t-rec)/1000
                q.at[i,'sweep_bp']=r.side*1e4*(px/mid-1)
                q.at[i,'price25']=px
                q.at[i,'extra_usdt']=r.qty*(px-r.price)*(r.side+.001)
    q.to_csv(D/'depth_rows.csv',index=False)
    out=[]
    for (mode,arm),g in q.groupby(['cost','arm']):
        z=g[g.status=='covered']
        out.append(dict(mode=mode,arm=arm,total=len(g),eligible=sum(g.status!='no_file'),used=len(z),days=z.day.nunique(),p95_bp=z.sweep_bp.quantile(.95),net_extra=z.extra_usdt.sum(),adverse_only=z.extra_usdt.clip(lower=0).sum(),missing=sum(g.status=='no_file')))
    t=pd.DataFrame(out);t.to_csv(D/'depth_summary.csv',index=False)
    print(t.round(5).to_string(index=False))
if __name__=='__main__':scan()

