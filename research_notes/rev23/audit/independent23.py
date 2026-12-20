import sys,hashlib,json
def offline(event,args):
    if event.startswith('socket.') or event in ('urllib.Request','os.system','subprocess.Popen'):raise PermissionError(event)
sys.addaudithook(offline)
import pandas as pd,numpy as np
from pathlib import Path
H=Path(__file__).parent
R=H.parent/'results'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def audit():
    for name,d in json.loads((R/'blind/receipts.json').read_text()).items():assert sha(R/'blind'/name)==d
    out=H
    f=pd.read_csv(H/'tickets.csv',parse_dates=['settled','observed'])
    f['hour']=f.settled-pd.Timedelta(hours=1)
    f['month']=f.hour.dt.strftime('%Y-%m')
    f[['symbol','month']].drop_duplicates().to_csv(out/'minute_required.csv',index=False)
    if 'list' in sys.argv:return
    rows=[];files=0
    for (symbol,m),g in f.groupby(['symbol','month']):
        p=H/'minute_check'/f'{symbol}USDT-1m-{m}.zip'
        assert sha(p)==json.loads(p.with_suffix('.json').read_text())['sha256']
        a=pd.read_csv(p,header=None,usecols=[0,5,7])
        a.index=pd.to_datetime(a.pop(0),unit='us' if m>='2025-01' else 'ms',utc=True)
        assert a.index.is_unique and a.index.is_monotonic_increasing
        files+=1
        for t in g.itertuples():
            m0=a.loc[t.hour:t.hour+pd.Timedelta(minutes=59)]
            assert len(m0)==60 and t.observed<t.hour
            v,q=m0[5].to_numpy(),m0[7].to_numpy()
            y=q.sum()/v.sum()
            rate,imp=(.01,.0003) if t.mode=='standard' else (.005,.0006)
            assert abs(y/t.mid-1)<.00001
            # Timing sensitivity only: same hourly filled quantity, front-load at participation cap.
            used=np.minimum(v*rate,np.maximum(0,t.filled-np.r_[0,(v*rate).cumsum()[:-1]]))
            assert abs(used.sum()-t.filled)<1e-6*max(t.filled,1.)
            early=(used@np.divide(q,v,out=np.zeros_like(q),where=v>0))/used.sum()
            delta=-t.filled*(early*(1+imp*t.side)-t.price)*(t.side+.001)
            rows.append([symbol,t.arm,t.mode,t.hour,t.side,t.filled,t.mid,y,1e4*(y/t.mid-1),1+np.flatnonzero(used>0)[-1],early,delta])
    r=pd.DataFrame(rows,columns='symbol arm mode hour side amount hour_vwap minute_vwap error_bp minutes early_vwap net_delta'.split())
    r.to_csv(out/'minute_fills.csv',index=False)
    print(files,len(f),len(r),r.error_bp.abs().max(),r.groupby(['mode','arm']).net_delta.sum())
if __name__=='__main__':audit()



