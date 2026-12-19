"""Additional historical robustness test of standalone carry. Includes day-one costs."""
from data12 import read, A12
from engine12 import *
from inference11 import daily
def robust(y,x,k):
    assert y.index.equals(x.index)
    x,y=x.values,y.values
    def one(a,b):
        beta=((a*b).mean(-1)-a.mean(-1)*b.mean(-1))/a.var(axis=-1)
        return 36500*(b.mean(-1)-beta*a.mean(-1))
    n=len(x);rng=np.random.default_rng(8211);a=one(x,y);dist=[]
    for _ in range(50):
        t=(rng.integers(0,n,(200,math.ceil(n/k),1))+np.arange(k))%n
        loc=t.reshape(200,-1)[:,:n]
        dist.extend(one(x[loc],y[loc]))
    low,high=np.percentile(dist,[2.5,97.5])
    p=(1+(np.abs(np.asarray(dist)-a)>=abs(a)).sum())/10001
    return dict(alpha=a,low=low,high=high,p=p)
def build():
    months=pd.date_range('2024-01-01','2026-10-01',freq='MS').strftime('%Y-%m')
    def load(k):return pd.concat([read(k,m) for m in months])
    idx=pd.date_range('2024-01-01','2026-10-31 23:00',freq='h',tz='UTC')
    m=load('mark');fund=load('rate');s=load('spotmin');u=load('minute')
    m=pd.concat([m,read('markday','2026-06-29')]).sort_index()
    print('missing',idx.difference(m.index)[:8],len(idx)*60-len(s),len(idx)*60-len(u),flush=True)
    assert m.index.equals(idx) and fund.index.floor('h').equals(idx[::8])
    assert fund.interval.eq(8).all() and (fund.index-fund.index.floor('h')).total_seconds().max()<1
    fund.index=fund.index.floor('h')
    minutes=pd.date_range(idx[0],periods=len(idx)*60,freq='min',tz='UTC')
    assert u.index.equals(minutes)
    assert not s.index.duplicated().any() and s.index.isin(minutes).all()
    s=s.reindex(minutes)
    # No trades in any absent minute, last price carried for valuation only.
    s[['volume','quote']]=s[['volume','quote']].fillna(0.)
    s['close']=s.close.ffill()
    assert s.close.notna().all() and np.isfinite(s.open.iloc[0])
    def tape(x):return x[['volume','quote']].values.reshape(-1,60,2)
    return idx,dict(archived=np.zeros(len(idx)),spot=s.close.values[59::60],mark=m.close.values,mark_high=m.high.values,mark_open=m.open.values,
        rates=fund.rate.reindex(idx,fill_value=0.).values,tape=tape(s),um=tape(u)),s.open.iloc[0]
def evaluate():
    frozen()
    for f,h,url in json.loads((RES12/'all_sources.json').read_text()):
        assert sha(A12/f)==h,f
    idx,u,first=build()
    residual=[];rows=[];combined=pd.DataFrame(index=idx)
    for mode in ['standard','stress']:
        z=run12(idx,u,'only',True,mode,allow_residual=True)
        qty=z['balances'][-1,2]
        x=run12(idx,u,'only',True,mode,exit_hours=24)
        residual.append(dict(cost=mode,unclosed_btc=qty,open_pair_notional=qty*u['spot'][-1],marked_pct=stat(z['net'])['cum_return_pct'],liquidated_24h_pct=stat(x['net'])['cum_return_pct']))
        combined[mode]=x['net']
        print(mode,stat(x['net']),flush=True)
        x['orders'].to_csv(RES12/f'extension_{mode}_orders.csv',index=False)
        for label in ['paper','extension']:
            if label=='paper':
                y=daily(pd.read_parquet(RES12/'paper/net.parquet')[mode+'_only'])
                price=pd.Series(np.load(RES12/'paper.npz')['spot'],index=pd.date_range('2021-10-01',periods=19728,freq='h',tz='UTC'))
                initial=read('spot','2021-10').open.iloc[0]
            else:
                y=daily(combined[mode]);price=pd.Series(u['spot'],index=idx);initial=first
            market=price.resample('D').last()
            market=market/market.shift(1,fill_value=initial)-1
            for k in [7,30,60]:
                rows.append(dict(period=label,cost=mode,block=k,net=100*np.expm1(np.log1p(y).sum()),**robust(y,market,k)))
    pd.DataFrame(residual).to_csv(RES12/'exit_capacity.csv',index=False)
    combined.to_parquet(RES12/'extension.parquet')
    df=pd.DataFrame(rows);df.to_csv(RES12/'robust.csv',index=False)
    print(df[df.block==30].round(5))
if __name__=='__main__':evaluate()
