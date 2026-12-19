"""Calibrate spread + depth before sample only; later data are diagnostics."""
from pathlib import Path
import pandas as pd,numpy as np
D=Path(__file__).resolve().parent;R=D/'results';R.mkdir(exist_ok=True)
def main():
    d=pd.read_csv(D.parent/'rev7/depth.csv')
    recent=[]
    for p in sorted((D.parents[1]/'TradingSystem_v2/data/free_market/snapshots').glob('*.parquet')):
        df=pd.read_parquet(p)
        df=df[(df.exchange=='binance')&(df.asset=='BTCUSDT')]
        for (t,uid),g in df.groupby(['timestamp_ms','last_update_id']):
            bid=g[g.side=='bid'].sort_values('price',ascending=False).head(25)
            ask=g[g.side=='ask'].sort_values('price').head(25)
            if min(len(bid),len(ask))<25 or ask.price.iloc[0]<bid.price.iloc[0]: continue
            mid=(ask.price.iloc[0]+bid.price.iloc[0])/2
            for book,side,sg in [(bid,'sell',-1),(ask,'buy',1)]:
                for amount in [1000,10000,50000,100000]:
                    q=book.quantity.to_numpy();px=book.price.to_numpy()
                    fill=np.minimum(q,(amount/mid-q.cumsum()+q).clip(min=0))
                    impact=(fill@px/amount-1)*sg*1e4 if q.sum()*mid>=amount else np.nan
                    recent.append(dict(date=p.stem,second=t,side=side,usd=amount,bps=impact))
    q=pd.DataFrame(recent)
    q.to_csv(R/'depth_recent.csv',index=False)
    tab=[]
    for tag,f in [('prior',d[d.date<'2021-10-01']),('paper',d[d.date>='2021-10-01']),('recent',q)]:
        for usd,a in f.groupby('usd'):
            if usd>100000:continue
            tab.append(dict(period=tag,usd=usd,days=a.date.nunique(),sides=len(a),filled=a.bps.count(),
                    fill_pct=100*a.bps.notna().mean(),median=a.bps.median(),p95=a.bps.quantile(.95),p99=a.bps.quantile(.99)))
    out=pd.DataFrame(tab);out.to_csv(R/'depth_check.csv',index=False)
    print(out.round(4).to_string(index=False))
if __name__=='__main__':main()
