"""Fixed chronological 60/15/16-day split. Only use directly observed, consecutive book minutes."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from cross60 import ROOT,RUN
from audit import interval

def examples(book):
    a=book.copy()
    one=pd.Timedelta(minutes=1)
    group=(a.segment.ne(a.segment.shift()) | a.cut.diff().ne(one)).cumsum()
    price=a.mid.groupby(group)
    a['r1']=price.pct_change(fill_method=None)*10000
    a['r5']=price.pct_change(5,fill_method=None)*10000
    a['next_bp']=(price.shift(-1)/a.mid-1)*10000
    a['up']=(a.next_bp>0).astype(int)
    return a.dropna().set_index('cut')

def main(book=None,output=None,clip=False):
    if book is None:
        book=pd.read_parquet(RUN/'artifacts/book_minutes.parquet')
    if output is None:
        output=RUN/'results'
    trades=pd.read_parquet(ROOT/'data/trades_2026/minutes.parquet')
    if not trades.index.equals(pd.date_range('2026-09-12','2026-12-12',freq='min',inclusive='left',tz='UTC')):
        raise ValueError('incomplete execution timeline')
    # Binance gives event times, not receive times. Lag a full minute beyond the bar end.
    trades['flow']=trades.signed/trades.qty
    trades['count']=np.log1p(trades.trades)
    trades['volume']=np.log1p(trades.qty)
    trades.index=trades.index+pd.Timedelta(minutes=2)
    book=book.join(trades[['flow','count','volume']],on='cut',validate='1:1')
    x=examples(book)
    start=pd.Timestamp('2026-09-12',tz='UTC')
    bounds=[start+pd.Timedelta(days=n) for n in [0,60,75,91]]
    train,val,test=[x[(x.index>=a)&(x.index+pd.Timedelta(minutes=1)<b)] for a,b in zip(bounds,bounds[1:])]
    print('counts',len(train),len(val),len(test))
    out=test[['segment','next_bp','up']].copy()
    out['prior']=train.up.mean()
    data=[]
    price=['r1','r5','spread']
    depth=price+['imb1','imb5','imb10']
    if clip:
        keys=depth+['flow','count','volume']
        lo,hi=train[keys].quantile([.005,.995]).values
        def bounded(frame):
            y=frame.copy()
            y[keys]=np.clip(frame[keys].values,lo,hi)
            return y
        train,val,test=map(bounded,[train,val,test])
    for name,cols in [('price',price),('depth',depth),('joint',depth+['flow','count','volume'])]:
        fits=[]
        for c in [.001,.01,.1,1]:
            model=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=300))
            model.fit(train[cols],train.up)
            fits.append((log_loss(val.up,model.predict_proba(val[cols])[:,1]),c,model))
        loss,c,model=min(fits,key=lambda f:f[0])
        out[name]=model.predict_proba(test[cols])[:,1]
        print(name,c,loss)
    for name in ['prior','price','depth','joint']:
        y=out[name]
        data.append([name,len(y),accuracy_score(out.up,y>.5),roc_auc_score(out.up,y),log_loss(out.up,y)])
        out[name+'_nll']=-np.log(np.clip(np.where(out.up,y,1-y),np.finfo(float).eps,1.))
    table=pd.DataFrame(data,columns=['model','n','accuracy','auc','logloss'])
    print(table)
    print('depth vs price CE, daily resampling',interval(out.depth_nll-out.price_nll))
    print('joint vs depth CE, daily resampling',interval(out.joint_nll-out.depth_nll))
    output.mkdir(parents=True,exist_ok=True)
    table.to_csv(output/'book_eval.csv',index=False)
    out.to_csv(output/'book_predictions.csv.gz')
    return table,out
if __name__=='__main__':main()
