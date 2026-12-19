"""Exploratory probability calibration. Train 60 days, tune 7, calibrate 8, evaluate 16."""
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss,roc_auc_score,accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from book_minute_eval import RUN,examples,interval
from recover_spot import OUT,CACHE,ensure

def nll(x,y):
    return -np.log(np.clip(np.where(y==1,x,1-x),1e-15,1))

def main():
    x=examples(pd.read_parquet(CACHE/'expanded.parquet'))
    t=pd.Timestamp('2026-09-12',tz='UTC')
    boundaries=[t+pd.Timedelta(days=n) for n in [0,60,67,75,91]]
    tr,dev,cal,test=[x[(x.index>=a)&(x.index+pd.Timedelta(minutes=1)<b)] for a,b in zip(boundaries,boundaries[1:])]
    common=pd.read_csv(RUN/'results/book_predictions.csv.gz',index_col=0,parse_dates=True)
    test=test.loc[common.index]
    ensure(np.array_equal(test.up,common.up),'matched labels')
    print([(len(a),round(a.up.mean(),4),round((a.next_bp==0).mean(),4)) for a in [tr,dev,cal,test]])
    out=pd.DataFrame(index=test.index)
    out['up']=test.up
    out['old']=common.depth.to_numpy()
    out['constant']=cal.up.mean()
    out['neutral']=0.5
    depth=['imb1','imb5','imb10']
    price=['r1','r5','spread']
    configs=[]
    for name,cols in [('price',price),('imbalance',depth),('depth',price+depth)]:
        lo,hi=tr[cols].quantile([.005,.995]).values
        data=[np.clip(frame[cols].values,lo,hi) for frame in [tr,dev,cal,test]]
        fits=[]
        for c in [.001,.01,.1,1.]:
            m=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=500)).fit(data[0],tr.up)
            fits.append((log_loss(dev.up,m.predict_proba(data[1])[:,1]),c,m))
        loss,c,model=min(fits,key=lambda a:a[0])
        platt=LogisticRegression(C=1,max_iter=500).fit(model.decision_function(data[2])[:,None],cal.up)
        out[name]=model.predict_proba(data[3])[:,1]
        out[name+'_cal']=platt.predict_proba(model.decision_function(data[3])[:,None])[:,1]
        configs.append(dict(model=name,c=c,tune_loss=loss,slope=platt.coef_[0,0],intercept=platt.intercept_[0]))
    scores=[]
    for name in out.columns[1:]:
        y=out[name]
        row=dict(model=name,n=len(y),accuracy=accuracy_score(out.up,y>.5),auc=roc_auc_score(out.up,y),logloss=log_loss(out.up,y))
        for ref in ['old','neutral','constant','price_cal']:
            mu,lower,upper=interval(pd.Series(nll(y,out.up)-nll(out[ref],out.up),index=out.index))
            row.update({ref+'_diff':mu,ref+'_lo':lower,ref+'_hi':upper})
        scores.append(row)
    pd.DataFrame(configs).to_csv(OUT/'calibration_fit.csv',index=False)
    pd.DataFrame(scores).to_csv(OUT/'calibration.csv',index=False)
    out.to_parquet(CACHE/'calibration.parquet')
    print(pd.DataFrame(scores).iloc[:,:11].to_string(index=False))
if __name__=='__main__':main()

