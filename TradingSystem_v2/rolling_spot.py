"""Non-overlapping time blocks to check probability calibration under drift."""
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss,roc_auc_score,accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from book_minute_eval import examples,interval
from recover_spot import OUT,CACHE,ensure
from calibrate_spot import nll

def main():
    x=examples(pd.read_parquet(CACHE/'expanded.parquet'))
    t=pd.Timestamp('2026-09-12',tz='UTC')
    stats=[];pred=[]
    for cut in (43,59,75):
        b=[t+pd.Timedelta(days=n) for n in [0,cut-15,cut-8,cut,cut+16]]
        tr,dev,cal,test=[x[(x.index>=a)&(x.index+pd.Timedelta(minutes=1)<end)] for a,end in zip(b,b[1:])]
        row=dict(first=str(b[3].date()),end_exclusive=str(b[4].date()),train=len(tr),n=len(test),
            train_flat=(tr.next_bp==0).mean(),test_flat=(test.next_bp==0).mean())
        z=test[['up']].copy()
        z['prior']=cal.up.mean()
        for name,cols in [('price',['r1','r5','spread']),('depth',['r1','r5','spread','imb1','imb5','imb10'])]:
            lo,hi=tr[cols].quantile([.005,.995]).values
            data=[np.clip(frame[cols].values,lo,hi) for frame in [tr,dev,cal,test]]
            fits=[]
            for c in [.001,.01,.1,1.]:
                model=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=500)).fit(data[0],tr.up)
                fits.append((log_loss(dev.up,model.predict_proba(data[1])[:,1]),c,model))
            _,c,model=min(fits,key=lambda f:f[0])
            platt=LogisticRegression(C=1,max_iter=500).fit(model.decision_function(data[2])[:,None],cal.up)
            z[name]=model.predict_proba(data[3])[:,1]
            z[name+'_cal']=platt.predict_proba(model.decision_function(data[3])[:,None])[:,1]
            row[name+'_C']=c
            row[name+'_slope']=platt.coef_[0,0]
        stats.append(row);pred.append(z)
    a=pd.concat(pred);ensure(a.index.is_unique and a.index.is_monotonic_increasing,'overlap')
    chk=pd.read_parquet(CACHE/'calibration.parquet')
    ensure(np.allclose(chk.depth_cal,a.loc[chk.index].depth_cal),'repeat')
    for row,z in zip(stats+[{}],pred+[a]):
        if not row:
            row.update(first='pooled',n=len(z));stats.append(row)
        for k in ['prior','price_cal','depth','depth_cal']:
            row[k+'_loss']=log_loss(z.up,z[k])
        row['accuracy']=accuracy_score(z.up,z.depth_cal>.5)
        row['auc']=roc_auc_score(z.up,z.depth_cal)
        for ref in ['prior','price_cal','depth']:
            delta,low,high=interval(pd.Series(nll(z.depth_cal,z.up)-nll(z[ref],z.up),index=z.index))
            row.update({ref+'_delta':delta,ref+'_low':low,ref+'_high':high})
    pd.DataFrame(stats).to_csv(OUT/'rolling.csv',index=False)
    a.to_parquet(CACHE/'rolling.parquet')
    print(pd.DataFrame(stats)[['first','n','train_flat','test_flat','prior_loss','price_cal_loss','depth_loss','depth_cal_loss','accuracy','auc','depth_delta','depth_low','depth_high']].to_string(index=False))

if __name__=='__main__':main()
