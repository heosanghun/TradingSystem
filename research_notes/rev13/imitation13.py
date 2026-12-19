"""Diagnostic: can a small policy reproduce the teacher's action instead of its value?"""
from engine13 import *
import sys
from checkdata13 import extension
from sklearn.tree import DecisionTreeClassifier
sys.path.insert(0,str(V12.parent/'rev11'))
from inference11 import daily,paired_daily
T=R/'timing'
def inputs():
    ix,u=market('paper')
    with np.load(R/'labels.npz') as f:x,loc=f['x'],f['loc']
    teacher=pd.read_csv(T/'teacher.csv')
    tt=pd.to_datetime(teacher.utc,utc=True)
    pos=ix[loc].get_indexer(tt)
    assert min(pos)>=0
    ref=pd.read_csv(R/'teacher_oof.csv').iloc[pos]
    true_action=np.argmax(np.c_[np.zeros(len(pos)),ref[['realized_now_bp','realized_wait_bp']]],axis=1)
    return x[pos],tt,ix[loc[pos]+25],teacher.choice.to_numpy(),true_action
def fit():
    x,at,last,teacher,actual=inputs()
    folds=pd.read_csv(R/'folds.csv')
    pred=[];models={}
    for stamp,key in zip(pd.to_datetime(folds.quarter,utc=True),folds.key):
        if key=='off':continue
        fit=last<stamp;test=(at>=stamp)&(at<stamp+pd.DateOffset(months=3))
        assert int(key[1:])==fit.sum()
        for variant,target in [('imitate',teacher),('direct',actual)]:
            # No class reweighting and no tuning on test returns.
            m=DecisionTreeClassifier(max_depth=5,min_samples_leaf=8,random_state=313)
            m.fit(x[fit],target[fit]);models[key,variant]=m
            if variant=='imitate' and test.any():
                for t,a,b in zip(at[test],teacher[test],m.predict(x[test])):
                    pred.append([t,a,b])
    p=pd.DataFrame(pred,columns='utc teacher student'.split())
    p.to_csv(T/'imitation_oof.csv',index=False)
    print(pd.crosstab(p.teacher,p.student))
    return models,folds
def main():
    verify()
    models,folds=fit()
    rows=[];tests=[]
    for period in ['paper','check','nov']:
        ix,u=extension() if period=='check' else market(period)
        keys=folds.key.values[pd.to_datetime(folds.quarter,utc=True).searchsorted(ix,side='right')-1]
        for cost in ['standard','stress']:
            panel=pd.DataFrame(index=ix)
            for arm in ['imitate','direct','force_now']:
                def policy(i,x):
                    if keys[i]=='off':return 0,0,0
                    tree=models[keys[i],'direct' if arm=='direct' else 'imitate']
                    choice=int(tree.predict(x[None,:])[0])
                    if arm=='force_now' and choice==2:choice=1
                    return choice,0,0
                a=replay(ix,u,policy,cost)
                panel[arm]=a['net']
                dec=a['reviews'];ordr=a['orders']
                dec[['hour','action','base']].to_csv(T/f'{period}_{cost}_{arm}_actions.csv',index=False)
                s=dec['index'][dec.action==2].astype(int).values+6
                started=[i for i in s if i<len(ix) and a['target'][i]<u['archived'][i]]
                sales=sum(bool(((ordr.hour==i+1)&(ordr.side<0)&(ordr.leg=='btc')).any()) for i in started)
                eq=np.r_[1.,np.cumprod(1+a['net'])]
                rows.append(dict(period=period,cost=cost,arm=arm,cum_return_pct=(eq[-1]-1)*100,
                    sharpe=np.sqrt(8760)*a['net'].mean()/a['net'].std(ddof=1),mdd_pct=(eq/np.maximum.accumulate(eq)-1).min()*100,
                    immediate=(dec.action==1).sum(),wait=(dec.action==2).sum(),started=len(started),sale_hours=sales,total_cost=ordr.fee.sum()+ordr.slippage.sum()))
                if arm=='imitate' and period=='paper':
                    cut=len(ix)-249
                    q=replay(ix[:cut],{k:v[:cut] for k,v in u.items()},policy,cost,False)
                    np.testing.assert_array_equal(a['net'][:cut],q['net'])
            if period!='nov':
                for t in paired_daily(panel,[('imitate','force_now'),('imitate','direct')],30):
                    tests.append(dict(period=period,cost=cost,**t))
            panel.to_parquet(T/f'{period}_{cost}_imitation.parquet')
    df=pd.DataFrame(rows)
    print(df.query("period!='nov' and cost=='standard'").round(4).to_string(index=False))
    df.to_csv(T/'imitation.csv',index=False)
    pd.DataFrame(tests).to_csv(T/'imitation_tests.csv',index=False)
if __name__=='__main__':main()
