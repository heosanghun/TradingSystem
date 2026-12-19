"""Exploratory timing decomposition. No changes to the registered main arm."""
from engine13 import *
from sklearn.ensemble import ExtraTreesRegressor
import sys
sys.path.insert(0,str(V12.parent/'rev11'))
from inference11 import paired_daily,daily,concentration,episodes
from checkdata13 import extension
from evaluate13 import metrics
from train13 import value,ARMS
T=R/'timing';T.mkdir(exist_ok=True)
def model(X,Y,large):
    return [ExtraTreesRegressor(n_estimators=96 if large else 16,max_depth=None if large else 4,min_samples_leaf=16,
             max_features=.75,n_jobs=1,random_state=517+i).fit(X,Y[:,i]) for i in range(2)]
def pack(trees):
    data={}
    for i,m in enumerate(trees):
        for j,obj in enumerate(m.estimators_):
            a=obj.tree_
            data[f'{i}_{j}']=np.c_[a.feature,a.threshold,a.children_left,a.children_right,a.value[:,0,0]]
    return data
def fit():
    with np.load(R/'labels.npz') as f:x,e,y,loc=[f[k] for k in ('x','extra','y','loc')]
    ix,_=market('paper')
    at=ix[loc];last=ix[loc+25];rich=np.c_[x,e]
    v=value(y);target=np.c_[v.mean(1),v[:,1]-v[:,0]]
    z=np.full_like(target,np.nan)
    for cutoff in pd.date_range('2021-10-01','2023-12-01',freq='MS',tz='UTC'):
        past=last<cutoff;sel=(at>=cutoff)&(at<cutoff+pd.offsets.MonthBegin())
        if past.sum()<120 or not sel.any():continue
        trainer=model(rich[past],target[past],True)
        z[sel]=np.stack([m.predict(rich[sel]) for m in trainer],1)
    good=np.isfinite(z).all(1)
    decisions=np.argmax(np.c_[np.zeros(len(z)),z[:,0]-.5*z[:,1],z[:,0]+.5*z[:,1]][good],axis=1)
    pd.DataFrame({'utc':at[good],'mean_bp':z[good,0],'timing_bp':z[good,1],'choice':decisions,'true_timing':target[good,1]}).to_csv(T/'teacher.csv',index=False)
    print('timing teacher',np.bincount(decisions,minlength=3),flush=True)
    folds=pd.read_csv(R/'folds.csv')
    seen=set()
    for cut,key in zip(pd.to_datetime(folds.quarter,utc=True),folds.key):
        if key=='off' or key in seen:continue
        rows=(last<cut)&good
        assert key=='n'+str(rows.sum())
        t=target[rows];s=z[rows]
        others=dict(kd=s,hard=t,permuted=np.random.default_rng(3841).permutation(s),shifted=np.roll(s,len(s)//2,axis=0))
        for arm,b in others.items():
            models=model(x[rows],(t+b)/2,False)
            data=pack(models)
            check=np.array([predict(data,a) for a in x[rows][:8]])
            np.testing.assert_allclose(check,np.stack([m.predict(x[rows][:8]) for m in models],axis=1))
            np.savez_compressed(T/f'{key}_{arm}.npz',**data)
        seen.add(key)
def predict(data,x):
    x=x.astype('float32')
    out=[0.,0.]
    for key,nodes in data.items():
        i=0
        while nodes[i,0]>=0:
            i=int(nodes[i,2 if float(x[int(nodes[i,0])])<=nodes[i,1] else 3])
        out[int(key[0])]+=nodes[i,4]/16
    return out
def controller(ix,arm,stress):
    dates=pd.read_csv(R/'folds.csv')
    keys=dates.key.values[pd.to_datetime(dates.quarter,utc=True).searchsorted(ix,side='right')-1]
    cache={}
    def decide(i,x):
        key=keys[i]
        if key=='off':return 0,0.,0.
        name='kd' if arm=='force_now' else arm
        if key not in cache:
            with np.load(T/f'{key}_{name}.npz') as f:cache[key]=dict(f)
        avg,adv=predict(cache[key],x)
        hurdle=.20*x[-1]*(32 if stress else 26)
        now=avg-.5*adv;wait=avg+.5*adv
        a=int(np.argmax([hurdle,now,wait]))
        if arm=='force_now' and a==2:a=1
        return a,now,wait
    return decide
def evaluate():
    results=[];tests=[];wins=[]
    for period in ['paper','check','nov']:
        ix,u=extension() if period=='check' else market(period)
        for cost in ['standard','stress']:
            p=pd.read_parquet(R/period/(cost+'_net.parquet'))
            cash=pd.read_parquet(R/period/(cost+'_base_nav.parquet'))
            ref=daily(p.base)
            btc=(cash.btc*u['spot']>=10).resample('D').max()
            frame=pd.DataFrame(index=ix)
            for arm in ARMS+['force_now']:
                c=controller(ix,arm,cost=='stress')
                a=replay(ix,u,c,cost);frame[arm]=a['net']
                dec=a['reviews'];orders=a['orders']
                dec.to_csv(T/f'{period}_{cost}_{arm}_decisions.csv',index=False)
                orders.to_csv(T/f'{period}_{cost}_{arm}_orders.csv',index=False)
                hit=(dec.action==2)
                scheduled=dec['index'][hit].astype(int).values+6
                started=[j for j in scheduled if j<len(ix) and a['target'][j]<u['archived'][j]]
                series=daily(frame[arm])
                def ratio(sel):
                    return 100*series[sel].sum()/ref[sel].sum() if sel.any() else np.nan
                row=dict(period=period,cost=cost,arm=arm,**metrics(a['net']),immediate=int((dec.action==1).sum()),wait=int(hit.sum()),
                  delayed_targets=len(started),delayed_sale_hours=sum(bool(((orders.hour==j+1)&(orders.side<0)&(orders.leg=='btc')).any()) for j in started),
                  total_cost=orders.fee.sum()+orders.slippage.sum(),up_capture=ratio(btc&(ref>0)),loss_capture=ratio(btc&(ref<0)))
                results.append(row)
                if arm=='kd':
                    cut=len(ix)-100
                    b=replay(ix[:cut],{k:v[:cut] for k,v in u.items()},c,cost,False)
                    np.testing.assert_array_equal(b['net'],a['net'][:cut])
                    if period=='paper':
                        for t in pd.date_range(ix[0],periods=21,freq='MS'):
                            mask=(ix>=t)&(ix<t+pd.DateOffset(months=7))
                            wins.append(dict(cost=cost,start=t,**concentration(a['net'][mask],ix[mask],episodes(a['held'][mask]),'')))
            frame.to_parquet(T/f'{period}_{cost}_net.parquet')
            if period!='nov':
                for r in paired_daily(frame,[('kd',k) for k in ['hard','permuted','shifted','force_now']],30):
                    tests.append(dict(period=period,cost=cost,**r))
    pd.DataFrame(wins).to_csv(T/'windows.csv',index=False)
    pd.DataFrame(tests).to_csv(T/'tests.csv',index=False)
    df=pd.DataFrame(results);df.to_csv(T/'metrics.csv',index=False)
    print(df.query("cost=='standard'").round(4).to_string(index=False))
if __name__=='__main__':
    verify();fit();evaluate()
