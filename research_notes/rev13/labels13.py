"""Outcomes here are restricted to training and diagnostics."""
from engine13 import *
def branch(u,b,i,act):
    cash,lots,paired,nav=b[i]
    lots=int(round(lots*1e5));assert paired==0
    path=[];avg=0.;active=True
    for j in range(i+1,i+26):
        px=u['spot'][j-1];w=u['archived'][j-1]
        if w<=0 or lots*1e-5*px<10:active=False
        if active and act and i+(6 if act==2 else 0)<=j-1<i+24:w*=.8
        value=cash+lots*1e-5*px
        lots,avg,cash=spot_step(j,u['tape'],w,value,px,lots,avg,cash,1,.05,.0003)
        path.append(cash+lots*1e-5*u['spot'][j])
    return (np.asarray(path)/nav-1)*1e4
def privileged(u,i):
    def summarise(t):
        size,q=t[:,0],t[:,1]
        ok=size>0
        if ok.sum()<2:return np.zeros(5)
        c=q[ok]/size[ok]
        return np.array([np.log(c[-1]/c[0]),np.log(c.max()/c.min()),np.log(c[-1]/(q.sum()/size.sum())),np.log1p(q.sum()),float(ok.mean())])
    return np.r_[summarise(u['tape'][i]),summarise(u['um'][i]),np.log(u['mark'][i]/u['spot'][i]),u['rates'][i]]
def build():
    verify()
    ix,u=market('paper');ref=replay(ix,u)
    np.testing.assert_array_equal(ref['net'],pd.read_parquet(RES12/'paper/standard_extra.parquet').transfer_archive)
    ref['orders'].to_csv(R/'parent_orders.csv',index=False)
    q=pd.read_parquet(R/'dated.parquet').hg.reindex(ix)
    y=[];xs=[];extra=[];loc=[];trace=[]
    for i in range(2,len(ix)-26,3):
        if ref['states'][i,0]<=0 or not np.isfinite(q.iloc[i]):continue
        h,m,w=[branch(u,ref['balances'],i,act) for act in range(3)]
        actual=(ref['balances'][i+1:i+26,-1]/ref['balances'][i,-1]-1)*1e4
        np.testing.assert_allclose(h,actual,rtol=0,atol=1e-7)
        def labels(a):
            d=a[-1]-h[-1]
            return [max(d,0.),max(-d,0.),min(0.,a.min())-min(0.,h.min())]
        y.append(labels(m)+labels(w))
        xs.append(np.r_[u['obs'][i],ref['states'][i]])
        extra.append(np.r_[q.iloc[i],privileged(u,i)])
        loc.append(i);trace.append([ix[i],ix[i+25],h[-1],m[-1],w[-1]])
    assert np.isfinite(np.c_[xs,extra,y]).all()
    np.savez_compressed(R/'labels.npz',x=xs,extra=extra,y=y,loc=loc)
    pd.DataFrame(trace,columns='signal_hour last_outcome_hour hold_bp now_bp wait_bp'.split()).to_csv(R/'counterfactual.csv',index=False)
    print('checked holding paths',len(y),len(xs[0]),len(extra[0]))
if __name__=='__main__':build()
