from engine14 import *
def observed(u,i,x):
    # Everything is measured by the close of hour i.
    features=[]
    for name in ['tape','um']:
        z=u[name][i];v,q=z[:,0],z[:,1]
        ok=(v>0)&(q>0)
        if ok.sum()<2:features.extend([0.]*6);continue
        p=q[ok]/v[ok]
        features.extend([np.log(p[-1]/p[0]),np.log(p.max()/p.min()),np.log(p[-1]*v.sum()/q.sum()),
                         np.log1p(q.sum()),float(ok.mean()),np.log1p(np.minimum(q*.025,10000).sum())])
    return np.r_[x,features,np.log(u['mark'][i]/u['spot'][i]),u['rates'][i]]
def branch(u,b,i,act):
    cash,lots,paired,nav=b[i];lots=int(round(lots*1e5))
    assert not paired
    path=[];avg=0.;active=True;logs=[];filled=False
    for h in range(25):
        j=i+h+1;px=u['spot'][j-1];w=u['standard_parent'][j-1]
        value=cash+lots*1e-5*px;weight=lots*1e-5*px/value;band=.05
        if w<=0 or lots*1e-5*px<10:active=False
        if active and act and DELAY[act]<=h<24:
            if h==DELAY[act]:
                cap=min(weight,w)*(1-SIZE[act]);band=threshold(weight,cap)
            w=min(w*(1-SIZE[act]),cap)
        before=lots
        lots,avg,cash=spot_step(j,u['tape'],w,value,px,lots,avg,cash,1,.05,.0003,logs,band)
        if active and h==DELAY[act] and lots<before:filled=True
        path.append(cash+lots*1e-5*u['spot'][j])
    return (np.asarray(path)/nav-1)*10000,filled
def build():
    verify()
    ix,u=load_data('paper')
    z=replay(ix,u)
    np.testing.assert_array_equal(z['net'],u['standard_net'])
    xs=[];ys=[];loc=[];fill=[];raw=[];cost=[]
    for i in range(2,len(ix)-26,3):
        if not z['states'][i,0]:continue
        x=observed(u,i,np.r_[u['obs'][i],z['states'][i]])
        h,_=branch(u,z['balances'],i,0)
        np.testing.assert_allclose(h,(z['balances'][i+1:i+26,-1]/z['balances'][i,-1]-1)*1e4,atol=1e-7,rtol=0)
        y=[];flags=[];deltas=[];costs=[]
        for k in range(1,5):
            a,done=branch(u,z['balances'],i,k)
            diff=a[-1]-h[-1]
            utility=diff-.25*max(-diff,0.)+.2*(min(0.,a.min())-min(0.,h.min()))
            # Unavailable child fills never become winning action labels.
            friction=26*SIZE[k]*min(x[28],x[32])
            y.append(utility if done else -friction)
            flags.append(done);deltas.append(diff);costs.append(friction)
        xs.append(x);loc.append(i);ys.append(y);fill.append(flags);raw.append(deltas);cost.append(costs)
    np.savez_compressed(R/'branches.npz',x=xs,y=ys,loc=loc,fills=fill,net=raw,friction=cost)
    print('verified',len(loc),'states x 5 actions; eligibility',np.mean(fill,axis=0))
if __name__=='__main__':build()
