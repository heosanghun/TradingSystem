from common15 import *
def branch(u,b,i,act,mode):
    lag,rate,impact=(1,.05,.0003) if mode=='standard' else (5,.025,.0006)
    cash,lots,paired,nav=b[i];lots=int(round(lots*1e5))
    assert not paired
    path=[];avg=0.;active=True;logs=[];filled=False
    for h in range(25):
        j=i+h+1;px=u['spot'][j-1];w=u[mode+'_parent'][j-1]
        value=cash+lots*1e-5*px;weight=lots*1e-5*px/value;band=.05
        if w<=0 or lots*1e-5*px<10:active=False
        if active and act and DELAY[act]<=h<24:
            if h==DELAY[act]:
                cap=min(weight,w)*(1-SIZE[act]);band=threshold(weight,cap)
            w=min(w*(1-SIZE[act]),cap)
        before=lots
        lots,avg,cash=spot_step(j,u['tape'],w,value,px,lots,avg,cash,lag,rate,impact,logs,band)
        if active and h==DELAY[act] and lots<before:filled=True
        path.append(cash+lots*1e-5*u['spot'][j])
    return (np.asarray(path)/nav-1)*10000,filled

def targets():
    check()
    ix,u=load_data('paper')
    with np.load(R/'branches.npz') as f: X,L,N=[f[k] for k in ('x','loc','net')]
    output=[]
    for mode in ['standard','stress']:
        z=replay(ix,u,None,mode)
        np.testing.assert_array_equal(z['net'],u[mode+'_net'])
        rows=[]
        for i,x in zip(L,X):
            if mode=='standard':np.testing.assert_array_equal(x,observed(u,i,np.r_[u['obs'][i],z['states'][i]]))
            if z['states'][i,0]==0:
                rows.append([[0.,0.,0.]]*4);continue
            b=z['balances']
            h,_=branch(u,b,i,0,mode)
            np.testing.assert_allclose(h,(b[i+1:i+26,-1]/b[i,-1]-1)*1e4,atol=1e-7,rtol=0)
            row=[]
            for k in range(1,5):
                a,sold=branch(u,b,i,k,mode)
                row.append([a[-1]-h[-1],min(0,a.min())-min(0,h.min()),float(sold)])
            rows.append(row)
        out=np.array(rows);output.append(out)
        if mode=='standard':np.testing.assert_allclose(out[:,:,0],N,atol=1e-7,rtol=0)
        print(mode,len(out),out[:,:,2].mean(),flush=True)
    v=np.array(output);valid=v[:,:,:,2].min(axis=0)>0
    net=np.where(valid,v[:,:,:,0].min(axis=0),0.)
    relief=np.where(valid,v[:,:,:,1].min(axis=0),0.)
    lost=np.maximum(-net,0)
    utility=net-.25*lost+.20*relief
    y=np.column_stack([net,50.*(net>0),lost,relief,utility])
    np.savez_compressed(OUT/'target.npz',loc=L,x=X,y=y,branches=v)
if __name__=='__main__':targets()
