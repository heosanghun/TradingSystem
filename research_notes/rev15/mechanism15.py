"""Explain the March 2022 episode using the exact Rev14 leaf composition."""
from common15 import *
def node(tree,x):
    x=x.astype('float32')
    i=0
    while tree[i,0]>=0:
        i=int(tree[i,2 if float(x[int(tree[i,0])])<=tree[i,1] else 3])
    return i
def analysis():
    check()
    ix,u=load_data('paper')
    with np.load(R/'branches.npz') as f:X,F,L=[f[k][:367] for k in ['x','friction','loc']]
    m=read_model('n367')
    y=np.array([reconstruct(infer(m['mean'],v)[None,:],infer(m['delay'],v)[None,:])[0] for v in X])
    a=replay(ix,u,predictor(ix,u,'shifted'))
    rows=[];sources=[]
    for arm in ['kd','shifted']:
        source=np.roll(np.arange(len(X)),183 if arm=='shifted' else 0)
        s=y[source]
        prob=soft(s);label=prob.argmax(1)
        weights=np.clip(np.sqrt(len(X)/(5*np.bincount(label,minlength=5).clip(min=1))),.5,4.)[label]*(1+np.minimum(2.,np.where(label==0,-s.max(1),s.max(1))/(F.mean(1)+1)))
        forest=m[arm]
        leaves=np.array([[node(tree,x) for x in X] for tree in forest])
        for i in range(3632,3753,24):
            x=observed(u,i,np.r_[u['obs'][i],a['states'][i]])
            mask=leaves==np.array([node(tree,x) for tree in forest])[:,None]
            w=mask*weights;w=(w/w.sum(1,keepdims=True)).mean(0)
            pred=w@prob
            np.testing.assert_allclose(pred,student(m,x,arm),atol=1e-9)
            aligned=w@soft(y)
            row=dict(arm=arm,time=ix[i]+pd.Timedelta(hours=1),state_weight=x[28],aligned_hold=aligned[0],aligned_sell20=aligned[2],aligned_choice=aligned.argmax(),
                     choice=pred.argmax(),hold=pred[0],sell10=pred[1],sell20=pred[2],delay10=pred[3],delay20=pred[4],effective=1/(w@w))
            rows.append(row)
            for j in np.flatnonzero(w):
                sources.append(dict(arm=arm,time=row['time'],row=j,state_time=ix[L[j]],teacher_time=ix[L[source[j]]],weight=w[j],sell20_contribution=w[j]*prob[j,2]))
    pd.DataFrame(rows).to_csv(OUT/'leaf.csv',index=False)
    pd.DataFrame(sources).to_csv(OUT/'leaf_attribution.csv',index=False)
    print(pd.DataFrame(rows).iloc[[0,6]].to_string(index=False))
if __name__=='__main__':analysis()
