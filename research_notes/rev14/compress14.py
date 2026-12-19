"""Post-hoc compression preserving the mean head and execution delay head separately."""
from evaluate14 import *
C=R/'compression';C.mkdir(exist_ok=True)
ARMS_C=['compact','first','shuffle','lag']
def select(z,w,v):
    scale=np.maximum(.1,np.std(v,axis=0))
    chosen=[];cur=0.;n=16
    for j in range(n):
        errors=(((cur+z)/(j+1)-v)/scale)**2
        loss=np.einsum('ijk,j->i',errors,w)
        loss[chosen]=np.inf
        k=int(loss.argmin());chosen.append(k);cur=cur+z[k]
    return chosen
def fit_selected():
    idx,_=load_data('paper')
    with np.load(R/'branches.npz') as z:x,at=z['x'],idx[z['loc']+25]
    selected={};sizes=[]
    for row in pd.read_csv(R/'folds.csv').itertuples():
        key=row.key
        if key=='off' or key in selected:continue
        cutoff=pd.Timestamp(row.cut)
        train=x[at<cutoff]
        assert len(train)==row.n
        full=read_model(key)
        blocks=[np.array([[infer([tree],v) for v in train] for tree in full[h]]) for h in ['mean','delay']]
        gains=reconstruct(*[b.mean(0) for b in blocks])
        selected[key]={}
        for arm in ARMS_C:
            order=np.arange(len(train))
            if arm=='shuffle':order=np.random.default_rng(851).permutation(order)
            if arm=='lag':order=np.roll(order,len(order)//2)
            lab=soft(gains[order]).argmax(1);freq=np.bincount(lab,minlength=5).clip(min=1)
            weights=np.sqrt(len(lab)/(5*freq[lab])).clip(.5,4)*(1+np.abs(gains[order].max(1)/10).clip(max=2))
            pack={}
            for h,b in zip(['mean','delay'],blocks):
                picks=list(range(16)) if arm=='first' else select(b,weights,b.mean(0)[order])
                for i,k in enumerate(picks):pack[f'{h}_{i}']=full[h][k]
            f=C/f'{key}_{arm}.npz';np.savez_compressed(f,**pack)
            selected[key][arm]=sha(f)
            sizes.append([key,arm,len(pack),sum(q.nbytes for q in pack.values()),sum(q.nbytes for h in ('mean','delay') for q in full[h])])
    (C/'hashes.json').write_text(json.dumps(selected,indent=2))
    pd.DataFrame(sizes,columns='key arm trees model_bytes teacher_bytes'.split()).to_csv(C/'sizes.csv',index=False)
@lru_cache(None)
def get(key,arm):
    p=C/f'{key}_{arm}.npz'
    assert sha(p)==json.loads((C/'hashes.json').read_text())[key][arm]
    with np.load(p) as f:return {k:[f[f'{k}_{i}'] for i in range(16)] for k in ['mean','delay']}
def small(ix,u,arm,observe=True):
    sched=keys(ix)
    def decide(i,x):
        key=sched[i]
        if key=='off':return dict(student=0,teacher=-1,confidence=0.,missing=True,ambiguous=False,key=key)
        a=observed(u,i,x)
        p=teacher(get(key,arm),a)
        j=int(p.argmax());gap=float(np.sort(p)[-1]-np.sort(p)[-2])
        t=int(teacher(read_model(key),a).argmax()) if observe else -1
        return dict(student=j,teacher=t,confidence=gap,missing=False,ambiguous=bool(gap<.05 and j),key=key)
    return decide
def test(name):
    ix,u=load_data(name)
    d=C/name;d.mkdir(exist_ok=True)
    summaries=[];tests=[];fidelity=[]
    for mode in ['standard','stress']:
        panel=pd.DataFrame(index=ix)
        for tag in ARMS_C:
            x=replay(ix,u,small(ix,u,tag),mode,exit_hours=24 if name in ('extra','proxy','future') else 2)
            v=panel[tag]=x['net']
            dec=x['reviews'];orders=x['orders']
            summaries.append(dict(cost=mode,arm=tag,**metric(v),expenses=orders.fee.sum()+orders.slippage.sum()))
            fidelity.append(dict(cost=mode,arm=tag,**funnel(dec)))
            if tag=='compact':
                if len(dec):dec.to_csv(d/(mode+'_trace.csv'),index=False)
                x['requests'].to_csv(d/(mode+'_orders.csv'),index=False)
                orders.to_csv(d/(mode+'_fills.csv'),index=False)
        panel.to_parquet(d/(mode+'_net.parquet'))
        if name!='nov':
            for r in paired_daily(panel,[('compact',k) for k in ARMS_C[1:]],30):
                tests.append(dict(cost=mode,**r))
    for k,rows in [('metrics',summaries),('tests',tests),('funnel',fidelity)]:
        if rows:pd.DataFrame(rows).to_csv(d/(k+'.csv'),index=False)
    print(name,summaries[0],fidelity[0],flush=True)
if __name__=='__main__':
    verify();fit_selected()
    for n in ['paper','check','extra','proxy','nov']:test(n)
