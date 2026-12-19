"""Exploratory HGNN probability-only test. No hidden loss on either side.
Recreate risk-only student, train identical counterparts on misaligned soft targets.
"""
from base9 import *
from risk9 import hourly
import distill
def main():
    verify()
    torch=kd.torch
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    folder=R/'probability_only'
    folder.mkdir(exist_ok=True)
    distill.OUT=folder
    data,sources,cut=distill.prepare()
    old=json.loads((V6/'results/fit.json').read_text())
    assert sources==old['inputs'] and abs(old['threshold']-cut)<1e-10
    x=pd.concat([a[0] for a in data])
    mu=x.values.mean(0);sd=x.values.std(0).clip(1e-8)
    b,later,prices=get_data()
    assert x.index[-1]+pd.Timedelta(hours=24)<later.index[0]
    xt=kd.design(pd.concat([b[kd.COLS],later[kd.COLS]]),cut).loc[later.index]
    X=kd.scale(xt.values,mu,sd)
    blocks=[(kd.scale(v.values,mu,sd),torch.tensor(y,dtype=torch.float32),torch.tensor(q,dtype=torch.float32),h) for v,y,q,h in data]
    old_scores=pd.read_parquet(R/'risk_scores.parquet')
    p=old_scores[['risk','hard','smooth','full']].copy()
    hashes={}
    for variant in ['risk','permuted','rotated']:
        vals=[]
        for seed in kd.S['seeds']:
            gen=torch.Generator().manual_seed(seed+6100)
            blocks9=[]
            for u,y,q,h in blocks:
                if variant=='permuted':q=q[torch.randperm(len(q),generator=gen)]
                # Half of a quarter, rounded down to a whole day. Retain local autocorrelation and hour.
                if variant=='rotated':q=torch.roll(q,int(len(q)//48)*24)
                blocks9.append((u,y,q,h))
            net=distill.fit(blocks9,len(mu),'risk',seed)
            if variant=='risk':
                ck=torch.load(V6/'models'/f'risk_{seed}.pt',weights_only=True,map_location='cpu')
                for k,w in net.state_dict().items():torch.testing.assert_close(w,ck['state'][k],rtol=0,atol=1e-6)
            else:
                dest=folder/f'{variant}_{seed}.pt'
                torch.save(dict(state=net.state_dict(),features=list(x.columns),mu=torch.tensor(mu),sd=torch.tensor(sd)),dest)
                hashes[dest.name]=sha(dest)
            with torch.inference_mode():
                vals.append(net['risk'](net['core'](X)).flatten().sigmoid().numpy())
        out=np.mean(vals,axis=0,dtype=np.float64)
        if variant=='risk':np.testing.assert_allclose(out,p.risk,atol=1e-7,rtol=0)
        p[variant]=out
        print('verified',variant,flush=True)
    p.to_parquet(folder/'scores.parquet')
    y=old_scores.event
    past=p.rsub(y,axis=0).shift(25).rolling(4320,min_periods=1)
    calibrated=(p+(past.sum()/(past.count()+720)).fillna(0)).clip(0.,1.)
    contrasts=[('risk',q) for q in ('hard','smooth','permuted','rotated','full')]
    base=target(prices,later.index,later.close*0)
    runs=[];rows=[]
    for transform,panel in [('raw',p),('calibrated',calibrated)]:
        loss=panel.sub(y,axis=0).dropna().pow(2)
        net=pd.DataFrame(index=later.index)
        for name in panel:
            z=panel.loc[panel.index.hour==23,name].reindex(net.index).ffill().fillna(0)
            r,g,fees=hourly(later,base*(1-z))
            net[name]=r
            rows.append(dict(transform=transform,arm=name,brier=loss[name].mean(),**metrics(r),**fees,**concentration(r,later.index,g,'')))
        for key,d in [('brier',loss),('sharpe',net)]:
            runs.append(controls(d,contrasts,key).assign(transform=transform))
    t=pd.concat(runs,ignore_index=True)
    for block,group in t.groupby('block'):
        z=group.p.sort_values()
        t.loc[z.index,'joint_holm']=np.minimum(1,np.maximum.accumulate(z.values*np.arange(len(z),0,-1)))
    t.to_csv(folder/'tests.csv',index=False)
    pd.DataFrame(rows).to_csv(folder/'metrics.csv',index=False)
    (folder/'audit.json').write_text(json.dumps(dict(teacher_files=len(sources),models=hashes,replicated=3,training_rows=len(x),cutoff=cut,train_end=str(x.index[-1]),test_start=str(later.index[0])),indent=2))
    print(t.query("block==30 and metric=='brier'").round(6).to_string(index=False))
if __name__=='__main__':main()
