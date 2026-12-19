"""Secondary experiment only. Same two-stage training schedule and shared inputs across controls."""
from student10 import *
from evaluate10 import inference
def main():
    check()
    old=json.loads((OUT10/'model_hashes.json').read_text())
    blocks,cols=build_training()
    raw=np.vstack([q[0] for q in blocks])
    mu=raw.mean(0);std=raw.std(0).clip(1e-7)
    x=kd.scale(raw,mu,std)
    t=torch.tensor(np.concatenate([b[1] for b in blocks])/.03,dtype=torch.float32)
    y=torch.tensor(np.concatenate([b[2] for b in blocks]),dtype=torch.float32)
    elig=torch.tensor(np.flatnonzero(np.concatenate([b[4] for b in blocks])))
    names=['kd','hard','permuted','shifted']
    for arm in names:
        for seed in range(3):
            rng=np.random.default_rng(702+seed)
            qs=[]
            for _,_,_,q,m in blocks:
                z=q.copy()
                for ids in (np.where(m)[0],np.where(~m)[0]):
                    if arm=='permuted':z[ids]=rng.permutation(z[ids])
                    if arm=='shifted':z[ids]=np.roll(z[ids],len(ids)//2)
                qs.append(z)
            soft=torch.tensor(np.concatenate(qs),dtype=torch.float32)
            lab=y if arm=='hard' else .5*(y+soft)
            torch.manual_seed(990+seed)
            net=Student(x.shape[1])
            for ids,epochs,lr in ((torch.arange(len(x)),12,.002),(elig,4,.0005)):
                opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.001)
                for epoch in range(epochs):
                    for ix in ids[torch.randperm(len(ids))].split(128):
                        out=net(x[ix])
                        loss=F.smooth_l1_loss(out[:,0],t[ix])+.5*F.binary_cross_entropy_with_logits(out[:,1],lab[ix])
                        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
            dest=MOD/f'pre_{arm}_{seed}.pt'
            torch.save(dict(weights=net.state_dict(),mu=torch.tensor(mu),std=torch.tensor(std),cols=cols),dest)
            old[dest.name]=sha(dest)
        print('fit',arm,flush=True)
    (OUT10/'model_hashes.json').write_text(json.dumps(old,indent=2))
    b,frame,prices=get_data()
    w=base(prices,frame);obs=hourly_features(pd.concat([b[kd.COLS],frame[kd.COLS]])).loc[frame.index].values
    rows=[];tests=[]
    for cost,impact in [('normal',.0006),('stress',.0012)]:
        streams=pd.DataFrame(index=frame.index)
        for k in names:
            run=simulate(frame,w,obs,load_policy('pre_'+k),impact,True)
            streams[k]=run['r']
            rows.append(dict(model=k,cost=cost,cuts=int((run['decisions'].retained<1).sum()),**stat(run['r']),**concentration(run['r'],frame.index,run['groups'],'')))
        tests+=inference(streams,cost)
        streams.to_parquet(OUT10/f'transfer_{cost}.parquet')
    pd.DataFrame(tests).to_csv(OUT10/'transfer_tests.csv',index=False)
    df=pd.DataFrame(rows)
    df.to_csv(OUT10/'transfer.csv',index=False)
    print(df.iloc[:,:8].round(5).to_string(index=False))
if __name__=='__main__':main()
