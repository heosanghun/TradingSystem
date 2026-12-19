"""Post-hoc matched controls for all-market training. No selection of seeds."""
from student10 import *
from evaluate10 import inference
def supplementary():
    check()
    blocks,cols=build_training()
    torch.use_deterministic_algorithms(True)
    hashes=json.loads((OUT10/'model_hashes.json').read_text())
    for arm in ['hard','permuted','shifted']:
        xx=[];yy=[];zz=[];qq=[];lens=[]
        for a,t,y,q,m in blocks:
            m=np.ones(len(m),dtype=bool)
            xx.append(a[m]);yy.append(t[m]);zz.append(y[m]);qq.append(q[m]);lens.append(int(m.sum()))
        X=np.vstack(xx);mu=X.mean(0);std=X.std(0).clip(1e-7)
        # Same market comparator as the pre-specified secondary arm.
        X[:,-5:]=0;mu[-5:]=0;std[-5:]=1
        x=kd.scale(X,mu,std)
        t=torch.tensor(np.concatenate(yy)/.03,dtype=torch.float32)
        y=torch.tensor(np.concatenate(zz),dtype=torch.float32)
        for seed in range(3):
            rng=np.random.default_rng(513+seed)
            def change(q):
                if arm=='permuted':return rng.permutation(q)
                if arm=='shifted':return np.roll(q,len(q)//2)
                return q
            soft=torch.tensor(np.concatenate([change(q) for q in qq]),dtype=torch.float32)
            target_y=y if arm=='hard' else .5*(y+soft)
            torch.manual_seed(990+seed)
            net=Student(x.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
            for epoch in range(12):
                for ix in torch.randperm(len(t)).split(128):
                    out=net(x[ix])
                    value=F.smooth_l1_loss(out[:,0],t[ix])
                    loss=value+.5*F.binary_cross_entropy_with_logits(out[:,1],target_y[ix])
                    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
            dest=MOD/f'market_{arm}_{seed}.pt'
            torch.save(dict(weights=net.state_dict(),mu=torch.tensor(mu),std=torch.tensor(std),cols=cols),dest)
            hashes[dest.name]=sha(dest)
        print(arm,len(x),flush=True)
    (OUT10/'model_hashes.json').write_text(json.dumps(hashes,indent=2))

def main():
    supplementary()
    b,f,prices=get_data()
    base_w=base(prices,f)
    xx=hourly_features(pd.concat([b[kd.COLS],f[kd.COLS]])).loc[f.index].values
    summary=[];tests=[]
    for mode,imp in [('normal',.0006),('stress',.0012)]:
        panel=pd.DataFrame(index=f.index)
        for arm in ('kd','hard','permuted','shifted'):
            fn=load_policy('market' if arm=='kd' else 'market_'+arm)
            def infer(a):
                row=a.copy();row[-5:]=0.
                return fn(row)
            s=simulate(f,base_w,xx,infer,imp,True)
            panel[arm]=s['r']
            if arm=='kd':np.testing.assert_array_equal(s['r'],pd.read_parquet(OUT10/f'{mode}_hourly.parquet').market.values)
            summary.append(dict(mode=mode,model=arm,**stat(s['r'])))
        tests+=inference(panel,mode)
    df=pd.DataFrame(summary);df.to_csv(OUT10/'market_only.csv',index=False)
    tab=pd.DataFrame(tests);tab.to_csv(OUT10/'market_tests.csv',index=False)
    print(df.round(5).to_string(index=False));print(tab.query("cost=='normal' and block==30").round(5).to_string(index=False))
if __name__=='__main__':main()
