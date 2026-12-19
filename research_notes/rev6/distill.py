from core import *

def prepare():
    b,_,_=get_data()
    inputs=[];audit=[];sources={}
    for f in split_folds(b.index,CFG):
        tr=f.labeled('train',24)
        ids=f.labeled('test',24)
        drops=target(b)
        threshold=float(drops.iloc[tr].quantile(.9))
        y=(drops.iloc[ids].to_numpy()>=threshold).astype(float)
        prior=float((drops.iloc[tr]>=threshold).mean())
        must(f.val[-1]<ids[0] and ids[-1]+24==f.test[-1],'time boundary')
        qs=[]; hs=[]
        for seed in S['seeds']:
            tag=f'HGNN_s{seed}_f{f.number}.npz'
            for st in ['teacher','study2']:
                sources[st+'/'+tag]=sha(RUN/st/tag)
            with np.load(RUN/'teacher'/tag) as a,np.load(RUN/'study2'/tag) as info:
                j=ids-f.train[0]
                must(str(a['commit'])=='55621db' and (a['split'][j]=='test').all(),'Teacher split')
                must(np.array_equal(a['time'][j],b.index[ids].as_unit('ns').asi8+3600*10**9),'Teacher time')
                must(abs(float(info['threshold'])-threshold)<1e-7,'Training threshold changed')
                q=a['q_risk'][j].astype(float)
                must(np.all((q>=0)&(q<=1)),'Bad teacher')
                # Undo the class frequency weights of the balanced teacher loss.
                qs.append(q*prior/(q*prior+(1-q)*(1-prior)))
                h=torch.tensor(a['h_teacher'][j],dtype=torch.float32)
                hs.append(F.normalize(h-h.mean(0)))
        x=design(b,threshold).iloc[ids]
        inputs.append((x,y,np.mean(qs,axis=0),torch.stack(hs)))
        audit.append(dict(fold=f.number,teacher_fit_end=b.index[tr[-1]+24],validation_end=b.index[f.val[-1]],
            first_input=x.index[0],last_input=x.index[-1],last_outcome=b.index[ids[-1]+24],threshold=threshold,
            rows=len(y),prior=prior,event_rate=y.mean(),mean_teacher_probability=np.mean(qs)))
    pd.DataFrame(audit).to_csv(OUT/'splits.csv',index=False)
    return inputs,sources,threshold

def fit(blocks,dim,arm,seed):
    torch.manual_seed(500+seed)
    net=network(dim)
    opt=torch.optim.AdamW(net.parameters(),lr=S['lr'],weight_decay=1e-4)
    # Equal initialization and equal batches across arms, with per-fold time controls.
    gen=torch.Generator().manual_seed(seed+6100)
    shuffles=[torch.randperm(len(x),generator=gen) for x,*_ in blocks]
    for _ in range(S['epochs']):
        for k in torch.randperm(len(blocks)).tolist():
            x,y,q,h=blocks[k]
            for idx in torch.randperm(len(x)).split(S['batch']):
                shuffled=shuffles[k][idx]
                u=net['core'](x[idx]); logits=net['risk'](u).flatten()
                t=y[idx]
                if arm!='hard':
                    # smooth has the same target mean as distillation in each fold
                    soft=q.mean() if arm=='smooth' else q[shuffled if arm=='shuffle_all' else idx]
                    t=(1-S['soft_weight'])*t+S['soft_weight']*soft
                loss=F.binary_cross_entropy_with_logits(logits,t)
                if arm in ['full','shuffle_all','shuffle_hidden']:
                    # Teacher axes vary by seed/fold. Match pairwise similarities within a fold.
                    hx=h[:,idx if arm=='full' else shuffled]
                    pair=torch.bmm(hx,hx.transpose(1,2)).mean(0)
                    z=F.normalize(u-u.mean(0))
                    loss=loss+S['relational_weight']*F.mse_loss(z@z.T,pair)
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
    return net.eval()

def main():
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    MODELS.mkdir(exist_ok=True)
    must(not (D/'lock.json').exists(),'Frozen. Use a separate directory for retraining.')
    inputs,sources,threshold=prepare()
    x=pd.concat([a[0] for a in inputs])
    must(x.index.is_unique and x.index.is_monotonic_increasing,'duplicate times')
    mu=x.values.mean(0);sd=x.values.std(0).clip(1e-8)
    blocks=[(scale(v.values,mu,sd),torch.tensor(y,dtype=torch.float32),torch.tensor(q,dtype=torch.float32),h) for v,y,q,h in inputs]
    hashes={}
    for arm in ARMS:
        for seed in S['seeds']:
            net=fit(blocks,x.shape[1],arm,seed)
            dest=MODELS/f'{arm}_{seed}.pt'
            torch.save(dict(state=net.state_dict(),features=list(x.columns),mu=torch.tensor(mu),sd=torch.tensor(sd)),dest)
            hashes[dest.name]=sha(dest)
        print('trained',arm,len(hashes),flush=True)
    (OUT/'fit.json').write_text(json.dumps(dict(threshold=threshold,n=len(x),inputs=sources,models=hashes,protocol=sha(D/'protocol.json')),indent=2))
if __name__=='__main__':main()
