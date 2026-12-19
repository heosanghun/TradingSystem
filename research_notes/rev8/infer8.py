"""Compare archived, matched architecture checkpoints and training losses."""
from common8 import *
def main():
    import torch
    check7()
    from ts.study3.student_model import Student1DCNN
    torch.set_num_threads(2)
    b,later,prices=get_data()
    later=later.loc[:'2024-07']
    paper=b.loc['2021-10-01':]
    old=pd.read_parquet(PREV/'results/scores.parquet').query("split=='test'").pivot(index='time',columns='seed',values='z')
    xs=[];ys=[];checks=[];weights={};marks=[]
    for m in pd.date_range(paper.index[0],later.index[-1],freq='MS'):
        mo=m.strftime('%Y-%m')
        if m<paper.index[0]: continue
        if m<later.index[0]:
            p=REV/f'data/cache/seconds/binance_vision/{mo}.npz'
            with np.load(p) as z:
                w=z['windows'][:,0]
                ends=z['ends'][:,0]
                require(np.array_equal(ends,3600*np.arange(1,len(w)+1)),'window alignment')
                xs.append(w)
            marks.append([mo,sha(p),'rev3 cache'])
        else:
            p=D/f'market/{mo}.npz'
            with np.load(p) as z:
                require(int(z['missing'])==0,'missing seconds')
                rows=later.loc[mo]
                np.testing.assert_allclose(z['close'],rows.close,rtol=0,atol=1e-7)
                np.testing.assert_allclose(z['minute'][:,:,0].sum(1),rows.volume,rtol=0,atol=1e-7)
                ys.append(z['windows'])
                marks.append([mo,sha(p),str(z['sha'])])
    X=np.concatenate(xs+ys)
    index=paper.index.append(later.index)
    require(index.equals(pd.date_range(index[0],index[-1],freq='h',tz='UTC')) and len(index)==len(X),'clock')
    pred=pd.DataFrame(index=index)
    for f in split_folds(b.index,CFG):
        require(f.train[-1]<f.val[0] and f.val[-1]<f.test[0],'future fold')
        ids=b.index[f.test]
        if f.number==9: ids=ids.append(later.index)
        sel=index.get_indexer(ids)
        require(sel.min()>=0,'unmatched')
        ref=None
        for s in range(3):
            for k in range(5):
                name=f'S{k}_s{s}_f{f.number}'
                path=RUN/f'study3/{name}.npz'
                net=Student1DCNN(input_dim=6,llm_dim=128)
                net.load_state_dict(torch.load(path.with_suffix('.pt'),map_location='cpu',weights_only=True),strict=True)
                net.eval()
                loss=json.loads(path.with_suffix('.json').read_text())
                require(all((row['policy_loss']!=0)==(k in (1,3,4)) and (row['reasoning_loss']!=0)==(k in (2,3,4)) for row in loss),name+' loss')
                with np.load(path) as z:
                    require(str(z['commit'])=='55621db','commit')
                    stats=np.r_[z['mean'].ravel(),z['std'].ravel()]
                    if ref is None:ref=stats
                    np.testing.assert_array_equal(ref,stats)
                    normalized=((X[sel]-z['mean'][0])/z['std'][0]).astype('float32')
                with torch.inference_mode():
                    signal=np.concatenate([net.act_online(batch)[1].numpy() for batch in torch.from_numpy(normalized).split(256)])@A
                pred.loc[ids,f'S{k}_s{s}']=signal
                weights[name]=[sha(path.with_suffix(ext)) for ext in ('.pt','.npz','.json')]
        print('verified fold',f.number,flush=True)
    require(np.isfinite(pred.values).all() and len(weights)==135,'incomplete')
    diff=np.abs(pred[['S3_s0','S3_s1','S3_s2']].values-pd.read_parquet(OUT/'pred.parquet').values).max()
    require(diff<1e-6,'S3 mismatch')
    pred.to_parquet(RES/'scores.parquet')
    (RES/'inference.json').write_text(json.dumps(dict(sources=marks,weights=weights,maxdiff=diff,scores=sha(RES/'scores.parquet')),indent=2))
    print('verified',pred.shape,diff)
if __name__=='__main__':main()
