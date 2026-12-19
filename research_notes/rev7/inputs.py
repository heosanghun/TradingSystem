"""Historical model replay. Only locked, dated S3 weights; no new model fitting."""
from pathlib import Path
import numpy as np, pandas as pd, json, sys, hashlib
D=Path(__file__).resolve().parent
OUT=D/'results'
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(D.parent/'rev5'))
from shared import ROOT,PREV,RUN,REV,A,split_folds,CFG,sha,get_data,reference,size
SPEC=json.loads((D/'spec.json').read_text())
def require(ok,msg):
    if not ok:raise ValueError(msg)
def main():
    import torch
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
    pred=pd.DataFrame(index=index,columns=range(3),dtype=float)
    for f in split_folds(b.index,CFG):
        require(f.train[-1]<f.val[0] and f.val[-1]<f.test[0],'future fold')
        ids=b.index[f.test]
        if f.number==9:ids=ids.append(later.index)
        sel=index.get_indexer(ids)
        require(sel.min()>=0,'unmatched')
        for s in range(3):
            path=RUN/f'study3/S3_s{s}_f{f.number}.npz'
            net=Student1DCNN(input_dim=6,llm_dim=128)
            net.load_state_dict(torch.load(path.with_suffix('.pt'),map_location='cpu',weights_only=True))
            net.eval()
            with np.load(path) as z:
                require(str(z['commit'])=='55621db','commit')
                normalized=((X[sel]-z['mean'][0])/z['std'][0]).astype('float32')
            with torch.inference_mode():
                signal=np.concatenate([net.act_online(batch)[1].numpy() for batch in torch.from_numpy(normalized).split(256)])@A
            pred.loc[ids,s]=signal
            weights[path.name]=[sha(path),sha(path.with_suffix('.pt'))]
        checks.append(dict(fold=f.number,fit_end=str(b.index[f.train[-1]]),selection_end=str(b.index[f.val[-1]]),start=str(ids[0]),last=str(ids[-1])))
    err=float(np.max(abs(old.to_numpy()-pred.loc[old.index].to_numpy())))
    require(err<1e-5 and np.isfinite(pred.values).all(),'Model mismatch')
    pred.columns=['s0','s1','s2']
    pred.to_parquet(OUT/'pred.parquet')
    data=dict(model_files=weights,inputs=marks,clock=checks,max_abs_prediction_change=err,rows=len(index))
    (OUT/'inputs.json').write_text(json.dumps(data,indent=2))
    print('S3 verified',len(index),err,len(weights))
if __name__=='__main__':main()
