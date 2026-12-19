"""Independent checkpoint reloads, causal checks and trade concentration."""
from train import *
def main():
    torch.set_num_threads(2)
    b,later,prices=get_data()
    cols=['open','high','low','close','volume']
    candles=pd.concat([b[cols],later[cols]])
    X=features(candles)
    m=json.loads((OUT/'manifest.json').read_text())
    assert list(X.columns)==m['columns'] and len(m['models'])==108
    assert sha(HERE/'train.py')==m['train'] and sha(HERE/'shared.py')==m['shared'] and sha(HERE/'plan.json')==m['plan']
    pr=pd.read_parquet(OUT/'predictions.parquet')
    err=[]
    for f in split_folds(b.index,CFG):
        for seed in PLAN['seeds']:
            part=pr[(pr.fold==f.number)&(pr.seed==seed)]
            assert sha(RUN/f'teacher/HGNN_s{seed}_f{f.number}.npz')==m['source'][f'HGNN_s{seed}_f{f.number}.npz']
            x=X.loc[part.time].to_numpy()
            for k in PLAN['losses']:
                path=HERE/'models'/f'{k}_f{f.number}_s{seed}.pt'
                assert sha(path)==m['models'][path.name]
                ck=torch.load(path,weights_only=True,map_location='cpu')
                assert pd.Timestamp(ck['train_end'])<part.time.min()
                net=student(x.shape[1])
                net.load_state_dict(ck['state'])
                y=predict(net.eval(),transform(x,ck['mu'].numpy(),ck['sd'].numpy()))
                err.append(float(np.max(np.abs(y-part[k]))))
    assert len(err)==108 and max(err)<1e-6
    checks=0;episodes=[];exposure=[]
    for period,df in [('paper',b.loc['2021-10-01':]),('reused',later)]:
        path=pd.read_parquet(OUT/f'{period}_path.parquet')
        w=reference(prices,df.index)
        a=pr[pr.time.between(df.index[0],df.index[-1])].groupby('time').full.mean()
        assert a.index.equals(df.index)
        v=size(w,a)
        np.testing.assert_allclose(v,path.full_decision,rtol=0,atol=2e-7)
        for i in (503,5371,len(df)-600):
            time=df.index[i]
            np.testing.assert_allclose(features(candles.loc[:time]).iloc[-1],X.loc[time],rtol=1e-8)
            u=reference(prices.loc[:time],df.index[:i+1])
            assert np.array_equal(w[:i+1],u)
            np.testing.assert_allclose(size(u,a.iloc[:i+1]),v[:i+1],rtol=0,atol=1e-10)
            checks+=1
        # Retrospective equal-exposure control. Never used for sizing the forward strategy.
        matched=w*(v.sum()/w.sum())
        for name,arr in [('fixed',w),('equal_mean_diagnostic',matched),('full',v)]:
            row,bt=score(df,arr)
            exposure.append(dict(period=period,model=name,mean_weight=arr.mean(),**row))
        gid=np.cumsum((w>0)&(np.r_[0.,w[:-1]]==0))
        for g in np.unique(gid[gid>0]):
            here=gid==g
            r=path.fixed.to_numpy()
            omitted=np.where(here,0,r)
            episodes.append(dict(period=period,entry=df.index[here][0],last_positive=df.index[here&(w>0)][-1],
                episode_pct=(np.prod(1+r[here])-1)*100,omit_pct=(np.prod(1+omitted)-1)*100,
                omit_sr=omitted.mean()/omitted.std(ddof=1)*np.sqrt(8760)))
    pd.DataFrame(episodes).to_csv(OUT/'episodes.csv',index=False)
    pd.DataFrame(exposure).to_csv(OUT/'exposure.csv',index=False)
    result=dict(reloaded=len(err),max_error=max(err),prefix_checks=checks,episodes=len(episodes))
    print(result)
    (OUT/'verification.json').write_text(json.dumps(result,indent=2))
    print(pd.DataFrame(exposure)[['period','model','mean_weight','cum_return_pct','sharpe','mdd_pct']].round(4).to_string(index=False))
    print(pd.DataFrame(episodes).iloc[:6].to_string(index=False))
if __name__=='__main__':main()
