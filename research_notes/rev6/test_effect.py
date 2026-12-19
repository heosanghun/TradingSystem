from core import *

def statistics(df,key,block):
    trading=key=='sharpe'
    x=df[ARMS].to_numpy()
    n=len(x)
    if trading:
        must(n%24==0,'Incomplete evaluation day')
        x=np.c_[x,x*x].reshape(n//24,24,-1).sum(axis=1)
    def transform(sums):
        if not trading:return sums/n
        a,q=np.split(sums,2,axis=-1)
        sd=np.sqrt(np.maximum(0,(q-a*a/n)/(n-1)))
        return np.divide(a/n*np.sqrt(8760),sd,out=np.full_like(a,np.nan),where=sd>1e-12)
    point=transform(x.sum(axis=0))
    rng=np.random.default_rng(20261219+block)
    k=len(x)
    lengths=np.minimum(block,k-np.arange(0,k,block))
    starts=rng.integers(0,k,(5000,len(lengths)))
    cumul=np.vstack([np.zeros(x.shape[1]),np.cumsum(np.vstack([x,x]),axis=0)])
    values=transform((cumul[starts+lengths]-cumul[starts]).sum(axis=1))
    results=[]
    for a,b in P['comparisons']:
        i,j=ARMS.index(a),ARMS.index(b)
        sign=1 if trading else -1
        gain=sign*(point[i]-point[j]);samples=sign*(values[:,i]-values[:,j])
        samples=samples[np.isfinite(samples)]
        if len(samples)>=4750 and np.isfinite(gain):
            lo,hi=np.quantile(samples,[.025,.975])
            p=(1+np.sum(abs(samples-gain)>=abs(gain)))/(len(samples)+1)
        else:lo,hi,p=np.nan,np.nan,1.
        results.append(dict(metric=key,days=block,model=a,control=b,gain=gain,low=lo,high=hi,valid=len(samples),p=p))
    bound=0
    for index,row in enumerate(sorted(results,key=lambda z:z['p'])):
        bound=max(bound,min(1,row['p']*(len(results)-index)))
        row['holm']=bound
        row['positive']=bool(row['low']>0 and bound<.05)
    return results

def evaluate(prices,frame,probs,cutoff,folder):
    folder.mkdir(parents=True,exist_ok=True)
    yy=target(frame).reindex(probs.index)
    must(yy.isna().sum()==1 and pd.isna(yy.iloc[-1]),'unexpected label gap')
    y=(yy.dropna()>=cutoff).astype(int)
    y.name='event'
    pred=probs.loc[y.index]
    daily=pred.sub(y,axis=0).pow(2)
    pd.concat([pred,yy.rename('drawdown').loc[y.index],y],axis=1).to_csv(folder/'daily.csv')
    metrics=[];net={};decisions={}
    for name,w in strategy(prices,frame,probs):
        m,bt=score(frame,w)
        net[name]=bt.bar_net_returns;decisions[name]=w
        m.update(model=name,mean_weight=w.mean(),observations=len(y),events=int(y.sum()))
        if name in ARMS:
            m.update(brier=daily[name].mean(),mean_probability=pred[name].mean())
        metrics.append(m)
    hourly=pd.DataFrame(net,index=frame.index)
    hourly.to_parquet(folder/'net.parquet')
    pd.DataFrame(decisions,index=frame.index).to_parquet(folder/'decisions.parquet')
    m=pd.DataFrame(metrics).set_index('model')
    m.to_csv(folder/'metrics.csv')
    tests=pd.DataFrame([r for b in (30,7) for key,x in [('brier',daily),('sharpe',hourly)]
                        for r in statistics(x,key,b)])
    tests.to_csv(folder/'comparisons.csv',index=False)
    print(m[['brier','events','cum_return_pct','sharpe','sortino','mdd_pct','mean_weight']].round(6).to_string())
    print(tests.query('days==30').round(6).to_string(index=False))
    return m,tests
def main():
    torch.set_num_threads(2)
    b,later,prices=get_data()
    checkbars(later)
    cut=json.loads((OUT/'fit.json').read_text())['threshold']
    hist=pd.concat([b[COLS],later[COLS]])
    x=design(hist,cut).loc[later.index[later.index.hour==23]]
    p=predict(x)
    print('Threshold',cut,'completed days',len(p)-1)
    evaluate(prices,later,p,cut,OUT/'replay')
if __name__=='__main__': main()
