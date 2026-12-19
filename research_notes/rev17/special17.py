"""Panel training on settled outcomes only. Predict each complete 48h cycle at its first close."""
from engine17 import *
from sklearn.ensemble import ExtraTreesRegressor
ASSETS='eth bnb sol ada xrp ltc link doge bch dot trx etc atom eos xlm aave avax fil uni'.split()
STEP=np.array([.0001,.001,.01,.1,.1,.001,.01,1,.001,.01,1,.01,.01,.1,1,.001,.01,.01,.01])
ALT=R17/'panel';ALT.mkdir(exist_ok=True)
def features(close,q,taker):
    values=[];returns=pd.DataFrame(np.log(close)).diff()
    p=pd.DataFrame(close)
    for lag in (1,6,24,72,168,720):
        f=np.log(p/p.shift(lag))
        values.extend([f.values,f.sub(f.median(axis=1),axis=0).values])
    for n in [24,168,720]:
        values.extend([returns.rolling(n).std().values,(p/p.rolling(n).max()-1).values])
    q=pd.DataFrame(q)
    values.extend([(pd.DataFrame(taker).rolling(24).sum()/q.rolling(24).sum()).fillna(.5).values,
                (np.log1p(q.rolling(24).mean())-np.log1p(q.rolling(168).mean())).values])
    return np.stack(values,axis=-1)
def read17():
    ix=pd.date_range('2020-11-01','2023-12-31 23:00',freq='h',tz='UTC')
    paths=[];raw=[]
    for a in ASSETS:
        p=HOME17.parents[1]/'data/cache'/f'{a}usdt_1h_20200725_20231231.parquet'
        b=pd.read_parquet(p);assert b.index.is_unique and b.index.is_monotonic_increasing
        b=b.reindex(ix)
        assert list(b.close.loc['2021-10':].dropna().index.difference(ix))==[]
        assert b.loc['2021-10':].close.isna().sum()==1 and pd.isna(b.close.loc['2023-03-24 13:00'])
        raw.append(b);paths.append([a,sha(p)])
    def join(k):return np.column_stack([b[k].ffill() if k=='close' else b[k].fillna(0.) for b in raw])
    c=join('close');q=join('quote_volume');v=join('volume');t=join('taker_buy_quote_vol')
    assert np.isfinite(c).all() and c.min()>0
    pd.DataFrame(paths,columns=['symbol','sha']).to_csv(ALT/'inputs.csv',index=False)
    return ix,c,q,v,t
def train():
    verify17()
    ix,c,q,v,t=read17()
    x=features(c,q,t)
    for j in (11600,22000):np.testing.assert_array_equal(features(c[:j],q[:j],t[:j]),x[:j])
    start=ix.get_loc('2021-10-01 00:00')
    # All scheduled cohorts are fixed before observing any subsequent price or execution.
    cohort=np.arange(start,len(ix)-47,48)
    assert len(cohort)==411
    marks=np.arange(744,len(ix)-47,12)
    price=np.divide(q,v,out=np.full_like(q,np.nan),where=v>0)
    sig=np.maximum(.01,x[marks,:,12]*np.sqrt(24))
    edge=price[marks+26]/price[marks+2]*(1-.0006)*(1-.001)/((1+.0006)*(1+.001))-1
    # Volatility-scaled bounded labels, not official net returns. Funded evaluation is separate.
    y=np.tanh(edge/sig)
    valid=np.isfinite(y)&(q[marks+2]>1e6)&(q[marks+26]>1e6)
    TT=np.repeat(marks,len(ASSETS));AA=np.tile(np.arange(len(ASSETS)),len(marks))
    XX=x[marks].reshape(-1,x.shape[-1]);YY=y.ravel()
    assert np.isfinite(XX).all()
    pred={arm:np.full((len(cohort),len(ASSETS)),np.nan) for arm in ['teacher','pooled','kd','hard','permuted','shifted']}
    rows=[]
    for date in pd.date_range(ix[start],ix[-1],freq='QS'):
        cut=ix.get_loc(date);ids=np.flatnonzero((TT+26<cut)&valid.ravel())
        take=(cohort>=cut)&(ix[cohort]<date+pd.DateOffset(months=3))
        X=XX[ids];Y=YY[ids];A=AA[ids]
        xt=x[cohort[take]].reshape(-1,x.shape[-1]);at=np.tile(np.arange(len(ASSETS)),take.sum())
        assert (ix[TT[ids]+26]+pd.Timedelta(hours=1)<=date).all()
        def model(n,depth,leaf,seed):
            return ExtraTreesRegressor(n_estimators=n,max_depth=depth,min_samples_leaf=leaf,random_state=seed,n_jobs=2,max_features=.75)
        pool=model(48,10,32,417).fit(X,Y)
        p=pool.predict(X);out=pool.predict(xt);pooled=p.copy()
        pred['pooled'][take]=out.reshape(-1,len(ASSETS))
        for a in range(len(ASSETS)):
            sel=A==a;test=at==a
            expert=model(16,7,18,447+a).fit(X[sel],Y[sel])
            p[sel]=.6*p[sel]+.4*expert.predict(X[sel])
            out[test]=.6*out[test]+.4*expert.predict(xt[test])
        pred['teacher'][take]=out.reshape(-1,len(ASSETS))
        roll=p.copy();perm=p.copy();rng=np.random.default_rng(917)
        for a in range(len(ASSETS)):
            sel=A==a;roll[sel]=np.roll(p[sel],int(sel.sum())//2);perm[sel]=rng.permutation(p[sel])
        for arm,y0 in [('kd',p),('hard',Y),('permuted',perm),('shifted',roll)]:
            m=model(24,6,24,321).fit(X,y0)
            pred[arm][take]=m.predict(xt).reshape(-1,len(ASSETS))
        rows.append([date,ix[TT[ids].max()+26]+pd.Timedelta(hours=1),len(ids),take.sum()])
        print(date,len(ids),flush=True)
    assert all(np.isfinite(a).all() for a in pred.values())
    pd.DataFrame(rows,columns='cut last_settled n cohorts'.split()).to_csv(ALT/'folds.csv',index=False)
    np.savez_compressed(ALT/'scores.npz',cohort=cohort,**pred)
if __name__=='__main__':train()
