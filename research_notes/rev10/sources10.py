"""Separate fully funded spot accounts. Never shift funds from BTC to cover an alt loss."""
from student10 import *
from policy import latch
SYMS=['ETH','BNB','XRP','ADA']
def inputs():
    c={};vol={};checks={}
    for sym in SYMS:
        rows=[]
        for year in [2022,2024,2026]:
            path=ROOT/f'data/cache/p07_sources/{sym}_{year}.json'
            checks[path.name]=sha(path)
            rows.extend(json.loads(path.read_text()))
        idx=pd.to_datetime([q[0] for q in rows],unit='ms',utc=True)
        assert idx.equals(pd.date_range('2022-01-01',periods=len(idx),freq='D',tz='UTC'))
        assert all(q[6]-q[0]==86399999 for q in rows)
        c[sym]=pd.Series([float(q[4]) for q in rows],index=idx)
        vol[sym]=pd.Series([float(q[7]) for q in rows],index=idx)
    c=pd.DataFrame(c).loc[:'2026-10'];v=pd.DataFrame(vol).loc[c.index]
    assert (c>0).all().all() and (v>0).all().all()
    (OUT10/'source_hashes.json').write_text(json.dumps(checks,indent=2))
    return c,v
def signals(c,btc):
    r=np.log(c).diff();z=np.log(btc.loc[c.index]).diff()
    beta=r.rolling(60).cov(z).div(z.rolling(60).var(),axis=0).shift(1)
    score=(r-beta.mul(z,axis=0)).rolling(30).sum()
    weekly=(score.gt(0)&(score.rank(axis=1,ascending=False,method='first')<=2)&c.gt(c.rolling(100).mean())).astype(float)/2.
    momentum=weekly.loc[c.index.day_of_week==6].reindex(c.index).ffill().fillna(0)
    pullback=((c<c.shift().rolling(10).min())&(c>c.rolling(200).mean())).rolling(5).max().fillna(0)/4
    breakout=pd.DataFrame({k:latch(c[k]>c[k].shift().rolling(55).max(),c[k]<c[k].shift().rolling(20).min()) for k in c})/4
    return dict(relative=momentum,pullback=pullback,channel=breakout)
def execute(c,vol,w,impact,capital=200000/3):
    assert w.index.equals(c.index) and (w.sum(axis=1)<=1+1e-9).all()
    prices=c.to_numpy();turn=vol.to_numpy();goals=w.to_numpy()
    qty=np.zeros(4);cash=capital;eq=[];logs=[]
    ticks=np.array([.0001,.001,.1,.1])
    for i,day in enumerate(c.index):
        if i:
            prior=prices[i-1];fill=prices[i]
            tgt=goals[i-1] if i<len(c)-1 else np.zeros(4)
            nav=cash+qty@prior
            delta=tgt*nav/prior-qty
            delta[(tgt>0)&(abs(delta*prior/nav)<.05)]=0
            # Closing auction proxy with a full day of latency. Sell first; buys limited by cash.
            for j in np.argsort(delta):
                if delta[j]==0:continue
                sign=np.sign(delta[j])
                desired=min(abs(delta[j]),.001*turn[i-1,j]/prior[j])
                amount=fill[j]*(1+sign*impact)
                actual=min(desired,.001*turn[i,j]/amount,cash/(amount*1.001) if sign>0 else qty[j])
                units=math.floor(actual/ticks[j]+1e-10)*ticks[j]
                if units*amount<10:continue
                fee=units*amount*.001
                qty[j]+=sign*units;cash-=sign*units*amount+fee
                assert qty.min()>=-1e-8 and cash>=-1e-6
                logs.append([c.index[i-1],day,SYMS[j],sign,units,amount,fee,abs(amount-fill[j])*units,cash])
        eq.append(cash+qty@prices[i])
    log=pd.DataFrame(logs,columns='signal_day execution_day asset direction units price fee impact cash'.split())
    assert ((log.execution_day-log.signal_day)==pd.Timedelta(days=1)).all()
    return pd.Series(eq,index=c.index)/capital,log
def alpha(y,x):
    # Bootstrap both alpha and beta. Daily arithmetic alpha annualized in percentage points.
    def estimate(x,y):
        m=x.mean(axis=-1);n=y.mean(axis=-1)
        b=((x*y).mean(axis=-1)-m*n)/((x*x).mean(axis=-1)-m*m)
        return (n-m*b)*36500,b
    x=x.to_numpy();y=y.to_numpy();n=len(x);rng=np.random.default_rng(8211)
    a,b=estimate(x,y);series=[]
    for _ in range(50):
        ix=(rng.integers(0,n,(200,math.ceil(n/30),1))+np.arange(30))%n
        ix=ix.reshape(200,-1)[:,:n]
        series.extend(estimate(x[ix],y[ix])[0])
    lo,hi=np.quantile(series,[.025,.975])
    return dict(beta=b,annual_alpha=a,low=lo,high=hi)
def asret(e):return e/e.shift(1,fill_value=1)-1
def daily_stats(s):
    a=np.r_[1.,(1+s).cumprod().values]
    return dict(cum_return_pct=100*(a[-1]-1),cagr_pct=100*(a[-1]**(365/len(s))-1),sharpe=s.mean()*np.sqrt(365)/s.std(),
        sortino=s.mean()*np.sqrt(365)/np.sqrt(np.mean(np.minimum(0,s)**2)),mdd_pct=100*(a/np.maximum.accumulate(a)-1).min())
def main():
    check()
    b,frame,prices=get_data()
    btc=prices.resample('D').last()
    c,vol=inputs();rules=signals(c,btc)
    for stop in ('2024-02-01','2025-08-20','2026-06-10'):
        sub=signals(c.loc[:stop],btc.loc[:stop])
        for name in rules:pd.testing.assert_frame_equal(rules[name].loc[:stop],sub[name],check_exact=True)
    rows=[];logs=[]
    xf=hourly_features(pd.concat([b[kd.COLS],frame[kd.COLS]])).loc[frame.index].values
    w=base(prices,frame);pol=load_policy('kd')
    for tag,end in [('long','2026-10'),('short','2024-07')]:
        f=frame.loc[:end]
        days=f.index[f.index.hour==0]
        for scenario,impact in [('normal',.001),('stress',.002)]:
            run=simulate(f,w.loc[f.index],xf[:len(f)],pol,impact*.6,True,capital=800000.)
            core=daily(pd.Series(run['r'],index=f.index))
            assert core.index.equals(days)
            btc_ret=btc.pct_change().loc[days]
            nav=pd.DataFrame(index=days)
            for key,ruleset in rules.items():
                nav[key],log=execute(c.loc[days],vol.loc[days],ruleset.loc[days],impact)
                logs.append(log.assign(window=tag,cost=scenario,arm=key))
            nav['secondary']=nav.mean(axis=1)
            nav['core']=(1+core).cumprod()
            nav['combined']=.8*nav.core+.2*nav.secondary
            nav.to_csv(OUT10/f'nav_{tag}_{scenario}.csv')
            # Drop all BTC return contributions in the best merged BTC episode, leaving other assets untouched.
            groups=run['groups']
            windows=[]
            for g in np.unique(groups[groups>0]):
                z=np.flatnonzero(groups==g)
                if windows and z[0]-windows[-1][1]-1<=168:windows[-1][1]=z[-1]
                else:windows.append([z[0],z[-1]])
            z=np.log1p(run['r']);i,j=max(windows,key=lambda ij:z[ij[0]:ij[1]+1].sum())
            z[i:j+1]=0
            no_best=np.exp(z.sum())
            for name in nav:
                v=asret(nav[name])
                residual=100*((.8*no_best+.2*nav.secondary.iloc[-1] if name=='combined' else no_best if name=='core' else nav[name].iloc[-1])-1)
                rows.append(dict(window=tag,cost=scenario,arm=name,corr_core=v.corr(core),corr_btc=v.corr(btc_ret),**daily_stats(v),
                             **alpha(v,btc_ret),**tail(v),without_top_BTC=residual))
    pd.concat(logs,ignore_index=True).to_csv(OUT10/'alt_ledger.csv',index=False)
    df=pd.DataFrame(rows);df.to_csv(OUT10/'secondary.csv',index=False)
    print(df.query('cost=="normal"')[['window','arm','cum_return_pct','sharpe','mdd_pct','corr_core','beta','low','high','effective30','top30_share','no90','without_top_BTC']].round(4).to_string(index=False))
if __name__=='__main__':main()
