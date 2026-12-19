"""Audit of the selected historical configuration. No fitting, no live orders."""
from mix import make
from tempered import target
from engine import *

def paired(x,y):
    # Paired, circular blocks of 30 days, resampled 5,000 times.
    n=len(x)
    d=n//24
    rng=np.random.default_rng(7061)
    ix=(rng.integers(0,d,(5000,math.ceil(d/30),1))+np.arange(30))%d
    ix=ix.reshape(5000,-1)[:,:d]
    def stat(r):
        def tot(a):return a.reshape(d,24).sum(1)[ix].sum(1)
        m=tot(r)/n
        sd=np.sqrt((tot(r*r)-n*m*m)/(n-1))
        return np.array([100*np.expm1(tot(np.log1p(r))),np.sqrt(8760)*m/np.where(sd>0,sd,np.nan)])
    return np.nanpercentile(stat(x)-stat(y),[2.5,50,97.5],axis=1).tolist()

def audit(half):
    tag='half' if half else 'mix'
    name='half_s3' if half else 'votes12_equal'
    policy=target if half else lambda prices,index,s:make(prices,index,s).votes12_equal
    prices,sets=market()
    pred=pd.read_parquet(OUT/'pred.parquet').mean(axis=1)
    report={};rows=[];episodes=[]
    for period,(f,tape) in sets.items():
        idx=f.index
        s=pred.loc[idx]
        w=policy(prices,idx,s)
        stored=pd.read_parquet(OUT/f'{period}_{tag}_targets.parquet')[name]
        pd.testing.assert_series_equal(w,stored,check_exact=True,check_freq=False)
        cuts=sorted(set([len(idx)//6,len(idx)//2,len(idx)-243,int(np.argmax(w))+1]))
        for end in cuts:
            short=idx[:end]
            v=policy(prices.loc[:short[-1]],short,s.loc[short])
            pd.testing.assert_series_equal(w.loc[short],v,check_exact=True)
        m,r,log=replay(f,tape,w,record=True,continuous=True)
        np.testing.assert_array_equal(r,pd.read_parquet(OUT/f'{period}_{tag}_returns.parquet')[name])
        disk=pd.read_csv(OUT/f'{period}_{name}_trades.csv')
        pd.testing.assert_frame_equal(log,disk,check_exact=False,atol=1e-8,rtol=1e-10)
        lag=(pd.to_datetime(log['fill'],utc=True)-pd.to_datetime(log.signal_hour_open,utc=True)).dt.total_seconds()/60-60
        assert lag.min()>=1 and lag.max()<=59
        assert (log.qty<=.05*log.market_btc+1e-9).all() and (log.qty*log.price<=50000+1e-7).all()
        np.testing.assert_allclose(log.cash,1e6-(log.qty*log.price*log.direction+log.fee).cumsum(),atol=1e-6)
        np.testing.assert_allclose(log.balance,(log.qty*log.direction).cumsum(),atol=1e-8)
        np.testing.assert_allclose(log.price,log.vwap*(1+log.direction*.0003),rtol=1e-10)
        alt=make(prices,idx,s*0).votes12_equal
        for sc in ['base','standard','stress']:
            a,_,_=replay(f,tape,alt,sc,continuous=True)
            rows.append(dict(period=period,model='mix_without_S3',scenario=sc,**a))
        ref=pd.read_parquet(OUT/f'{period}_returns.parquet').reference.to_numpy()
        report[period]=dict(target_prefix_checks=cuts,child_fills=len(log),min_delay_minutes=float(lag.min()),max_delay_minutes=float(lag.max()),
            paired_95_cum_pp_and_sharpe_vs_reference=paired(r,ref))
        groups=((w>0)&(w.shift(1,fill_value=0)==0)).cumsum().shift(1,fill_value=0)
        for g in range(1,int(groups.max())+1):
            sel=groups==g
            active=idx[sel & ((w.shift(1,fill_value=0)>0)|(w.shift(2,fill_value=0)>0))]
            if not len(active):continue
            episodes.append(dict(period=period,episode=g,start=active[0],end=active[-1],
              episode_pct=100*(np.prod(1+r[sel])-1),without_pct=metrics(np.where(sel,0.,r))['cum_return_pct']))
        print(period,report[period],flush=True)
    df=pd.concat([pd.read_csv(OUT/'experiments.csv').query('model in ["reference","blend7_30_0.35_gate"]'),
        pd.read_csv(OUT/'mix.csv').query('model=="votes12_equal"'),pd.read_csv(OUT/'half.csv'),pd.DataFrame(rows)],ignore_index=True)
    df['cleared']=[sum(row[k]>v for k,v in SPEC['goal'].items()) if row.period=='paper' else np.nan for _,row in df.iterrows()]
    df.to_csv(OUT/'summary.csv',index=False)
    pd.DataFrame(episodes).to_csv(OUT/f'{tag}_episodes.csv',index=False)
    report['sha256']={p.name:sha(p) for p in [*sorted(D.glob('*.py')),D/'spec.json',OUT/'pred.parquet',OUT/'summary.csv',OUT/f'paper_{tag}_targets.parquet',OUT/f'paper_{name}_trades.csv']}
    (OUT/f'{tag}_verification.json').write_text(json.dumps(report,indent=2))
    print('passed')
if __name__=='__main__':
    audit(False)
    audit(True)
