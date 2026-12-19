"""Fixed retrospective comparisons, including negative and null controls."""
from overlay import *
sys.path.insert(0,str(SEVEN.parent))
from rev7.verify import paired
def diagnostics(r,w):
    log=np.log1p(r)
    cum=np.r_[0.,np.cumsum(log)]
    def drop(n):
        best=np.max(cum[n:]-cum[:-n])
        return 100*np.expm1(cum[-1]-best)
    groups=((w>0)&(w.shift(1,fill_value=0)==0)).cumsum().shift(1,fill_value=0)
    episode=np.bincount(groups.to_numpy(),weights=log)
    return dict(no_best_entry=100*np.expm1(cum[-1]-episode.max()),no_best_90d=drop(2160),no_best_30d=drop(720))
def main():
    check7()
    plan=json.loads((RES/'selection.json').read_text())
    for k,v in plan['hashes'].items(): require(sha(HERE/k)==v,'changed '+k)
    require(sha(RES/'scores.parquet')==json.loads((RES/'inference.json').read_text())['scores'],'changed inference')
    pred=pd.read_parquet(RES/'scores.parquet')
    prices,sets=market()
    rows=[];boot=[];audits=[]
    for period,(f,tape) in sets.items():
        idx=f.index
        p=pred.loc[idx]
        null=p.iloc[:,0]*0
        z={f'S{k}':p[[f'S{k}_s{i}' for i in range(3)]].mean(axis=1) for k in range(5)}
        z['off']=null
        untrimmed=target(prices,idx,null)
        from mix import adjusted,envelopes
        day=adjusted(envelopes(prices,idx)[['reference']],null).reference.reindex(idx).ffill().fillna(0)
        rolling=2*untrimmed-day
        sleeve=extra(prices,idx,untrimmed,null,plan['chosen'])
        streams=pd.DataFrame(index=idx);goals=pd.DataFrame(index=idx)
        for model,s in z.items():
            mult=(1+.5*s.rolling(24).mean().clip(-1,0)).fillna(0)
            baseline=(day*mult.loc[idx.hour==23].reindex(idx).ffill().fillna(0)+rolling*mult)/2
            baseline=baseline.clip(0.,1.)
            if model in ('S3','S0'):
                np.testing.assert_allclose(baseline,target(prices,idx,s),rtol=0,atol=1e-14)
            for arm,w in [('rev7',baseline),('rev8',baseline+sleeve*mult)]:
                key=arm+'_'+model
                goals[key]=w
                if arm=='rev8' and model=='S3':
                    for i in (len(idx)//4,len(idx)//2,len(idx)-489):
                        cut=idx[:i];c=prices.loc[:cut[-1]];y=s.loc[cut]
                        short=target(c,cut,y)+extra(c,cut,target(c,cut,y*0),y,plan['chosen'])
                        np.testing.assert_allclose(short,w.loc[cut],rtol=0,atol=1e-14)
                        audits.append([period,i])
                for sc in ('base','standard','stress'):
                    m,r,log=replay(f,tape,w,sc,record=True,continuous=True)
                    lag=(pd.to_datetime(log['fill'],utc=True)-pd.to_datetime(log.signal_hour_open,utc=True)).dt.total_seconds()/60-60
                    assert lag.min()>=(5 if sc=='stress' else 1) and lag.max()<=59
                    assert (log.qty<=(.025 if sc=='stress' else .05)*log.market_btc+1e-8).all()
                    np.testing.assert_allclose(log.cash,1e6-(log.qty*log.price*log.direction+log.fee).cumsum(),atol=1e-6)
                    np.testing.assert_allclose(log.balance,(log.qty*log.direction).cumsum(),atol=1e-8)
                    rows.append(dict(period=period,arm=arm,model=model,scenario=sc,**m,**diagnostics(r,w),
                           cleared=sum(m[k]>v for k,v in SPEC['goal'].items()) if period=='paper' else None))
                    if sc=='base':
                        streams[key]=r
                        if model=='S3':
                            log.to_csv(RES/f'{period}_{arm}_trades.csv',index=False)
                            if arm=='rev7':np.testing.assert_allclose(r,pd.read_parquet(OUT/f'{period}_half_returns.parquet').half_s3,rtol=0,atol=1e-12)
        for arm in ('rev7','rev8'):
            for ref in ['S0','S4','S1','S2','off']+(['prev'] if arm=='rev8' else []):
                a=streams[arm+'_S3'].values
                b=streams['rev7_S3' if ref=='prev' else arm+'_'+ref].values
                q=paired(a,b)
                boot.append(dict(period=period,arm=arm,control=ref,low_return=q[0][0],high_return=q[2][0],low_sharpe=q[0][1],high_sharpe=q[2][1]))
        streams.to_parquet(RES/f'{period}_returns.parquet')
        goals.to_parquet(RES/f'{period}_goals.parquet')
        print(period,'complete',flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(RES/'metrics.csv',index=False)
    pd.DataFrame(boot).to_csv(RES/'paired.csv',index=False)
    q=df[df.model=='S3'].set_index(['period','scenario','arm'])
    p=q.loc['paper']
    a,b=[p.xs(k,level='arm') for k in ['rev8','rev7']]
    ext=q.loc[('extension','base')]
    gates=dict(prior_positive=plan['positive'],omit90_improved=bool((a.no_best_90d>b.no_best_90d).all()),
      five_all=bool((a.cleared==5).all()),later_sharpe=bool(ext.loc['rev8','sharpe']>=ext.loc['rev7','sharpe']),
      later_mdd=bool(ext.loc['rev8','mdd_pct']>=ext.loc['rev7','mdd_pct']))
    report=dict(criteria=gates,eligible_for_further_validation=all(gates.values()),prefix_checks=audits,
                hash={n:sha(RES/n) for n in ['selection.json','metrics.csv','paired.csv','inference.json']})
    (RES/'audit.json').write_text(json.dumps(report,indent=2))
    print(gates)
if __name__=='__main__':main()
