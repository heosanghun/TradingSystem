from student10 import *
from minute10 import minute

def inference(panel,mode):
    # paired() divides non-Sharpe inputs by N. Negative log return yields improvement in log wealth.
    pairs=[('kd',k) for k in ('hard','permuted','shifted')]
    rows=[]
    for days in [30,7,60]:
        q=paired(panel,pairs,'sharpe',days)+paired(-len(panel)*np.log1p(panel),pairs,'log_return',days)
        bound=0.
        for i,z in enumerate(sorted(q,key=lambda t:t['p'])):
            bound=max(bound,min(1.,(len(q)-i)*z['p']))
            z.update(holm=bound,pass_test=bool(z['low']>0 and bound<.05),cost=mode)
        rows.extend(q)
    return rows
def main():
    check()
    b,frame,prices=get_data()
    kd.checkbars(frame)
    hist=pd.concat([b[kd.COLS],frame[kd.COLS]])
    idx=frame.index;w=base(prices,frame)
    obs=hourly_features(hist).loc[idx].values
    policies={name:load_policy(name) for name in ARMS10}
    policies['plain']=None
    rows=[];tests=[];audit=[]
    for scenario,impact in [('normal',.0006),('stress',.0012)]:
        series=pd.DataFrame(index=idx)
        for name,policy in policies.items():
            s=simulate(frame,w,obs,policy,impact,True)
            dec=s['decisions'];r=s['r'];series[name]=r
            if policy: assert len(dec)>0 and dec.weight.min()>0
            prefix=f'{scenario}_{name}'
            s['logs'].to_csv(OUT10/(prefix+'_trades.csv'),index=False)
            dec.to_csv(OUT10/(prefix+'_decisions.csv'),index=False)
            rows.append(dict(model=name,scenario=scenario,reviews=len(dec),cuts=int((dec.retained<1).sum()),
                       fees=s['fees'],impact=s['slip'],residual=s['residual'],**stat(r),**concentration(r,idx,s['groups'],'')))
            if scenario=='normal' and name=='kd':
                pd.DataFrame(dict(base=w,action=s['actions'],group=s['groups'],weight=s['state'][:,0])).to_parquet(OUT10/'positions.parquet')
                for stop in [1255,5112,12000,17500,len(idx)-191]:
                    t=idx[stop-1];short=frame.iloc[:stop]
                    x=hourly_features(hist.loc[:t]).loc[short.index].values
                    np.testing.assert_array_equal(obs[:stop],x)
                    ww=base(prices.loc[:t],short)
                    np.testing.assert_array_equal(ww,w.iloc[:stop])
                    other=simulate(short,ww,x,policy,impact)
                    # The final hour is a scheduled liquidation, so omit that boundary and last review.
                    for col in ('r','state','actions'):
                        np.testing.assert_array_equal(other[col][:-2],s[col][:stop-2])
                    audit.append(stop)
        series.to_parquet(OUT10/f'{scenario}_hourly.parquet')
        tests+=inference(series,scenario)
    df=pd.DataFrame(rows);df.to_csv(OUT10/'economic.csv',index=False)
    tt=pd.DataFrame(tests);tt.to_csv(OUT10/'tests.csv',index=False)
    print(df[['model','scenario','reviews','cuts','cum_return_pct','cagr_pct','sharpe','sortino','mdd_pct','effective_winners','top_share_pct']].round(4).to_string(index=False))
    print(tt.query('cost=="normal" and block==30').round(5).to_string(index=False))
    # Existing seven verified UTC monthly sets; no use of future decision stream from the hourly replay.
    parts=[]
    for m in range(1,8):
        with np.load(P.parent/'rev7/market'/f'2024-{m:02d}.npz') as pack:
            assert int(pack['missing'])==0
            short=frame.loc[f'2024-{m:02d}']
            np.testing.assert_allclose(pack['close'],short.close.values,atol=1e-7,rtol=0)
            np.testing.assert_allclose(pack['minute'][:,:,0].sum(1),short.volume.values,atol=1e-7,rtol=0)
            parts.append(pack['minute'])
    tape=np.concatenate(parts)
    f=frame.loc[:'2024-07'];mrows=[]
    for mode in ['standard','stress']:
        panel=pd.DataFrame(index=f.index)
        for name,policy in policies.items():
            r,g,l,costs=minute(f,tape,w.loc[f.index],mode,obs[:len(f)],policy)
            if policy is None:
                np.testing.assert_array_equal(r,engine9(f,tape,w.loc[f.index],mode)[0])
            if name=='kd':l.to_csv(OUT10/f'minute_{mode}_ledger.csv',index=False)
            mrows.append(dict(model=name,scenario=mode,**stat(r),**concentration(r,f.index,g,''),**costs))
            panel[name]=r
        panel.to_parquet(OUT10/f'minute_{mode}.parquet')
    pd.DataFrame(mrows).to_csv(OUT10/'minute.csv',index=False)
    (OUT10/'checks.json').write_text(json.dumps(dict(cuts=audit,minutes=len(tape)*60,checksum=snapshot()),indent=2))
    print('minute checked',len(mrows))
if __name__=='__main__':main()
