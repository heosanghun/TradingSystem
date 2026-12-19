"""Reconcile prior benchmark and verify the discrete spot control against independent records."""
from base import *
from ts.eval.backtester import CausalPortfolioBacktester
from ts.eval.significance import ledoit_wolf_and_block_bootstrap_test as paired
from dataclasses import asdict
from policy import decisions

def main():
    df=bars().loc['2021-10-01':]
    raw=pd.read_parquet(ROOT/'data/cache/btcusdt_1h_20200801_20231231.parquet').loc['2021-10-01':]
    engine=CausalPortfolioBacktester()
    old=json.loads((ROOT/'runs/wp0/metrics.json').read_text('utf-8'))['buy_and_hold']['phase2']
    original=engine.run(raw,np.ones(len(raw)),phase=2).summary.to_dict()
    for k in ['sharpe','cum_return_pct','mdd_pct']: np.testing.assert_allclose(original[k],old[k],atol=1e-10)
    direct=engine.run(df,np.ones(len(df)),phase=2).summary.to_dict()
    shifted,_=score(df,np.ones(len(df)))
    rows={'legacy':original,'full_clock_immediate':direct,'full_clock_next_bar':shifted}
    print([(k,v['cum_return_pct'],v['sharpe']) for k,v in rows.items()])
    (OUT/'benchmark_bridge.json').write_text(json.dumps(rows,indent=2))
    later=pd.read_parquet(ROOT/'data/cache/p01_sources/confirmed_ohlcv.parquet')
    out=[];tests=[]
    for period,frame in [('paper',df),('reused',later)]:
        p=pd.read_parquet(OUT/f'{period}_paths.parquet')
        assert p.index.equals(frame.index)
        w=np.round(p.P61_target.to_numpy()*2)/2
        if period=='paper': assert np.array_equal(w,p.half_step_target)
        assert np.isin(w,[0,.5,1]).all()
        for name,v,mult in [('base',w,1),('double_lag',np.r_[0.,w[:-1]],2)]:
            m,r=score(frame,v,mult)
            out.append(dict(period=period,scenario=name,**m))
            print(period,name,m,flush=True)
            if name=='base':
                check=np.cumprod(1+r.bar_net_returns)
                assert abs(100*(check[-1]-1)-m['cum_return_pct'])<1e-8
                assert np.array_equal(r.weights,np.r_[0,w[:-1]])
                t=asdict(paired(r.bar_net_returns,p.BH_net.to_numpy(),period,n_bootstrap=5000,block_size=24))
                print(period,t['bootstrap_p_value'],flush=True)
                tests.append(t)
    pd.DataFrame(out).to_csv(OUT/'discrete_control.csv',index=False)
    (OUT/'control_tests.json').write_text(json.dumps(tests,indent=2))
if __name__=='__main__': main()
