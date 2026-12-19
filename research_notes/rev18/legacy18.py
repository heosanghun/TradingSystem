"""Separate the thesis, historical run logs, legacy backtest, and common execution."""
from attribute18 import H,R,measure,fields
import pandas as pd,numpy as np,sys,json,hashlib
from pathlib import Path
from scipy.stats import kurtosis
root=H.parents[1];final=root.parent/'TradingSystem_final'
sys.path.insert(0,str(root/'src'))
from ts.eval.backtester import CausalPortfolioBacktester
from ts.eval.cost_model import compute_wilder_atr,compute_phase2_step_cost_rate
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def eq(a,b):np.testing.assert_allclose(a,b,rtol=0,atol=1e-8)
def records():
    df=pd.read_csv(H/'published.csv');rows=[];bench=[]
    for base in [root,final]:
        lg=pd.read_csv(base/'ledger/numbers.csv').set_index('number_id')
        metrics=read(base/'runs/study3/metrics.json')
        summary=read(base/'runs/baselines/metrics.json')
        for r in df.itertuples():
            t=5+r.phase
            obj=metrics[f'proposed_phase{r.phase}_table_6_{t}'] if r.arm=='PROPOSED' else summary[f'phase{r.phase}_table_6_{t}'][r.arm]
            for k,key in zip(fields,['CUMRET','CAGR','SHARPE','SORTINO','MDD']):
                item=lg.loc[f'T6.{t}_{r.arm}_{key}']
                eq(item.value,obj[k])
                ref=getattr(r,k)
                rows.append([base.name,r.phase,r.arm,k,ref,item.value,item.value-ref,round(item.value,2 if k in ('sharpe','sortino') else 1)==ref,item.git_commit,item.run_log_path])
        raw=pd.read_parquet(base/'data/cache/btcusdt_1h_20200801_20231231.parquet')
        bars=raw.loc['2021-10':'2023-12']
        wp=read(base/'runs/wp0/metrics.json')
        log=np.diff(np.log(bars.close.to_numpy()))
        st=wp['table_6_2']['BTCUSDT']
        eq([len(log),log.mean(),log.std(ddof=1),log.min(),log.max(),kurtosis(log,fisher=False,bias=False)],[st[k] for k in ('n_bars','mean','std','min_val','max_val','pearson_kurtosis')])
        bt=CausalPortfolioBacktester()
        saved=base/'runs/study3'
        with np.load(saved/'student_oos_hidden.npz') as q:
            np.testing.assert_array_equal(q['timestamps_ns'],bars.index.as_unit('ns').asi8)
        with np.load(saved/'student_oos_predictions.npz') as data:
            weights=data['student_weights'].copy()
            pa=bt.run_decisions(bars,weights,phase=2)
            eq(pa.bar_net_returns,data['phase2_net_returns'])
            for phase in [1,2]:
                hold=bt.run(bars,np.ones(len(bars)),phase=phase)
                x=measure(hold.bar_net_returns)
                eq(x,[wp['buy_and_hold'][f'phase{phase}'][k] for k in fields])
                bench.append([base.name,phase,'BH_legacy',*x,hold.bar_costs.sum()])
                rr=data[f'phase{phase}_net_returns'];x=measure(rr)
                eq(x,[metrics[f'proposed_phase{phase}_table_6_{phase+5}'][k] for k in fields])
                bench.append([base.name,phase,'student_saved_returns',*x,None])
                if phase==1:assert (rr==0).all()
        if base==root:
            # Legacy t=0 used the current bar's high, low and volume. Test by perturbing the future.
            old=bt.run(bars,np.ones(len(bars)),phase=2)
            prior=raw.loc[:'2021-09-30 23:00']
            def causal(first_open):
                atr=compute_wilder_atr(prior.high,prior.low,prior.close)[-1]
                return compute_phase2_step_cost_rate(first_open,atr,prior.volume.iloc[-1],1,1e6)
            altered=bars.copy()
            altered.iloc[0,altered.columns.get_loc('high')]*=1.2
            altered.iloc[0,altered.columns.get_loc('volume')]*=0.2
            bad=bt.run(altered,np.ones(len(bars)),phase=2)
            assert old.bar_costs[0]!=bad.bar_costs[0] and causal(bars.open.iloc[0])==causal(altered.open.iloc[0])
            repaired=old.bar_gross_returns.copy()
            repaired[0]-=causal(bars.open.iloc[0])
            bench.append([base.name,2,'BH_previous_ATR_volume',*measure(repaired),causal(bars.open.iloc[0])])
            bench.append([base.name,0,'BH_gross',*measure(old.bar_gross_returns),0])
            print('initial fees in bp',old.bar_costs[0]*1e4,bad.bar_costs[0]*1e4,causal(bars.open.iloc[0])*1e4)
            pd.DataFrame({'hold_original':old.bar_net_returns,'hold_repaired':repaired,'decision_weight':weights,'student_replayed':pa.bar_net_returns},index=bars.index).to_parquet(R/'legacy_paths.parquet')
            print('legacy student active',np.count_nonzero(weights),'of',len(weights))
    q=pd.DataFrame(rows,columns='source phase arm metric published logged delta match commit file'.split())
    q.to_csv(R/'published_vs_logged.csv',index=False)
    pd.DataFrame(bench,columns=['source','phase','name',*fields,'sum_cost_rates']).to_csv(R/'legacy_checks.csv',index=False)
    print('at publication precision:',q.groupby('source').match.sum())
    a,b=[g.logged.to_numpy() for _,g in q.groupby('source')]
    eq(a,b)
    print('LEGACY OK')
if __name__=='__main__':records()
