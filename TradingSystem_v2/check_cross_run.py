"""Cross-study consistency and paired, daily-block intervals. No retraining or orders."""
from pathlib import Path
import numpy as np
import pandas as pd
from audit import interval
from timeline import FIRST,START,END,H
from cross60 import ROOT,RUN,universe
from mixed60 import MIX,DAILY
from trade_import import OUT

DEST=ROOT/'results/cross60'
def compare(write=False):
    def publish(df,name):
        path=DEST/name
        if write:
            df.to_csv(path,index=False)
        else:
            pd.testing.assert_frame_equal(pd.read_csv(path),df.reset_index(drop=True),check_dtype=False,rtol=1e-9,atol=1e-10)
    DEST.mkdir(exist_ok=True,parents=True)
    dirs={'v2_10':ROOT/'results','hourly_53':RUN/'results53','hourly_57':RUN/'results','mixed_60':MIX/'results'}
    old=None
    summary=[]
    ci=[]
    for label,folder in dirs.items():
        if not folder.exists() and label=='hourly_53':continue
        z=pd.read_csv(folder/'forecasts.csv',index_col='utc',parse_dates=True).loc[FIRST:]
        if old is None:old=z
        assert len(z)==19683 and z.index.is_unique and z.index.equals(old.index)
        assert (z[['r','loss','fold']]==old[['r','loss','fold']]).all().all()
        student=pd.read_csv(folder/'student_scores.csv')
        assert len(student)==18 and student.n.eq(647).all()
        score=pd.read_csv(folder/'performance.csv').query("cost=='fixed' and model=='Teacher'").iloc[0]
        obs=dict(setting=label,n=len(z),pnl_pct=score.pnl_pct,mdd_pct=score.mdd_pct,sharpe=score.sharpe,
                 split_accuracy=student.query("arm=='split'").accuracy.mean())
        for name,y in [('alpha','r'),('risk','loss')]:
            err=(z['XGB_graph_'+name]-z[y]).abs()*1e4
            obs[name+'_mae_bp']=err.mean()
            for control,model,df in [('v2_10','XGB_graph',old),('no_graph','XGB_raw',z)]:
                gap=err-(df[model+'_'+name]-z[y]).abs()*1e4
                ci.append([label,name,control,*interval(gap)])
        summary.append(obs)
    publish(pd.DataFrame(summary),'comparison.csv')
    publish(pd.DataFrame(ci,columns='setting target control delta_bp lo hi'.split()),'paired.csv')
    graph=pd.read_csv(MIX/'results/edges.csv',parse_dates=['utc','last_source_date'])
    assert set(graph.anchor)==set(universe()) and graph.utc.nunique()==1187
    assert graph.min_pairs.min()>=20 and (graph.last_source_date<graph.utc).all()
    assert not graph.duplicated(['utc','anchor']).any()
    coverage=pd.read_csv(MIX/'results/assets.csv')
    coverage['frequency']=np.where(coverage.symbol.isin(DAILY),'1d','1h')
    counts=graph.groupby('anchor').utc.agg(['min','count'])
    coverage['first_graph']=coverage.symbol.map(counts['min'])
    coverage['graph_days']=coverage.symbol.map(counts['count'])
    coverage['archive']=coverage.archive.map(lambda p:Path(p).relative_to(ROOT.parent).as_posix())
    coverage['first_graph']=coverage.first_graph.astype(str)
    publish(coverage,'assets.csv')
    h=pd.read_csv(OUT/'hours.csv',index_col='hour',parse_dates=True)
    assert h.index.is_unique and h.index.is_monotonic_increasing
    assert not h[['boundary_gap','missing_ids']].to_numpy().any()
    assert h.last_id.iloc[-1]-h.first_id.iloc[0]+1==h.trades.sum()
    d=pd.read_parquet(ROOT/'data/btc.parquet').loc[START:END]
    assert d.num_trades.sum()==h.trades.sum()
    assert d.loc[d.index.difference(h.index)].num_trades.eq(0).all()
    s=pd.read_csv(RUN/'results/alignment.csv')
    diff=s.loc[~s.count_match|~s.ohlc_match].copy()
    diff['reason']=np.select([diff.btc_close.isna(),diff.ticks.isna()],['no_bar_or_trades','zero_trade_bar'],default='bar_disagreement')
    publish(diff,'exceptions.csv')
    assert len(diff)==24 and diff.reason.eq('bar_disagreement').sum()==2
    assert s.loc[s.btc_close.isna(),'minute_count'].eq(0).all()
    a=pd.read_csv(OUT/'history_predictions.csv',parse_dates=['utc']).set_index('utc')
    assert len(a)==19678 and np.allclose(z.r.reindex(a.index)*1e4,a.label)
    assert not a.index.isin(pd.to_datetime(diff.utc)).any()
    print('PASS paired forecasts, student scores, daily graph availability, trade reconciliation')
    print(pd.DataFrame(summary).round(6).to_string(index=False))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--write',action='store_true')
    compare(p.parse_args().write)
