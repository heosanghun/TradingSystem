"""Exploratory historical trade-only ablation. UTC index = start of observed hour."""
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from audit import interval
from timeline import H, FIRST, END, btc, targets, metrics
from robustness import drift_net
from revision_alpha import banded, costs
from policy import load, target
from local_archives import OUT, ROOT


def features(h):
    x = pd.DataFrame(index=h.index)
    x['ret'] = h.close/h.open-1
    x['range'] = (h.high-h.low)/h.open
    x['location'] = (h.close-h.low)/(h.high-h.low).clip(lower=.01)
    x['flow'] = h.signed/h.qty
    x['count'] = np.log(h.trades)
    x['qty'] = np.log(h.qty)
    x['size'] = np.log(h.qty/h.trades)
    return x


def main(out=OUT):
    h = pd.read_csv(out/'hours.csv',index_col=0,parse_dates=True)
    ref = btc().reindex(h.index)
    comp = h[['open','close','high','low','qty','trades']].copy()
    comp['buy'] = (h.qty+h.signed)/2
    delta = comp-ref.rename(columns=dict(volume='qty',num_trades='trades',taker_buy_base_vol='buy'))[comp.columns]
    bad = (delta.abs()>1e-6).any(axis=1) | delta.isna().any(axis=1)
    delta[bad].to_csv(out/'hour_differences.csv')
    print('Mismatch',delta[bad],h.trades.sum())
    valid_id = h.missing_ids.eq(0)&h.boundary_gap.eq(0)
    if 'source' in h:
        valid_id |= h.source.eq('minute_aggregate')
    ok = (~bad)&valid_id
    h = h.loc[ok]
    x = features(h)
    z = load()
    z['teacher'] = target(z)
    z = z.join(x,how='inner')
    z['label'] = 1e4*targets(h).reindex(z.index)
    z = z.dropna(subset=['label'])
    assert np.allclose(z.label,1e4*z.r)
    pred,control,log = [],[],[]
    for t in pd.date_range(FIRST,END,freq='3MS',inclusive='left'):
        test = z.loc[(z.index>=t)&(z.index+2*H<t+pd.DateOffset(months=3))]
        if test.empty:
            continue
        tr = z.loc[z.index+2*H<t]
        assert tr.index.max()+2*H<test.index.min()
        log.append((t,len(tr),tr.index.max(),len(test),test.index.min(),test.index.max()))
        p = test[['label','teacher','r','dynamic']].copy()
        p['fold'] = t.strftime('%Y%m')
        p['zero'] = 0.
        p['mean'] = tr.label.mean()
        p['graph'] = test.XGB_graph_alpha*1e4
        p['median_w'] = tr.teacher.median()
        for name,cols in [('price',list(x.columns[:3])),('flow',list(x.columns))]:
            for kind,model in [('ridge',make_pipeline(StandardScaler(),Ridge(alpha=100))),
                    ('tree',HistGradientBoostingRegressor(loss='absolute_error',max_iter=60,
                     max_leaf_nodes=7,min_samples_leaf=60,early_stopping=False,random_state=42))]:
                for y,suffix in [('label',''),('teacher','_w')]:
                    model.fit(tr[cols],tr[y])
                    p[name+'_'+kind+suffix] = model.predict(test[cols])
        pred.append(p)
    pd.DataFrame(log,columns='fold n_train last_train n_test start end'.split()).to_csv(out/'history_folds.csv',index=False)
    a = pd.concat(pred)
    a.to_csv(out/'history_predictions.csv')
    scores = []
    for col in ['zero','mean','graph','price_ridge','price_tree','flow_ridge','flow_tree']:
        err = (a[col]-a.label).abs()
        scores.append((col,len(a),err.mean(),np.sqrt((err**2).mean()),*interval(err-a.label.abs())))
    score = pd.DataFrame(scores,columns='model n mae_bp rmse_bp delta_zero lo hi'.split())
    score.to_csv(out/'history_scores.csv',index=False)
    print(score)
    s = pd.read_csv(ROOT/'results/revision/hourly_students.csv',parse_dates=['utc'])
    s = s[s.arm=='scalar'].groupby('utc').mean(numeric_only=True)
    short = a.join(s[['distance','median']],how='inner')
    for group,d in [('all',a),('aligned',short)]:
        base = (d.median_w-d.teacher).abs()
        models = {c:(d[c]-d.teacher).abs() for c in a if c.endswith('_w')}
        if group=='aligned':
            models.update(scalar_3seed=d.distance,original_median=(d['median']-d.teacher).abs())
        for col,e in models.items():
            control.append((group,col,len(d),e.mean()*100,*interval((e-base)*100)))
    c = pd.DataFrame(control,columns='sample model n mae_pp delta_median_pp lo hi'.split())
    c.to_csv(out/'history_distill.csv',index=False)
    print(c)
    sim = []
    for model,w in dict(cash=np.zeros(len(a)),quarter=np.full(len(a),.25),hold=np.ones(len(a)),
            teacher=a.teacher.to_numpy(),flow_tree=a.flow_tree_w.clip(0,1).to_numpy(),
            median=a.median_w.to_numpy()).items():
        for width in ([0,.05] if model in ['teacher','flow_tree'] else [0]):
            for mode,cost in costs(a).items():
                alloc = banded(a.index,w,width)
                r = drift_net(a.index,a.r.to_numpy(),alloc,cost)
                sim.append(dict(model=model,band=width,cost=mode,exposure=alloc.mean(),**metrics(r)))
    perf = pd.DataFrame(sim).drop(columns='sharpe')
    perf.to_csv(out/'history_costs.csv',index=False)
    print(perf.query("cost=='fixed'"))


if __name__=='__main__':
    main()

