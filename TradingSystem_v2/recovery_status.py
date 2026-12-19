"""Independent checks on saved recovery results and the original eight denominators."""
import numpy as np
import pandas as pd
from recover_spot import CACHE,BASE,OUT,ROOT,sha,ensure
from cross60 import RUN,universe

def main(write=False):
    assets=pd.read_csv(ROOT/'results/cross60/assets.csv')
    ensure(set(assets.symbol)==set(universe()) and len(assets)==60,'target universe')
    months=pd.read_csv(RUN/'results/trades/months.csv')
    ensure(months.month.tolist()==list(map(str,pd.period_range('2020-10','2023-12',freq='M')))
        and months.trades.sum()==2918861532,'historical trades')
    trades=pd.read_parquet(ROOT/'data/trades_2026/minutes.parquet')
    ensure(trades.index.equals(pd.date_range('2026-09-12','2026-12-12',tz='UTC',freq='min',inclusive='left'))
        and trades.trades.sum()==341532097,'recent trades')
    history=pd.read_csv(OUT/'history_2020-10-01_2024-01-01.csv')
    ensure(history.day.is_unique and set(history.day)<=set(pd.date_range("2020-10-01","2023-12-31").strftime("%Y-%m-%d")) and history.originals_retained.eq(True).all(),'historical equality')
    for r in history.itertuples():
        if (ROOT/'artifacts'/(r.day+'.npz')).exists():
            ensure(r.equal_to_original==True,'historical mismatch')
        for kind,h in [('book_snapshot_25',r.book_sha),('trades',r.trades_sha)]:
            ensure(sha(ROOT/'data/l2'/f'{kind}_{r.day}_BTCUSDT.csv.gz')==h,'historical source')
        ensure(sha(CACHE/'historical' /(r.day+'.npz'))==r.result_sha,'feature hash')
    base=pd.read_csv(BASE/'index.csv')
    ledger=pd.read_csv(OUT/'hours.csv')
    passes=pd.read_csv(OUT/'approved.csv')
    ensure(base.hour.is_unique and len(base)==2184 and ledger.hour.is_unique and
        set(ledger.hour)==set(base[base.status!='통과'].hour),'coverage')
    ensure(set(ledger[ledger.full].hour)==set(passes[passes.full].hour),'acceptance')
    ensure(ledger.loc[ledger.full,'minutes'].eq(60).all(),'incomplete hour')
    n=(base.status=='통과').sum()+ledger.full.sum()
    m=(base.status=='통과').sum()*60+ledger.minutes.sum()
    strict=pd.read_parquet(CACHE/'strict.parquet')
    expanded=pd.read_parquet(CACHE/'expanded.parquet')
    ensure(len(strict)==60*n and len(expanded)==m and expanded.cut.is_unique and
        strict.set_index('cut').sort_index().equals(expanded.set_index('cut').loc[strict.cut].sort_index()),'minute sets')
    allcuts=pd.date_range('2026-09-12','2026-12-12',tz='UTC',freq='min',inclusive='right')
    missing=allcuts.difference(expanded.cut)
    ensure(len(missing)==len(allcuts)-m,'grid')
    missing_frame=pd.DataFrame({'minute_start_utc':missing-pd.Timedelta(minutes=1),'cut_utc':missing})
    a=pd.read_csv(OUT/'rolling.csv')
    ensure(a.n.iloc[:-1].sum()==a.n.iloc[-1] and len(a)==4,'rolling')
    from sklearn.metrics import log_loss, roc_auc_score
    from book_minute_eval import examples
    pred=pd.read_parquet(CACHE/'rolling.parquet')
    observations=examples(expanded)
    ensure(pred.index.is_unique and pred.index.is_monotonic_increasing and
           len(pred)==a.n.iloc[-1] and np.array_equal(pred.up,observations.loc[pred.index,'up']),'labels')
    for row in a.itertuples():
        z=pred if row.first=='pooled' else pred[(pred.index>=pd.Timestamp(row.first,tz="UTC"))&
                (pred.index+pd.Timedelta(minutes=1)<pd.Timestamp(row.end_exclusive,tz="UTC"))]
        ensure(len(z)==row.n and np.allclose([log_loss(z.up,z.depth_cal),roc_auc_score(z.up,z.depth_cal),
            (z.up==(z.depth_cal>.5)).mean()],[row.depth_cal_loss,row.auc,row.accuracy],atol=1e-10,rtol=0),'rolling metrics')
    ensure(ledger.minutes.between(0,60).all() and (ledger.minutes+ledger.missing).eq(60).all(),'minute counts')
    # Only assign coverage credit to measurable data quantities.
    scores=[('명단 확보',len(assets),60),('실측 시간봉',assets.frequency.eq('1h').sum(),60),
        ('과거 체결 월',len(months),39),('최근 체결 일',len(trades)//1440,91),
        ('과거 25단계 호가 일',len(history),1187),('최근 10단계 호가 시간',n,2184),
        ('최근 부분 시간 포함 유효 분',m,len(allcuts))]
    result=pd.DataFrame(scores,columns=['item','done','target'])
    result['pct']=100*result.done/result.target
    for name,frame in [('progress',result),('missing_minutes',missing_frame)]:
        path=OUT/(name+'.csv')
        if write:
            tmp=path.with_suffix('.pending')
            frame.to_csv(tmp,index=False,encoding='utf-8-sig')
            tmp.replace(path)
        else:
            saved=pd.read_csv(path)
            check=frame.copy()
            if name=='missing_minutes':
                saved=saved.apply(pd.to_datetime,utc=True)
            pd.testing.assert_frame_equal(saved,check,check_dtype=False,check_exact=False,rtol=1e-10,atol=1e-10)
    print(result.to_string(index=False))
    print('verified minutes',m,'gaps',len(missing))
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true')
    main(parser.parse_args().write)
