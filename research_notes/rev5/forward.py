"""Offline pre-specified evaluation. Never submits orders, never fetches data."""
from shared import *
import argparse
START=pd.Timestamp("2026-12-20",tz="UTC")
STOP=pd.Timestamp("2027-12-20",tz="UTC")
def check(frame,start,stop):
    idx=pd.date_range(start,stop,freq='h',inclusive='left')
    if not frame.index.equals(idx): raise ValueError("Required clock incomplete, duplicate or out of sequence.")
    a=frame[['open','high','low','close','volume']]
    if not np.isfinite(a.values).all() or (a<=0).any().any():raise ValueError('Nonpositive or missing OHLCV: investigate before scoring.')
    if (a.high<a[['open','close','low']].max(axis=1)).any() or (a.low>a[['open','close','high']].min(axis=1)).any():
        raise ValueError('Invalid OHLC range')
def replay(close,frame):
    w=reference(close,frame.index)
    assert np.isin(w,[0,.5,1]).all()
    return {name:score(frame,weights)[0] for name,weights in [('fixed',w),('BH',np.ones(len(w)))]}
def verify_lock():
    source=json.loads((HERE/'forward_lock.json').read_text())
    for path,digest in source['files'].items():
        if sha(Path(path))!=digest: raise ValueError('Frozen input changed: '+path)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--complete-csv',type=Path)
    opt=parser.parse_args()
    verify_lock()
    _,later,close=get_data()
    if opt.complete_csv is None:
        check(later,later.index[0],later.index[-1]+pd.Timedelta(hours=1))
        m=replay(close,later)
        assert abs(m['fixed']['cum_return_pct']-79.9090409737)<1e-7
        for bad in [later.iloc[1:],later.iloc[::-1]]:
            try:check(bad,later.index[0],later.index[-1]+pd.Timedelta(hours=1))
            except ValueError:continue
            raise AssertionError('clock check failed')
        print('Locked offline evaluator verified on existing data. No prospective data scored.')
        return
    if pd.Timestamp.now(tz='UTC')<STOP:raise ValueError('Forward evaluation has not finished.')
    f=pd.read_csv(opt.complete_csv)
    f.index=pd.to_datetime(f.pop('timestamp_utc'),utc=True)
    check(f,later.index[-1]+pd.Timedelta(hours=1),STOP)
    report=replay(pd.concat([close,f.close]),f.loc[START:])
    report['source_sha256']=sha(opt.complete_csv)
    report['delta_sr']=report['fixed']['sharpe']-report['BH']['sharpe']
    with (OUT/'prospective.json').open('x',encoding='utf8') as dst:
        json.dump(report,dst,indent=2)
if __name__=='__main__':main()
