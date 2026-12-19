"""Compare observed hourly spot quotes on the original out-of-fold teacher/student rows."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import pyarrow.csv as csv
from audit import interval
from lob_quotes import DEST,ROOT,sweep,DELAYS

HOUR = 3600000000


def extract(day):
    path = ROOT/'data/l2'/f'book_snapshot_25_{day}_BTCUSDT.csv.gz'
    cols = ['timestamp','local_timestamp']+[f'{s}[{j}].{k}' for s in ['asks','bids']
             for j in range(5) for k in ['price','amount']]
    start = pd.Timestamp(day,tz='UTC').value//1000
    sub = []
    prev = start
    for b in csv.open_csv(str(path),read_options=csv.ReadOptions(block_size=8<<20),
                          convert_options=csv.ConvertOptions(include_columns=cols)):
        t = b.column('local_timestamp').to_numpy()
        assert t.min()>=start and t.max()<start+24*HOUR
        keep = t%HOUR<11000000
        if keep.any():
            sub.append(b.filter(keep).to_pandas())
    frame = pd.concat(sub).sort_values('local_timestamp',kind='stable')
    rows = []
    for hour in range(1,24):
        cut = start+hour*HOUR
        for delay in DELAYS:
            arrival = cut+delay*1000
            cand = frame[(frame.timestamp>=arrival)&(frame.local_timestamp>=arrival)&
                         (frame.local_timestamp<=arrival+5000000)]
            if cand.empty:
                continue
            z = cand.iloc[0]
            ask,bid = [[(z[f'{s}[{j}].price'],z[f'{s}[{j}].amount']) for j in range(5)] for s in ['asks','bids']]
            if bid[0][0]>=ask[0][0] or not np.isfinite(ask+bid).all() or z.timestamp>z.local_timestamp:
                continue
            rows.append([pd.to_datetime(cut,unit='us',utc=True),delay,int(z.timestamp),int(z.local_timestamp),
                         sweep(ask,.01),sweep(bid,.01)])
    print(day,len(rows),flush=True)
    return rows


def evaluate(quotes):
    p = pd.read_csv(ROOT/'results/student_predictions.csv',parse_dates=['utc'])
    teacher = pd.read_csv(ROOT/'results/weights.csv',parse_dates=['utc']).set_index('utc').Teacher
    assert np.allclose(p.teacher,teacher.loc[p.utc])
    assert p.groupby(['arm','utc']).seed.nunique().eq(3).all()
    signals = {}
    for arm in ['split','task','full']:
        a = p[p.arm.eq(arm)].groupby('utc')[['p2','p0']].mean()
        signals[arm] = a.p2-a.p0
    base = pd.DataFrame(signals)
    base['teacher'] = teacher.reindex(base.index)
    base.index += pd.Timedelta(hours=1)
    rows = []
    ledgers = []
    for delay,frame in quotes.groupby('delay_ms'):
        q = frame.set_index('cut')
        assert q.index.is_unique and (q.buy>=q.sell).all()
        b = base.join(q[['buy']],how='left')
        b['sell'] = q.sell.shift(freq='-1h')
        b = b.dropna()
        assert b.index.floor('D').equals((b.index+pd.Timedelta(hours=1)).floor('D'))
        for fee in [0,5,10]:
            r = (b.sell/b.buy*(1-fee/1e4)**2-1)*1e4
            direct = r*b.teacher
            for kind in ['teacher','split','task','full','quarter','cash']:
                for margin in ([0.,.02,.05] if kind in signals else [0.]):
                    if kind in signals:
                        w = b.teacher.where(b[kind]>margin,0)
                    elif kind=='teacher':
                        w = b.teacher
                    else:
                        w = pd.Series(.25 if kind=='quarter' else 0.,index=b.index)
                    ret = r*w
                    # Equal mean exposure is descriptive only, uses realized sample averages.
                    diff = ret-direct*w.mean()/b.teacher.mean()
                    rows.append([delay,fee,kind,margin,len(b),b.index.normalize().nunique(),int((w>0).sum()),
                            w.mean(),ret.mean(),*interval(ret-direct),*interval(diff)])
                    if fee==5 and margin==0:
                        ledgers.append(b.assign(model=kind,delay_ms=delay,allocation=w,net_bp=ret))
    scores = pd.DataFrame(rows,columns=('delay_ms fee_bp gate margin n days entries exposure avg_bp '
                          'vs_teacher lo hi matched_delta matched_lo matched_hi').split())
    scores.to_csv(DEST/'gate_scores.csv',index=False)
    pd.concat(ledgers).to_csv(DEST/'gate_ledger.csv',index_label='decision')
    print(scores.query('delay_ms==1000 and fee_bp==5').round(4).to_string(index=False))


def main():
    DEST.mkdir(exist_ok=True,parents=True)
    p = pd.read_csv(ROOT/'results/student_predictions.csv',parse_dates=['utc'])
    days = sorted(p.utc.dt.strftime('%Y-%m-%d').unique())
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = sum(pool.map(extract,days),[])
    quotes = pd.DataFrame(rows,columns='cut delay_ms exchange_us received_us buy sell'.split()).dropna()
    quotes.to_csv(DEST/'historic_quotes.csv',index=False)
    evaluate(quotes)


if __name__=='__main__':
    main()

