"""Isolated minute-based sensitivity analysis. Keep raw trade and quote inventories separate."""
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
from local_archives import OUT, RAW, ROOT, digest
from lob_quotes import DEST
import local_history
from l2_backfill import missing


def main():
    out = DEST/'minute_control'
    out.mkdir(parents=True,exist_ok=True)
    m = list(missing(date(2020,10,1),date(2024,1,1),ROOT/'data/l2'))
    pd.DataFrame([(day,kind,path.name) for day,kind,path in m],columns=['day','kind','file']).to_csv(DEST/'missing_l2.csv',index=False)
    needed = []
    for ck in sorted(RAW.glob('*.zip.CHECKSUM')):
        if not ck.with_suffix('').exists():
            name = ck.with_suffix('').name
            needed.append([name,ck.read_text().split()[0],'https://data.binance.vision/data/spot/monthly/trades/BTCUSDT/'+name])
    pd.DataFrame(needed,columns=['file','sha256','url']).to_csv(DEST/'missing_months.csv',index=False)
    path = ROOT.parent/'data/cache/btcusdt_1m_20200801_20231231.parquet'
    a = pd.read_parquet(path).loc['2020-10-01':'2023-12-31']
    assert a.index.is_unique and a.index.is_monotonic_increasing and a.index.equals(a.index.floor('min'))
    a['minutes'] = 1
    h = a.resample('h').agg(dict(open='first',close='last',high='max',low='min',volume='sum',
                           taker_buy_base_vol='sum',num_trades='sum',minutes='sum'))
    h = h.rename(columns={'volume':'qty','num_trades':'trades'})
    h['signed'] = 2*h.taker_buy_base_vol-h.qty
    actual = pd.read_csv(OUT/'hours.csv',index_col=0,parse_dates=True)
    h['source'] = np.where(h.index.isin(actual.index),'zip','minute')
    h['complete'] = h.minutes.eq(60)&h.qty.gt(0)&h.trades.gt(0)
    h['zip_match'] = False
    cols = ['open','high','low','close','qty','signed','trades']
    both = h.index[h.complete].intersection(actual.index)
    h.loc[both,'zip_match'] = (h.loc[both,cols]-actual.loc[both,cols]).abs().max(axis=1).lt(1e-6)
    h['month'] = h.index.strftime('%Y-%m')
    summary = h.groupby(['month','source']).agg(hours=('minutes','size'),complete=('complete','sum'),
                   zip_matches=('zip_match','sum'),n_minutes=('minutes','sum'))
    summary.to_csv(out/'coverage.csv')
    print('coverage',summary.groupby('source').sum(),flush=True)
    print('sha256',digest(path))
    # Only add months absent from the original ZIP inventory. Never create trade IDs.
    added = h[h.complete&h.month.isin([n[0][-11:-4] for n in needed])][cols].copy()
    assert not len(added.index.intersection(actual.index))
    added['source'] = 'minute_aggregate'
    actual['source'] = 'zip'
    combined = pd.concat([actual,added]).sort_index()
    combined.to_csv(out/'hours.csv',index_label='hour')
    local_history.main(out)


if __name__=='__main__':
    main()

