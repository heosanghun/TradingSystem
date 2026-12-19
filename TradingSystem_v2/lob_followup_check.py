"""Recalculate key metrics from local ledgers."""
import pandas as pd
import numpy as np
from lob_quotes import DEST


def read(name):
    return pd.read_csv(DEST/(name+'.csv'))


def main():
    quote = read('quotes')
    assert quote.target.is_unique and (quote.exchange>=quote.target).all()
    assert (quote.received>=quote.exchange).all() and (quote.received-quote.target<=1000).all()
    sizes = ['0.001','0.01','0.1','1.0']
    for a,b in zip(sizes,sizes[1:]):
        ok = quote['buy'+b].notna()
        assert (quote.loc[ok,'buy'+b]+1e-7>=quote.loc[ok,'buy'+a]).all()
        ok = quote['sell'+b].notna()
        assert (quote.loc[ok,'sell'+b]-1e-7<=quote.loc[ok,'sell'+a]).all()
    legs = read('quote_trades')
    s = read('quote_scores')
    assert len(s)==400
    for r in s.query("btc==.01 and model=='joint_logit'").itertuples():
        a = legs[(legs.h==r.h)&(legs.delay_ms==r.delay_ms)]
        z = a[a.valid&a.signal]
        assert r.filled==len(z) and r.n==len(a) and r.valid==a.valid.sum()
        assert np.isclose((z.sell/z.buy*.9995**2-1).mean()*1e4,r.net_bp)
    q = read('historic_quotes')
    cut = pd.to_datetime(q.cut,utc=True).astype('datetime64[us, UTC]').astype('int64')
    assert (q.exchange_us>=cut+q.delay_ms*1000).all()
    assert (q.received_us>=q.exchange_us).all()
    ledger = read('rebalance_ledger')
    scores = read('rebalance')
    for r in scores.itertuples():
        x = ledger[(ledger.model==r.model)&(ledger.fee_bp==r.fee_bp)&(ledger.delay_ms==r.delay_ms)]
        assert x.cut.is_unique and r.n==len(x) and np.isclose(x.net_bp.mean(),r.mean_bp)
    f = read('minute_control/history_folds')
    assert (pd.to_datetime(f.last_train,utc=True)+pd.Timedelta(hours=2)<pd.to_datetime(f.start,utc=True)).all()
    transfer = read('transfer_predictions')
    assert transfer.groupby(['utc','arm']).size().eq(3).all()
    assert (transfer.last_ms<transfer.cut_ms).all() and transfer.allocation.between(0,1).all()
    print('Verified',len(quote),'quotes',len(s),'quote scenarios',len(scores),'rebalance scenarios',len(f),'folds',len(transfer),'predictions')


if __name__=='__main__':
    main()

