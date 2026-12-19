from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import local_books as lb


def book():
    levels = pd.DataFrame(dict(side=['bid']*10+['ask']*10,price=range(90,110),quantity=[1.]*20))
    return lb.Book(1,100,levels)


def test_snapshot_limits_and_recovery():
    b = book()
    seq = b.replay(np.array([-99.,-89.]),np.array([0.,10.]),np.array([0]))
    assert seq is None and -89. not in b.book[-1]
    seq = b.replay(np.array([-99.]),np.array([5.]),np.array([0]))
    assert seq[0,0,0]==99 and seq[1,0,0]==5


def test_crossed_intermediate_state_rejected():
    assert book().replay(np.array([-101.,-101.]),np.array([1.,0.]),np.array([0,1])) is None


def test_last_change_per_level():
    seq = book().replay(np.array([-99.,-99.,100.]),np.array([7.,4.,3.]),np.array([2]))
    assert seq[1,0,0]==4 and seq[3,0,0]==3


def test_label_filters(tmp_path,monkeypatch):
    monkeypatch.setattr(lb,'CACHE',tmp_path)
    def label(t,ex,ids):
        df = pd.DataFrame(dict(timestamp_ms=t,exchange_ts=ex,trade_id=ids,price=[100.,101.],
                               quantity=[1.,1.],buyer_maker=[False,True]))
        lb.trades(df,'test',0)
        return pd.read_csv(tmp_path/'test_labels.csv').r1.iloc[0]
    assert np.isclose(label([1000,2000],[900,1900],[1,2]),.01)
    assert np.isnan(label([2000,2500],[1900,2400],[1,2]))
    assert np.isnan(label([1000,2000],[900,1900],[1,3]))
    assert np.isnan(label([1000,2000],[900,999],[1,2]))

