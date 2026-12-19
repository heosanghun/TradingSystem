from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import spot_archive as ar
import spot_pack
import spot_replay


def fixture(path, gap=False, reversal=False, crossed=False):
    base = int(ar.START.timestamp())*10**9
    book = []
    def add(offset,uid,side,price,qty,anchor=False):
        book.append(dict(symbol='BTCUSDT',event_time=(base+offset)//10**6,
                         received_time=base+offset,price=str(price),quantity=str(qty),
                         event_type='snapshot' if anchor else 'update',side=side,
                         last_update_id=uid if anchor else None,
                         first_update_id=None if anchor else uid,final_update_id=uid))
    for i in range(150):
        add(0,100,'ask',201+i,1,True)
        add(0,100,'bid',200-i,2,True)
    for i in range(125):
        add(200,101,'bid',200-i,0)
    add(150 if reversal else 300,103 if gap else 102,'bid',202 if crossed else 76,3)
    pq.write_table(pa.Table.from_pylist(book),path)
    return ar.audit(path,ar.key(ar.START,'orderbook'))


def test_depth_and_refill(tmp_path):
    p=tmp_path/'book.parquet'
    info=fixture(p)
    table,bad=spot_replay.build(p,info)
    assert not bad and table['bid_px1'].to_pylist()==[75,76]
    assert table['bid_qty1'].to_pylist()==[2,3]
    assert table['ask_px10'].to_pylist()==[210,210]
    spot_pack.validate(table,info)


def test_gap_and_reversal(tmp_path):
    p=tmp_path/'book.parquet'
    r=fixture(p,True,True)
    assert r['id_gaps']==1 and r['clock_reversals']==1
    with pytest.raises(ValueError):
        spot_replay.build(p,r)


def test_crossed(tmp_path):
    p=tmp_path/'book.parquet'
    assert spot_replay.build(p,fixture(p,crossed=True))==(None,1)


def test_breaks_at_missing_hour_skipped_id_or_long_pause():
    a=dict(hour='2026-09-12/00',last_ns=100,last_id=50)
    b=dict(hour='2026-09-12/01',first_ns=101,first_id=51)
    assert spot_pack.linked(a,b)
    for attr in [dict(hour='2026-09-12/02'),dict(first_id=52),dict(first_ns=5_000_000_101)]:
        assert not spot_pack.linked(a,b|attr)


def test_screen_excludes_dirty_hours(tmp_path,monkeypatch):
    monkeypatch.setattr(ar,'OUT',tmp_path)
    rows=[dict(hour=f'2026-09-12/{i:02}',kind='orderbook',rows=22,events=2,
               id_gaps=0,clock_reversals=0,anchor=100+i,first_id=101+i,
               last_ns=100+i,first_ns=100+i,max_ms=100,reversals=0,boundary='ok') for i in range(6)]
    rows[1]['clock_reversals']=1
    rows[2]['anchor']=None
    rows[3]['max_ms']=5001
    ar.summary(rows)
    with (tmp_path/'runs.csv').open() as f:
        segments=list(ar.csv.DictReader(f))
    assert [int(r['hours']) for r in segments]==[2,1]
