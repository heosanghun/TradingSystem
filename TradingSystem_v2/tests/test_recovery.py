import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import pytest
from recover_spot import Book
from recovery_eval import sample,M
from book_minute_eval import examples

def block():
    t=np.arange(0,3*M,1_000_000_000)
    x=np.arange(len(t))
    data=dict(segment=x*0+1,received_time=t,first_id=x,last_id=x,bid_px1=x+50,ask_px1=x+51)
    for s in ['bid','ask']:
        for i in range(1,11):data[f'{s}_qty{i}']=x+1
    return pd.DataFrame(data)

def test_cut_is_strictly_before():
    d=sample(block(),0,100)
    assert d.mid.tolist()==[109.5,169.5,229.5]
    assert d.lag_ms.eq(1000).all()

def test_gap_and_reset():
    a=block()
    with pytest.raises(ValueError):sample(a.drop(index=72),0,0)
    a.loc[75:,'segment']=2
    assert sample(a,0,0).segment.tolist()==[1,2]
    assert sample(a.iloc[:-7],0,0).segment.tolist()==[1]

def test_no_seam_label():
    a=sample(block(),0,0)
    z=pd.concat([a.assign(cut=a.cut+pd.Timedelta(minutes=i*3),segment=i) for i in range(5)])
    assert examples(z).empty

def test_unknown_depth_never_used():
    p=list(range(-100,-90))+list(range(101,111))
    b=Book(p,[1.]*20,30)
    with pytest.raises(ValueError):b.apply(32,33,[-100],[0],0,1)
    assert b.apply(31,31,[-100,-50],[0,1],0,2) is None
    assert b.apply(32,32,[-100],[1],0,1)[0]==100

