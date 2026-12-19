import numpy as np
import pandas as pd
import pytest
from datetime import date
from revision_ppo import gates
from revision_alpha import banded
from robustness import drift_net
from prospective import boundaries, TEST, END, VAL, H, primary,NODES
from l2_backfill import missing
from timeline import net

def test_unobserved_tail_cannot_change_gate():
    p=np.array([[.48,.11,.41],[.35,.31,.34],[.25,.65,.10],[.33,.37,.30]])
    prior=np.array([.3,.3,.4])
    a=gates(p,prior)
    assert list(a['hard'])==[2,2,1,1]
    for name,v in gates(p[:2],prior).items():
        assert np.array_equal(v,a[name][:2])
    with pytest.raises(ValueError):gates(p,np.array([0,1,0]))

def test_bands_compare_to_last_trade_and_reset():
    idx=pd.date_range('2020-01-01',periods=5,freq='h').delete(3)
    v=np.array([.2,.24,.26,.25])
    assert np.allclose(banded(idx,v,.05),[.2,.2,.26,.25])
    assert np.allclose(banded(idx,v,0),v)

def test_flat_prices_match_baseline_charge():
    idx=pd.date_range('2020-01-01',periods=8,freq='h').delete(3)
    w=np.linspace(0,1,7)
    r=np.zeros(7)
    assert np.allclose(drift_net(idx,r,w,.0005),net(idx,r,w,.0005))

def test_missing_pairs_do_not_read_prospective_dates(tmp_path):
    (tmp_path/'trades_2022-01-01_BTCUSDT.csv.gz').touch()
    assert len(list(missing(date(2022,1,1),date(2022,1,3),tmp_path)))==3
    with pytest.raises(ValueError):list(missing(date(2027,1,1),date(2027,1,3),tmp_path))

def test_prospective_synthetic_only():
    idx=pd.date_range(pd.Timestamp('2025-11-01',tz='UTC'),END,freq='h',inclusive='left')
    tr,va,te=boundaries(idx)
    assert idx[tr[-1]]+2*H<VAL and idx[va[-1]]+2*H<TEST and idx[te[-1]]+2*H<END
    d=pd.DataFrame(dict(open=1.,close=1.,high=1.,low=1.,volume=100.),index=idx)
    data={k:d for k in NODES}
    _,s=primary(data)
    assert s['n']==2158 and s['delta_bp']==0 and not s['improved']
    data['btc']=d.iloc[:-1]
    with pytest.raises(ValueError): primary(data)
