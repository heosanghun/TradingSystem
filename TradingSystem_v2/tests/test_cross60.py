from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cross60 import past_edges,universe,load_close
from book_minute_eval import examples
from trade_import import publish
from import_fx import normalize

def test_target_names_are_exact():
    names=universe()
    assert len(names)==len(set(names))==60
    assert all(x in names for x in ('^TNX','^IRX','^VIX','JPY=X'))
    assert set(names).isdisjoint({'EURUSDT','GBPUSDT'})

def test_overlap_matches_pairwise():
    rng=np.random.default_rng(24)
    a=pd.DataFrame(rng.normal(size=(600,12)))
    a[rng.uniform(size=a.shape)<.20]=np.nan
    a.iloc[:510,4]=np.nan
    ref=a.corr(min_periods=120)
    edges=past_edges(a)
    assert len(edges)==11
    for edge,c,n in edges:
        assert n>=120 and 4 not in edge
        r=ref.iloc[edge[0]].drop(edge[0]).nlargest(3)
        assert list(r.index)==edge[1:]
        assert c==pytest.approx(r.max())

def test_bar_close_is_not_future_or_filled(tmp_path):
    f=tmp_path/'bars.parquet'
    idx=pd.date_range('2020-10-01',periods=4,freq='h',tz='UTC').delete(2)
    a=pd.DataFrame({'close':[10.,12.,13.]},index=idx)
    a.attrs=dict(resolution='1h',timestamp_semantics='bar_close',source='test')
    a.to_parquet(f)
    b=load_close(f,False)
    assert (b.index==a.index-pd.Timedelta(hours=1)).all() and len(b)==3
    a.attrs['resolution']='1d'
    a.to_parquet(f)
    with pytest.raises(ValueError):load_close(f,False)

def test_no_return_across_segment_or_missing_minute():
    cut=pd.date_range('2026-10-01',periods=25,freq='min',tz='UTC').delete(16)
    a=pd.DataFrame(dict(cut=cut,segment=[1]*8+[2]*16,mid=np.arange(24)+1))
    obs=examples(a)
    assert obs.index.equals(cut[[5,6,13,14,21,22]])

def test_disallow_unknown_archive():
    with pytest.raises(ValueError):publish('../BTCUSDT-trades-2026-10.zip')

def test_fx_bad_clock():
    f=pd.DataFrame({'Time':pd.date_range('2022-01-01',periods=3,tz='UTC'),'timestamp_ms':[1,2,3]})
    with pytest.raises(ValueError,match='UTC alignment'):normalize(f)

