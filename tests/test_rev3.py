"""Synthetic fixtures exercise invariants only. No measured claims or ledger writes to the project."""
import numpy as np
import pandas as pd
import pytest
from ts.config import load_rev3
from ts.eval.splits_rev3 import split_folds,Standardizer
from ts.eval.execution import execute,choose
from ts.eval.backtester import CausalPortfolioBacktester
from ts.data.seconds_fetcher import features,extract_windows
from ts.data.news_embedding import aggregate
from ts.study2.labels import node_features,labels
from ts.study2.edge_rule import daily,select,bh
from ts.study2.causality import common_pair

C,_=load_rev3()
IDX=pd.date_range("2020-08-01","2024-01-01",freq="h",tz="UTC",inclusive="left")
F=list(split_folds(IDX,C))


def test_T1_dates():
    assert len(F)==9
    for i,f in enumerate(F):
        start=pd.Timestamp("2020-10-01",tz="UTC")+pd.DateOffset(months=3*i)
        assert f.number==i+1 and IDX[f.train[0]]==start
        assert IDX[f.val[0]]==start+pd.DateOffset(months=10)
        assert IDX[f.test[0]]==start+pd.DateOffset(months=12)
        assert IDX[f.test[-1]]+pd.Timedelta(hours=1)==start+pd.DateOffset(months=15)
        assert (np.diff(f.all)==1).all()
    assert len(np.unique(np.concatenate([f.test for f in F])))==19728


def test_T2_embargo():
    for f in F:
        for part,n in (("train",120),("train",24),("val",24),("test",24)):
            assert (f.labeled(part,n)+n<=getattr(f,part)[-1]).all()
            assert f.labeled(part,n)[-1]+n==getattr(f,part)[-1]


def test_T3_scale():
    x=np.arange(50).reshape(25,2).astype(float)
    z=Standardizer.fit(x[:20])
    x[20:]=1e9
    np.testing.assert_allclose(z.transform(x)[:20].mean(0),0,atol=1e-6)
    np.testing.assert_allclose(z.mean,[[19,20]])


def candles(n):
    v=10+np.arange(n)/10
    return pd.DataFrame(dict(open=v,high=v+1,low=v-1,close=v,volume=1e5),index=IDX[:n])


def test_T4_hold():
    df=candles(150)
    b=CausalPortfolioBacktester(phase1_fee_rate=0).run_decisions(df,np.ones(len(df)),phase=1)
    np.testing.assert_allclose(b.bar_net_returns,df.close.pct_change().fillna(0))
    assert b.weights[0]==0


def test_T5_news():
    grid=IDX[:5]
    t=[grid[1],grid[1]+pd.Timedelta(minutes=12),grid[4]]
    a,n=aggregate(t,[[1],[3],[500]],grid)
    b,_=aggregate(t,[[1],[3],[-500]],grid)
    np.testing.assert_equal(a[:4],b[:4])
    np.testing.assert_allclose(a[:2,0],[0,4/25])
    assert n.tolist()==[0,2,0,0,1]


def panel():
    x=pd.DataFrame(np.exp(np.random.default_rng(34).normal(0,.02,(1500,4)).cumsum(0)),index=IDX[:1500])
    o=x>0
    o.iloc[::2,1]=False
    return x,o


def test_T6_daily():
    x,o=panel()
    a=daily(x,o,IDX[1440],C)
    x.iloc[1440:]*=80
    b=daily(x,o,IDX[1440],C)
    for key in ("H","W","P","edges"):
        np.testing.assert_equal(a[key],b[key])
    np.testing.assert_allclose(a["P"].sum(1),1)


def test_T7_features():
    x,o=panel()
    a=node_features(x,x,o)
    x.iloc[1000:]*=120
    np.testing.assert_equal(a[:1000],node_features(x,x,o)[:1000])
    assert np.array_equal(a[:,:,5],o.values)


def test_T8_train_only():
    c=100+np.arange(len(IDX))%79
    f=F[0]
    a=labels(c,c-1,f)
    c[f.val[0]:]*=11
    b=labels(c,c-1,f)
    assert a[2:]==b[2:]
    for region in (f.train,f.val,f.test):
        assert (a[0][region[-24:]]==-1).all()
    i=f.train[0]
    assert a[1][i]==int(max(0,1-(c[i+1:i+25]-1).min()/c[i])>=a[-1])


def test_T9_windows():
    x=np.arange(7200*6).reshape(-1,6)
    a,t=extract_windows(x,[3600,7200])
    assert a.shape==(2,10,6,100)
    np.testing.assert_equal(a[:,:,:, -1],x[t-1])
    assert (t<=np.array([[3600],[7200]])).all()
    assert t[0,9]==360
    np.testing.assert_equal(features(np.full((1,6),np.nan))[0],[0,0,0,0,.5,0])


def test_T11_band():
    a=C["trading"]["actions"]
    np.testing.assert_equal(execute([.25,.26,.25,-1],a,.25),[0,.5,.5,-1])
    assert choose(candles(100),{0:np.zeros(100)},C)[1]==.5
    with pytest.raises(ValueError):
        execute([float("nan")],a,0)


def test_T12_common():
    x,o=panel()
    a=common_pair(x.values,o.values,0,1)
    x.loc[~o[1],1]=999
    assert a==common_pair(x.values,o.values,0,1)
    assert not common_pair(x.values[:40],o.values[:40],0,1)
    np.testing.assert_allclose(bh([.01,.05,.9]),[.03,.075,.9])
    rows=[(i,0,5,.001,i/100) for i in range(1,81)]
    assert len(select(rows,C["study2"]["hypergraph"]))==5


def test_measured_coverage_only(tmp_path):
    from ts.data.seconds_fetcher import measured_folds
    from ts.data.rev3_inputs import clock
    ix=clock(C)
    fs=list(split_folds(ix,C))
    with pytest.raises(FileNotFoundError):
        measured_folds(tmp_path,ix,fs)
    for month in set(ix[fs[2].all].strftime("%Y-%m")):
        (tmp_path/(month+".npz")).touch()
    selected,files=measured_folds(tmp_path,ix,fs)
    assert [f.number for f in selected]==[3] and len(files)==15
