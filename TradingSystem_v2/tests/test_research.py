from pathlib import Path
import numpy as np
import pandas as pd
import torch
from timeline import H,FIRST,btc,folds,targets,net,metrics
from teacher import graph_features,fit_predict
from policy import load,target
from encode import hourly_news
from study1 import Fusion
from student import Student


def test_no_gap_or_out_of_range_label():
    t=pd.date_range("2021-01-01",periods=8,freq="h",tz="UTC").delete(4)
    r=targets(pd.DataFrame(dict(open=np.arange(len(t))+1.),index=t))
    assert list(r.notna())==[True,True,False,False,True,False,False]
    assert r.iloc[0]==.5


def test_boundaries():
    d=btc()
    windows=list(folds(d.index,targets(d).notna()))
    assert len(windows)==9
    for key,tr,va,te in windows:
        assert d.index[tr[-1]]+2*H<d.index[va[0]]
        assert d.index[va[-1]]+2*H<d.index[te[0]]
        assert d.index[te[-1]]+2*H<key+pd.DateOffset(months=3)


def test_graph_ignores_future():
    idx=pd.date_range("2020-08-01","2020-10-03",freq="h",tz="UTC")
    r=pd.DataFrame(np.random.default_rng(12).normal(size=(len(idx),10)),index=idx)
    x,e=graph_features(r)
    r.iloc[-10:]*=100.
    y,f=graph_features(r)
    pd.testing.assert_frame_equal(x.iloc[:-10],y.iloc[:-10])
    # Yesterday's altered observations may change the following midnight's graph.
    assert [v for v in e if v[0]<=idx[-10]]==[v for v in f if v[0]<=idx[-10]]
    assert e[-10:]!=f[-10:]


def test_news_at_close_is_next_observation():
    t=pd.date_range("2020-01-01",periods=4,freq="h",tz="UTC")
    out=hourly_news(pd.DataFrame({"published_at":[t[1]]}),np.array([[1.]]),t)
    np.testing.assert_allclose(out[:,0],[0,.08,.0736,.067712],rtol=1e-5)


def test_test_label_mutation_does_not_affect_fit():
    x=np.random.default_rng(42).normal(size=(150,4))
    y=x[:,0].copy()
    idx=[np.arange(90),np.arange(90,120),np.arange(120,150)]
    a=fit_predict("XGB_graph",x,y,*idx)
    y[120:]=999.
    b=fit_predict("XGB_graph",x,y,*idx)
    np.testing.assert_allclose(a[0],b[0])
    assert a[1]==b[1]


def test_cost_includes_gap_close_and_reopen():
    idx=pd.date_range("2020-01-01",periods=5,freq="h",tz="UTC").delete(2)
    np.testing.assert_allclose(net(idx,np.zeros(4),np.ones(4),.001),[-.001]*4)


def test_directional_rule_and_no_future_label():
    z=load().iloc[:20].copy()
    w=target(z)
    z["r"]=100.
    np.testing.assert_allclose(w,target(z))
    assert w.between(0,1).all()
    assert (target(z,risk_scale=2.)<=w).all()


def test_disabled_news_never_changes_scores():
    torch.set_num_threads(2)
    for attn in (0,1):
        model=Fusion(0,attn).eval()
        x=torch.randn(2,512,7,7);t=torch.randn(2,16);n=torch.randn(2,768)
        torch.testing.assert_close(model(x,t,n)[0],model(x,t,n*0)[0])


def test_lob_student_inputs():
    for two in (False,True):
        model=Student(two).eval()
        a,v,p=model(torch.rand(3,40,100))
        assert a.shape==(3,3) and v.shape==(3,4)
        torch.testing.assert_close(a,p)
    for d in pd.read_csv("results/lob_days.csv").day:
        z=np.load("artifacts/"+d+".npz")
        assert z["X"].shape[1:]==(40,100)
        assert np.isfinite(z["X"]).all() and np.all((z["lag"]>0)&(z["lag"]<=5e6))


def test_oos_coverage():
    z=load().loc[FIRST:]
    assert len(z)==19683 and z.fold.nunique()==9 and z.index.is_unique
    pred=pd.read_csv("results/student_predictions.csv")
    assert pred.groupby(["arm","seed"]).utc.nunique().eq(647).all()
    assert pred.groupby(["arm","seed","utc"]).size().max()==1
    assert pd.to_datetime(pred.utc,utc=True).isin(z.index).all()


def test_recalculate_performance():
    s=pd.read_csv("results/performance.csv")
    for mode,d in s.groupby("cost"):
        returns=pd.read_csv("results/"+mode+".csv")
        for m in d.itertuples():
            measured=metrics(returns[m.model].to_numpy())
            assert abs(m.pnl_pct-measured["pnl_pct"])<1e-7


def test_no_v1_imports():
    import ast
    for p in [*Path(".").glob("*.py"),*Path("prior").glob("*.py")]:
        for obj in ast.walk(ast.parse(p.read_text(encoding="utf8"))):
            if isinstance(obj,ast.ImportFrom): assert not (obj.module or "").startswith("ts.")
