"""Small study-1 execution test. Uses a local torchvision model without downloading weights."""
import numpy as np
import pandas as pd
import torch
from ts.config import load_rev3
from ts.eval.splits_rev3 import Fold
from ts.rev3.studies import study1,positions,baseline
from ts.study1 import encoders


def test_first_study_and_baselines(monkeypatch):
    import ts.rev3.studies as module
    called=[]
    raw=module.execute
    def trace(*args):
        called.append(len(args[0]))
        return raw(*args)
    monkeypatch.setattr(module,"execute",trace)
    original=encoders.resnet18
    monkeypatch.setattr(encoders,"resnet18",lambda weights:original(weights=None))
    cfg,_=load_rev3()
    cfg["study1"]["pretrain_epochs"]=1
    cfg["study1_encoders"].update(xgb_n_estimators=3,regime_confirm_bars=2)
    cfg["study1_ppo"].update(default_rollouts_per_fold=1,experts_per_regime=1,ppo_epochs=1)
    cfg["eval"].update(baseline_rollouts=1,meta_iterations=1,inner_rollouts=1)
    rng=np.random.default_rng(67)
    n=400
    idx=pd.date_range("2021-01-01",periods=n,tz="UTC",freq="h")
    f=Fold(1,np.arange(300),np.arange(300,350),np.arange(350,n))
    v=100*np.exp(rng.normal(0,.02,n).cumsum())
    btc=pd.DataFrame(dict(open=v,high=v+1,low=v-1,close=v,volume=10000.),index=idx)
    images=rng.integers(0,256,size=(n,32,32,3),dtype="uint8")
    tech=encoders.TechnicalIndicatorCalculator().compute(btc).to_numpy()
    out=study1(btc,images,tech,rng.normal(size=(n,768)),f,"concat",0,cfg,torch.device("cpu"))
    assert out["policy"].shape==(n,5)
    for key in ("regime","policy"):
        np.testing.assert_allclose(out[key].sum(1),1,atol=1e-6)
    positions(f,btc,{0:out["policy"]@cfg["trading"]["actions"]},cfg)
    for name in ("PPO","Static","Reptile"):
        b=baseline(name,f,btc,out,0,cfg,torch.device("cpu"))
        assert np.isin(b["weights"],cfg["trading"]["actions"]).all()
    assert called==[50]*4
