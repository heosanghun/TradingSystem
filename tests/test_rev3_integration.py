"""Short in-memory examples. No empirical measurements or exchange I/O."""
import numpy as np
import pandas as pd
import torch
from ts.config import load_rev3
from ts.eval.splits_rev3 import Fold
from ts.rev3.studies import study2,study3,positions
from ts.study3.teacher_signal import rev3_teacher


def test_fold_transfer(monkeypatch):
    import ts.rev3.studies as module
    calls=[]
    original=module.execute
    def trace(*args):
        calls.append(len(args[0]))
        return original(*args)
    monkeypatch.setattr(module,"execute",trace)
    rng=np.random.default_rng(44)
    n=360
    cfg,_=load_rev3()
    cfg["study2"]["train"].update(max_epochs=1,lambda_risk=[1.0],batch=32)
    cfg["study3"]["train"].update(epochs=1,batch=64)
    f=Fold(1,np.arange(200),np.arange(200,280),np.arange(280,n))
    t=pd.date_range("2021-01-01",periods=n,freq="h",tz="UTC")
    v=100*np.exp(rng.normal(0,.01,n).cumsum())
    b=pd.DataFrame(dict(open=v,close=v,high=v+1,low=v-1,volume=1e6),index=t)
    nodes=rng.normal(size=(n,5,6))
    nodes[:,:,-1]=1
    p=np.broadcast_to(np.eye(5),(n,5,5))
    x=rng.normal(size=(n,32)).astype("float32")
    s=dict(regime=np.full((n,3),1/3),policy=np.full((n,5),.2))
    sec=rng.normal(size=(n,10,6,100)).astype("float32")
    for model,student in [("HGNN","S3"),("XGBoost","XGB_policy")]:
        r,_,_=study2(f,b,nodes,p,x,s,model,0,cfg,"cpu")
        teacher=rev3_teacher(f,t,0,r["alpha"],r["q"],r["target"],
                             cfg["trading"]["actions"],r.get("hidden"))
        result,net,log=study3(f,b,sec,teacher,student,0,cfg,"cpu")
        assert len(log)==1 and np.isfinite(result["loss"])
        assert len(result["weights"])==80 and net.conv1.in_channels==6
        assert ("h_teacher" in teacher)==(model=="HGNN")
    assert calls==[80]*4


def test_verified_trade_and_kline_zip(tmp_path):
    from ts.data.seconds_fetcher import read_month,sha
    import zipfile
    for mode,rows in (("spot_trades","1,10,2,20,1601510400000,False,True\n2,12,3,36,1601510400999,True,True\n"),
                      ("binance_vision","1601510400000000,10,12,10,12,5,1601510400999999,56,2,2,20,0\n")):
        z=tmp_path/(mode+".zip")
        with zipfile.ZipFile(z,"w") as f:
            f.writestr("x.csv",rows)
        (tmp_path/(z.name+".CHECKSUM")).write_text(sha(z))
        a,info=read_month(z,"2020-10",mode,chunksize=1)
        np.testing.assert_equal(a[0],[12,10,12,5,2,2])
        assert info["observed"]==1


def test_teacher_archives_with_seed(tmp_path):
    from ts.rev3.pipeline import Run
    job=Run.__new__(Run)
    job.cfg,_=load_rev3()
    job.root=tmp_path
    job.out=tmp_path/"runs/rev3"
    job.commit="fixture"
    job.info={}
    f=Fold(1,np.arange(12),np.arange(12,15),np.arange(15,20))
    job.folds=[f]
    job.idx=pd.date_range("2020-10-01",periods=20,freq="h",tz="UTC")
    for n in (6,7):
        job.folder(n).mkdir(parents=True)
    job.stage=6
    for name in ("HGNN","XGBoost"):
        for seed in range(3):
            d=dict(indices=f.all,alpha=np.full((20,3),1/3),q=np.zeros(20),target=np.linspace(-1,1,20))
            if name=="HGNN":
                d.update(hidden=np.ones((20,128)))
            job.save(name,seed,f,**d)
    job.stage=7
    job.teacher()
    with np.load(job.folder(6)/"teacher_signals.npz") as z:
        assert z["h_teacher"].shape==(60,128)
        np.testing.assert_equal(z["seed"],np.repeat([0,1,2],20))
        np.testing.assert_allclose(z["p_teacher"]@job.cfg["trading"]["actions"],z["w_star"],atol=1e-6)
    assert "h_teacher" not in job.load(7,"XGBoost",2,f)
    assert (job.load(7,"HGNN",2,f)["seed"]==2).all()


def test_record_non_project_cannot_publish(tmp_path):
    from ts.rev3.reporting import record,LEDGER
    cfg,_=load_rev3()
    reasons=record(tmp_path,"study3",{"S3/mean":{"sharpe":0.}},cfg,tmp_path/"log")
    assert reasons and not (tmp_path/LEDGER).exists()
    assert (tmp_path/"ledger/provisional_rev3.csv").exists()


def test_cost_consistency():
    from ts.study3.distillation import student_rewards
    from ts.eval.execution import performance
    from ts.eval.cost_model import compute_wilder_atr
    cfg,_=load_rev3()
    idx=pd.date_range("2021-05-01",periods=80,freq="h",tz="UTC")
    v=100+np.sin(np.arange(80)*.5)
    b=pd.DataFrame(dict(open=v+.4,close=v,high=v+1,low=v-1,volume=1e6),index=idx)
    w=np.resize(np.array([0,.5,-1.,1.]),80)
    atr=compute_wilder_atr(b.high,b.low,b.close,cfg["cost"]["atr"])
    context=(b.open.to_numpy()[1:],atr[:-1],b.volume.to_numpy()[:-1],cfg["trading"]["capital"],cfg["cost"])
    rewards=student_rewards(w[:-1],np.diff(v)/v[:-1],context,np.ones(len(v)-1,bool))
    _,ret=performance(b,w,cfg)
    np.testing.assert_allclose(rewards,ret[1:],atol=1e-7)


def test_latency_artifacts(tmp_path,monkeypatch):
    monkeypatch.setattr(torch.cuda,"device_count",lambda:0)
    from ts.rev3.pipeline import Run
    from ts.rev3.timing import benchmark
    from ts.study2.hgnn import HGNN
    from ts.study3.student_model import Student1DCNN
    run=Run.__new__(Run)
    run.out=tmp_path
    run.cfg,_=load_rev3()
    run.cfg["eval"]["latency"]=3
    run.commit="fixture"
    f=Fold(1,np.arange(12),np.arange(12,15),np.arange(15,20))
    run.folds=[f]
    for n in (6,8):
        run.folder(n).mkdir()
    rng=np.random.default_rng(12)
    np.savez(run.folder(6)/"latency.npz",rng.normal(size=(3,49,6)),
             np.repeat(np.eye(49)[None],3,axis=0),rng.normal(size=(3,768)),
             np.full((3,3),1/3),np.full((3,5),.2),k=.25)
    np.save(run.folder(8)/"latency.npy",rng.normal(size=(3,6,100)).astype("float32"))
    torch.save(HGNN().state_dict(),run.file(6,"HGNN",0,f).with_suffix(".pt"))
    torch.save(Student1DCNN(input_dim=6,llm_dim=128).state_dict(),run.file(8,"S3",0,f).with_suffix(".pt"))
    run.stage=8
    run.save("S3",0,f,mean=np.zeros((1,1,6,1)),std=np.ones((1,1,6,1)))
    hardware,times=benchmark(run)
    for model in ("teacher","student"):
        assert times[model+"_cpu/mean"]["n_runs"]==3
