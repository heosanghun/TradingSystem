"""Offline, isolated model fixtures. These outputs must never enter the thesis ledger."""
import numpy as np
import torch
import pytest
from ts.config import load_rev3
from ts.study2.hgnn import HGNN
from ts.study2.train_hgnn import combine,train
from ts.study3.teacher_signal import two_action_policy
from ts.study3.distillation import RevisionLoss,ablations
from ts.study3.student_model import Student1DCNN
from ts.study1.encoders import MultimodalStateEncoder


def test_policy():
    for actions in ([-1,-.5,0,.5,1],[0,.25,.5,.75,1]):
        x=np.linspace(actions[0],1,101)
        p=two_action_policy(x,actions)
        np.testing.assert_allclose(p@actions,x,atol=1e-6)
        assert np.all((p>0).sum(1)<=2)
    np.testing.assert_allclose(two_action_policy(.3,[-1,-.5,0,.5,1]),[0,0,.4,.6,0])
    np.testing.assert_allclose(combine(np.array([[.7,.2,.1],[.1,.2,.7]]),np.ones(2),.5),[-.6,.3])


def test_hgnn_forward_train():
    cfg,_=load_rev3()
    s=cfg["study2"]
    s["train"].update(max_epochs=1,batch=12)
    rng=np.random.default_rng(11)
    n=36
    inputs=[rng.normal(size=(n,*shape)).astype("float32") for shape in [(49,6),(49,49),(768,),(3,),(5,)]]
    inputs[1][:]=np.eye(49)
    for mode in ("HGNN","MLP","no_news"):
        a,q,h,state=train(inputs,(np.arange(n)%3,np.arange(n)%2),np.arange(24),np.arange(24,30),s,mode,1,"cpu")
        assert a.shape==(36,3) and q.shape==(36,) and h.shape==(36,128)
        np.testing.assert_allclose(a.sum(1),1,atol=1e-6)


def test_news_fusion():
    for mode in ("multimodal","concat","visual_tech_no_senti"):
        e=MultimodalStateEncoder(pretrained_resnet=False,senti_in_dim=768,modality_mode=mode)
        x=e(torch.randn(2,3,64,64),torch.randn(2,16),torch.randn(2,768))
        assert x.shape==(2,128)


def test_losses():
    cfg,_=load_rev3()
    m=Student1DCNN(input_dim=6,llm_dim=128)
    x=torch.randn(4,6,100)
    logits,values,z=m(x)
    assert z.shape==(4,128)
    for name,weights in ablations(cfg).items():
        loss,*_=RevisionLoss(weights)(logits,torch.full_like(logits,.2),z,torch.randn_like(z),
                                     values.mean(),values.square().mean(),logits.mean())
        m.zero_grad()
        loss.backward(retain_graph=True)
        assert torch.isfinite(loss) and (m.projection_head[-1].weight.grad is None)==(weights[2]==0)


def test_T10_ledger(tmp_path):
    import csv
    from xml.etree import ElementTree
    from ts.rev3.reporting import render,LEDGER
    from ts.ledger import NumberLedger,RunContext
    ctx=RunContext("wp0",enforce_git=False)
    book=NumberLedger(tmp_path/LEDGER,ctx)
    book.record("rev3/S3/mean/sharpe","wp0","sharpe",-.1234,git_commit="fixture",
                config_sha256="test",run_log_path="fixture.log")
    assert render(tmp_path,"test")==1
    with (tmp_path/"reports/tables/wp0.csv").open(encoding="utf-8-sig") as fh:
        row=next(csv.DictReader(fh))
    assert row==book.read_all()[row["number_id"]]
    node=ElementTree.parse(tmp_path/"reports/figures/sharpe.svg").find("{*}g")
    assert node.attrib["data-id"]==row["number_id"] and float(node.attrib["data-value"])==float(row["value"])
    with pytest.raises(ValueError):
        render(tmp_path,"stale")
