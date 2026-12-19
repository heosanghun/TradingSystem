import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from lob_quotes import sweep
from lob_rebalance import execute


def test_sweep_rejects_unobserved_depth():
    assert np.isnan(sweep([(100,.01)],.02))
    assert np.isclose(sweep([(100,.01),(101,.03)],.02),100.5)


def test_inventory_carry_and_gap():
    a = pd.DataFrame(dict(buy=[101.]*3,bid=[99.]*3,sell=[99.]*3),
                     index=pd.to_datetime(['2023-01-01 00:00','2023-01-01 01:00','2023-01-03 00:00'],utc=True))
    b = execute(a,np.array([.25,.25,.25]),0)
    assert np.isclose(b.net_bp.iloc[0],-25.)
    assert np.isclose(b.net_bp.iloc[-1],-50.)
    assert np.isclose(np.prod(1+b.net_bp.iloc[:2]/1e4),.995)
    assert execute(a,np.zeros(3),5).net_bp.eq(0).all()


def test_inference_without_teacher():
    import torch
    from revision_student import train
    from student import DEV
    torch.set_num_threads(1)
    x = torch.zeros(8,40,100,device=DEV)
    w = torch.full((6,),.25,device=DEV)
    y = torch.zeros(6,device=DEV,dtype=torch.long)
    for scalar in (True,False):
        a,pred,ep = train(7,x,y,w,np.arange(4),np.arange(4,6),np.arange(6,8),scalar)
        assert a.shape==pred.shape==(2,) and 1<=ep<=8 and np.all((a>=0)&(a<=1))

