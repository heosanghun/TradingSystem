import numpy as np
import pandas as pd
import pytest
from ts.config import load_rev3
from ts.data.rev3_reconcile import closed_marks
from ts.eval.execution import simulate


def test_r7_only_proven_no_print_hours():
    cfg,_=load_rev3()
    t=pd.date_range("2021-01-01",periods=90,freq="h",tz="UTC")
    raw=pd.DataFrame(dict(open=101.,high=102.,low=99.,close=100.,volume=200.,num_trades=200),index=t)
    raw.loc[t[5:7]]=np.nan
    with pytest.raises(ValueError):
        closed_marks(raw,{"no_print_hours":[str(t[5])]})
    marked=closed_marks(raw,{"no_print_hours":list(map(str,t[5:7]))})
    assert marked.tradable.sum()==88 and raw.close.isna().sum()==2
    assert marked.close.iloc[5]==100 and marked.volume.iloc[6]==0
    targets=np.ones(90)
    targets[4:]=-1
    result=simulate(marked,targets,cfg)
    assert result.weights[5:8].tolist()==[1,1,-1]
    assert (result.bar_costs[5:7]==0).all()
    with pytest.raises(ValueError):
        closed_marks(raw,{"no_print_hours":list(map(str,t[4:7]))})
