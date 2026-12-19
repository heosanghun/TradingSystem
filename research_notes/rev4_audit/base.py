"""Offline rev3 research replay. Use python -B. Never connects to an exchange."""
from pathlib import Path
import hashlib, sys, json
import pandas as pd
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
REV=Path("C:/workspace/TradingSystem_rev3")
RUN=REV/"runs/rev3"
OUT=HERE/"results"
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(REV/"src"))
from ts.eval.execution import simulate, execute
from ts.eval.splits_rev3 import split_folds
from ts.data.rev3_reconcile import closed_marks
CFG=json.loads((REV/"configs/rev3.json").read_text())
A=np.array(CFG["trading"]["actions"],float)
def bars():
    path=ROOT/"data/cache/btcusdt_1h_20200801_20231231.parquet"
    ev=json.loads((REV/"reports/01_trade_sequence.json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==ev["hourly_sha256"]
    frame=pd.read_parquet(path)
    assert frame.index.is_unique and frame.index.is_monotonic_increasing
    return closed_marks(frame.reindex(pd.date_range("2020-08-01","2023-12-31 23:00",freq="h",tz="UTC")),ev)
def score(df,w,fee=1):
    cfg={**CFG,"cost":dict(CFG["cost"])}
    for key in ["fee","eta","kappa"]: cfg["cost"][key]*=fee
    assert len(df)==len(w) and np.isfinite(w).all() and np.abs(w).max()<=1
    result=simulate(df,np.asarray(w,float),cfg)
    pos=result.weights
    m=result.summary.to_dict()
    m.update(cash_pct=100*np.mean(pos==0),long_hours=int(sum(pos>0)),short_hours=int(sum(pos<0)),
             entries=int(sum((pos!=0)&(np.r_[0,pos[:-1]]==0))),gross_pct=100*(np.prod(1+result.bar_gross_returns)-1))
    return m,result
