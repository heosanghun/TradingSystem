import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from minute_costs import simulate
import pandas as pd


def test_restart_fees_and_delay():
    t=pd.date_range("2026-01-01",periods=4,freq="min",tz="UTC")
    z=pd.DataFrame(dict(segment=[1,1,2,2],spread=2,exit_spread=4,next_bp=0),index=t)
    active=pd.Series(1,index=t)
    ledger=[]
    immediate=simulate(z,active,0,5,ledger)
    assert ledger[0].holding_minutes.tolist()==[2,2]
    assert ledger[0].cost_bp.tolist()==[13,13]
    split=[]
    simulate(z,pd.Series([1,0,0,1],index=t),0,5,split)
    assert split[0].cost_bp.tolist()==[12,13]
    delayed=simulate(z,active,1,5)
    assert immediate["entries"]==delayed["entries"]==2
    assert immediate["cost_mean_bp"]==(6+7)*2/4
    assert delayed["invested"]==2
    assert simulate(z,active*0,0,10)["pnl_pct"]==0
