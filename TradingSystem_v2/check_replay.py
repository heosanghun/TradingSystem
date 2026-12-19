"""Read-only comparison of a local development replay with archived references."""
from pathlib import Path
import hashlib
import json
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def check(name):
    if not name.replace("_","").isalnum():
        raise ValueError(name)
    target=ROOT/"artifacts"/"replays"/name
    manifest=json.loads((target/"validated.json").read_text())
    for fn,h in manifest.items():
        if digest(target/"results"/fn)!=h:
            raise ValueError("output changed: "+fn)
    ref=ROOT/"results"
    result=target/"results"
    files=set(manifest)|{"example.json","news.json","revision/hourly_students.csv","revision/students.csv"}
    files.remove("lob_days.csv")
    for fn in files:
        if digest(ref/fn)!=digest(result/fn):
            raise ValueError("non-identical replay: "+fn)
    orig=pd.read_csv(ref/"lob_days.csv")
    now=pd.read_csv(result/"lob_days.csv")
    pd.testing.assert_frame_equal(orig,now.drop(columns="sha256"),check_exact=True)
    for row in now.itertuples():
        if digest(target/"artifacts"/(row.day+".npz"))!=row.sha256:
            raise ValueError(row.day)
    print("Identical files:",len(files),"identical inventory rows with added SHA-256:", len(now))
    ledger=pd.read_csv(ref/"recovery/depth_trades_5bp.csv")
    cost=pd.read_csv(ref/"recovery/minute_costs.csv")
    x=cost.query("strategy=='depth' and one_way_fee_bp==5 and delay_minutes==0").iloc[0]
    if len(ledger)!=x.entries or ledger.holding_minutes.sum()!=x.invested:
        raise ValueError("positions")
    np.testing.assert_allclose([ledger.gross_bp.sum()/x.n,ledger.cost_bp.sum()/x.n,
                                100*np.expm1(np.log1p(ledger.net_pct/100).sum())],
                               [x.gross_mean_bp,x.cost_mean_bp,x.pnl_pct],rtol=1e-10)
    print("Reconciled round trips:",len(ledger))


if __name__=="__main__":
    import sys
    check(sys.argv[1])
