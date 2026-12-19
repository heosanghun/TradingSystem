"""Run the existing BTC paper decision loop on local historical bars only."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from ts.baselines import study3_paper as paper
from ts.data.minute_coverage import with_tail
from ts.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, SystemConfig


def main():
    cfg = SystemConfig.from_json(DEFAULT_CONFIG_PATH)
    path = paper.OUT / "student.pt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    saved = torch.load(path,weights_only=True,map_location="cpu")
    if saved["report"]["config"] != cfg.config_sha256:
        raise ValueError("model configuration differs")
    model = paper.Student1DCNN()
    model.load_state_dict(saved["model"])
    model.eval()
    data = {k:pd.read_parquet(PROJECT_ROOT/f"data/cache/btcusdt_{k}_20200801_20231231.parquet")
            for k in ["1m","1h"]}

    data["1m"]=with_tail(data["1m"])

    def market(route, **kwargs):
        if route == "time":
            return {"serverTime":boundary+2000}
        if route == "ticker/bookTicker":
            mid=float(data["1h"].loc[cut-pd.Timedelta(hours=1),"close"])
            return dict(bidPrice=mid*.99995,askPrice=mid*1.00005)
        if route != "klines" or kwargs["endTime"]!=boundary-1:
            raise AssertionError("Unexpected request")
        table=data[kwargs["interval"]]
        i=table.index.searchsorted(cut)
        bars=table.iloc[i-kwargs["limit"]:i]
        step=paper.HOUR if kwargs["interval"]=="1h" else paper.MINUTE
        return [[dt.value//1000000,r.open,r.high,r.low,r.close,r.volume,
                 dt.value//1000000+step-1,0,r.num_trades,r.taker_buy_base_vol]
                for dt,r in bars.iterrows()]

    with TemporaryDirectory() as tmp, patch.object(paper,"get_public",market), patch.object(
            paper.time,"time",side_effect=lambda:boundary/1000+2):
        book=Path(tmp)/"offline.sqlite3"
        db=paper.open_book(book)
        try:
            for i,cut in enumerate(pd.date_range("2023-12-31 01:00",periods=24,tz="UTC",freq="h")):
                boundary=cut.value//1000000
                paper.decide(db,model,digest,cfg,boundary,boundary+1000)
                if i==11:
                    db.close()
                    db=paper.open_book(book)
                if paper.decide(db,model,digest,cfg,boundary,boundary+1000)!="Hourly close already recorded":
                    raise ValueError("duplicate not blocked")
            ledger=pd.read_sql_query("select * from decisions order by bar_end_ms",db)
            if len(ledger)!=24 or not ledger.bar_end_ms.is_unique:
                raise ValueError("decision count")
            np.testing.assert_allclose(ledger.btc,ledger.delta_btc.cumsum())
            np.testing.assert_allclose(ledger.cash,10000-(ledger.delta_btc*ledger.price+ledger.cost_usdt).cumsum())
            np.testing.assert_allclose(ledger.equity,ledger.cash+ledger.btc*ledger.price)
            # Exercise non-zero fills separately from the model's actual decisions.
            probe=paper.open_book(Path(tmp)/"fixture.sqlite3")
            try:
                for cut,action in zip(pd.date_range("2023-12-30 01:00",periods=2,tz="UTC",freq="h"),[3,2]):
                    boundary=cut.value//1000000
                    with patch.object(paper,"execute_student_actions",return_value=np.array([action])):
                        paper.decide(probe,model,digest,cfg,boundary,boundary+1000)
                z=pd.read_sql_query("select * from decisions order by bar_end_ms",probe)
                if not (z.delta_btc.iloc[0]>0 and z.delta_btc.iloc[1]<0 and (z.cost_usdt>0).all()):
                    raise ValueError("synthetic fill reconciliation")
                np.testing.assert_allclose(z.cash,10000-(z.delta_btc*z.price+z.cost_usdt).cumsum())
                np.testing.assert_allclose(z.btc,z.delta_btc.cumsum())
            finally:
                probe.close()
            print(json.dumps(dict(mode="historical_only",n=len(ledger),duplicates_blocked=24,fixture_fills=2,
                             trades=int(ledger.delta_btc.ne(0).sum()),restarts=1,accounting="pass")))
        finally:
            db.close()


if __name__=="__main__":
    main()
