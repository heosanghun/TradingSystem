"""Exercise the paper REST adapter with an in-memory, zero-network fill simulator."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pandas as pd

from ts.alpaca.broker import DATA, PAPER, ET, PaperBroker
from ts.alpaca.engine import cycle
from ts.alpaca.replay import load_history
from ts.alpaca.strategy import WINDOW, CAPITAL
from ts.config import PROJECT_ROOT


class ReplayTransport:
    """Emulate Alpaca HTTP responses at the open using local stock data only."""
    def __init__(self, frames):
        self.dates = next(iter(frames.values())).index
        self.i = WINDOW
        self.cash = CAPITAL
        self.fills = {}
        self.held = set()
        self.rows = {s: [{"t": d.tz_localize(ET).isoformat(), "o": r.open, "c": r.close}
                         for d, r in f.iterrows()] for s, f in frames.items()}

    def request(self, method, url, *, params, json, **kwargs):
        def ok(value):
            return SimpleNamespace(status_code=200, json=lambda: value)

        i = self.i
        day = self.dates[i]
        timestamp = (day.tz_localize(ET) + pd.Timedelta(hours=9, minutes=31)).isoformat()
        if method == "POST":
            assert url == PAPER + "/orders"
            s = json["symbol"]
            cid = json["client_order_id"]
            assert cid not in self.fills and (s in self.held) == (json["side"] == "sell")
            price = float(json["limit_price"])
            if json["side"] == "buy":
                self.held.add(s)
                self.cash -= price
            else:
                self.held.remove(s)
                self.cash += price
            self.fills[cid] = dict(json, status="filled", filled_qty="1", filled_avg_price=str(price))
            return ok(self.fills[cid])
        if url == PAPER + "/account":
            return ok(dict(account_number="PA_SIM", status="ACTIVE", trading_blocked=False,
                           account_blocked=False, cash=self.cash,
                           equity=self.cash + sum(self.rows[s][i]["o"] for s in self.held),
                           last_equity=self.cash + sum(self.rows[s][i-1]["c"] for s in self.held)))
        if url == PAPER + "/clock":
            return ok(dict(is_open=True, timestamp=timestamp))
        if url == PAPER + "/positions":
            return ok([dict(symbol=s, qty="1") for s in self.held])
        if url == PAPER + "/orders":
            return ok([])
        if url == PAPER + "/orders:by_client_order_id":
            item = self.fills.get(params["client_order_id"])
            return ok(item) if item else SimpleNamespace(status_code=404)
        if url == PAPER + "/calendar":
            return ok([dict(date=str(d.date())) for d in self.dates[i-WINDOW:i]])
        if url == DATA + "/stocks/bars":
            assert params["end"][:10] < str(day.date())
            return ok(dict(bars={s: rows[i-WINDOW:i] for s, rows in self.rows.items()}))
        if url == DATA + "/stocks/quotes/latest":
            return ok(dict(quotes={s: dict(t=timestamp, bp=rows[i]["o"] * .9995,
                                          ap=rows[i]["o"] * 1.0005) for s, rows in self.rows.items()}))
        raise AssertionError(url)


def main():
    folder = PROJECT_ROOT / "runs/alpaca/replay/stocks"
    reference = pd.read_csv(folder / "ai_trades.csv")
    api = PaperBroker(("PK_SIMULATION", "simulation"))
    sim = ReplayTransport(load_history("stocks"))
    api.session = sim
    records = []
    with TemporaryDirectory() as tmp:
        for i in range(WINDOW, len(sim.dates)):
            sim.i = i
            report = cycle(api, Path(tmp), "PA_SIM", submit=True)
            for order in report["orders"]:
                records.append(dict(date=str(sim.dates[i].date()), **order))
    fills = pd.DataFrame(records)
    cols = ["date", "symbol", "side"]
    pd.testing.assert_frame_equal(reference[cols], fills[cols], check_dtype=False)
    fills.to_csv(folder / "simulated_rest_orders.csv", index=False)
    result = dict(mode="offline_simulated_rest", sessions=len(sim.dates)-WINDOW, matched_orders=len(fills),
                  unique_ids=fills.client_order_id.nunique(), remaining=sorted(sim.held))
    (folder / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
