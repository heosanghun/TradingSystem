from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ts.alpaca import engine
from ts.alpaca.broker import DATA, PAPER, PaperBroker, Stop, ET
from ts.alpaca.engine import cycle, trading_window
from ts.alpaca.replay import simulate, walk_forward
from ts.alpaca.strategy import STOCKS, WINDOW, CAPITAL, validate


def sample(n=WINDOW):
    dates = pd.bdate_range("2024-01-02", periods=n)
    rng = np.random.default_rng(42)
    result = {}
    for s in STOCKS:
        prices = 100 * np.exp(rng.normal(0, .02, n).cumsum())
        result[s] = pd.DataFrame({"open": prices, "close": prices * rng.uniform(.99, 1.01, n)}, index=dates)
    return result


class FakePaper:
    def __init__(self):
        self.acct = dict(account_number="PA_TEST", status="ACTIVE", trading_blocked=False,
                         account_blocked=False, equity="100000", last_equity="100000", cash="100000")
        self.ts = pd.Timestamp("2025-01-02 09:31", tz=ET)
        self.open = True
        self.portfolio = {}
        self.orders = {}
        self.calls = 0
        self.mode = "ok"
        self.spread = .01
        self.age = 0
        self.bars = sample()

    def account(self):
        return self.acct

    def positions(self):
        return [dict(symbol=s, qty=str(q)) for s, q in self.portfolio.items()]

    def clock(self):
        return dict(timestamp=self.ts.isoformat(), is_open=self.open, next_open="2025-01-03T09:30:00-05:00")

    def history(self, today):
        return self.bars

    def quotes(self):
        return {s: dict(t=(self.ts - pd.Timedelta(seconds=self.age)).isoformat(), bp=100,
                        ap=100+self.spread) for s in STOCKS}

    def lookup(self, client_id):
        return self.orders.get(client_id)

    def pending(self):
        return []

    def submit(self, order):
        self.calls += 1
        if self.mode == "lost":
            raise Stop("timeout")
        if order["side"] == "buy":
            self.portfolio[order["symbol"]] = 1
        else:
            self.portfolio.pop(order["symbol"])
        self.orders[order["client_order_id"]] = dict(order, status="filled", filled_qty="1",
                                                      filled_avg_price=order["limit_price"])
        if self.mode == "delayed":
            raise Stop("timeout")


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setattr(engine, "predict", lambda *args: np.tile([.61, .20, .19], (5, 1)))
    return FakePaper()


def run(api, folder):
    return cycle(api, folder, "PA_TEST", submit=True)


def test_full_cycle_reconciliation_and_exit(api, tmp_path, monkeypatch):
    assert len(cycle(api, tmp_path, "PA_TEST")["orders"]) == 5 and not api.calls
    assert all(o["status"] == "filled" for o in run(api, tmp_path)["orders"])
    monkeypatch.setattr(engine, "predict", lambda *args: np.tile([.10, .60, .30], (5, 1)))
    assert not run(api, tmp_path)["orders"]
    api.ts += pd.Timedelta(days=1)
    api.acct.update(equity="98500")
    exits = run(api, tmp_path)["orders"]
    assert len(exits) == 5 and all(o["side"] == "sell" for o in exits)
    assert not api.portfolio and api.calls == 10


def test_restart_ambiguous_post(api, tmp_path):
    api.mode = "lost"
    for _ in range(2):
        with pytest.raises(Stop, match="Unresolved"):
            run(api, tmp_path)
    assert api.calls == 1


def test_timeout_after_fill(api, tmp_path):
    api.mode = "delayed"
    assert len(run(api, tmp_path)["orders"]) == 5
    assert not run(api, tmp_path)["orders"] and api.calls == 5


@pytest.mark.parametrize("problem", ["closed", "late", "stale", "wide", "loss", "cash", "nan"])
def test_fail_closed(api, tmp_path, problem):
    if problem == "closed":
        api.open = False
    if problem == "late":
        api.ts += pd.Timedelta(minutes=30)
    if problem == "stale":
        api.age = 31
    if problem == "wide":
        api.spread = 1
    if problem == "loss":
        api.acct["equity"] = "99000"
    if problem == "cash":
        api.acct["cash"] = "80"
    if problem == "nan":
        api.spread = np.nan
    run(api, tmp_path)
    assert api.calls == 0


@pytest.mark.parametrize("problem", ["pending", "foreign", "account", "blocked", "partial"])
def test_unmanaged_state(api, tmp_path, problem):
    if problem == "pending":
        api.pending = lambda: [{"id": "foreign"}]
    if problem == "foreign":
        api.portfolio["AAPL"] = 1
    if problem == "account":
        api.acct["account_number"] = "PA_OTHER"
    if problem == "blocked":
        api.acct["trading_blocked"] = True
    if problem == "partial":
        run(api, tmp_path)
        api.portfolio["AAPL"] = .5
    count = api.calls
    with pytest.raises(Stop):
        run(api, tmp_path)
    assert api.calls == count


def test_no_future_data():
    frames = sample(WINDOW + 3)
    before = walk_forward(frames)
    for f in frames.values():
        f.iloc[-2:] *= 1.2
    after = walk_forward(frames)
    np.testing.assert_array_equal(before[:2], after[:2])
    frames["AAPL"] = frames["AAPL"].iloc[1:]
    with pytest.raises(ValueError):
        validate(frames)


def test_cost_and_inventory():
    frames = sample(WINDOW + 2)
    signals = np.array([[[.7, .1, .2]]*5, [[.2, .6, .2]]*5])
    stats, daily, trades = simulate(frames, signals)
    expected = sum(f.open.iloc[-1] - f.open.iloc[-2] for f in frames.values()) - trades.price.sum() * .0005
    assert abs(stats["pnl"] - expected) < 1e-8
    assert len(trades) == 10 and daily.iloc[-1].cash == pytest.approx(CAPITAL+expected)


def test_broker_rejects_live_and_redirect(monkeypatch):
    with pytest.raises(Stop):
        PaperBroker(("AK_TEST", "test"))
    api = PaperBroker(("PK_TEST", "dummy"))
    requests = []

    def redirect(method, url, **kwargs):
        assert not kwargs["allow_redirects"]
        requests.append((method, url))
        return SimpleNamespace(status_code=302)

    monkeypatch.setattr(api.session, "request", redirect)
    with pytest.raises(Stop):
        api.account()
    with pytest.raises(Stop):
        api.quotes()
    with pytest.raises(Stop):
        api.submit(dict(symbol="NVDA", side="buy", qty="2"))
    with pytest.raises(Stop):
        api.submit(dict(symbol="NVDA", side="buy", qty="1", type="limit", time_in_force="day",
                        limit_price="90.00", client_order_id="ts1-test"))
    assert requests == [("GET", PAPER+"/account"), ("GET", DATA+"/stocks/quotes/latest"),
                        ("POST", PAPER+"/orders")]


def test_history_pages_and_session_guard(monkeypatch):
    api = PaperBroker(("PK_TEST", "dummy"))
    dates = pd.bdate_range("2024-01-02", periods=WINDOW)
    rows = [dict(t=t.tz_localize(ET).isoformat(), o=100, c=101) for t in dates]
    pages = [[dict(date=str(t.date())) for t in dates],
             dict(bars={s: rows for s in STOCKS[:2]}, next_page_token="abc"),
             dict(bars={s: rows for s in STOCKS[2:]})]
    monkeypatch.setattr(api, "_request", lambda *a, **k: pages.pop(0))
    today = (dates[-1] + pd.Timedelta(days=1)).date()
    assert validate(api.history(today)).equals(dates)
    pages.extend([[dict(date=str(t.date())) for t in dates], dict(bars={s: rows[1:] for s in STOCKS})])
    with pytest.raises(Stop):
        api.history(today)


def test_dst():
    assert trading_window({"timestamp": "2026-07-06T13:31:00Z", "is_open": True})
    assert not trading_window({"timestamp": "2026-12-15T13:31:00Z", "is_open": True})
