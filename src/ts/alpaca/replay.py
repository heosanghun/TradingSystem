"""Offline, walk-forward replay of small, cash-only paper experiments."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ts.config import PROJECT_ROOT
from ts.eval.metrics import compute_performance_summary
from .strategy import (STOCKS, ETFS, CAPITAL, WINDOW, LOSS_GATE, MAX_PRICE,
                       features, predict, target, validate)


def load_history(kind):
    if kind == "stocks":
        folder = PROJECT_ROOT / "_gh_refs/HyperGraphTrading/data/raw/prices"
        frames = {}
        for symbol in STOCKS:
            data = pd.read_csv(folder / f"{symbol}.csv")
            data.index = pd.to_datetime(data.date.str[:10])
            frames[symbol] = data[["open", "close"]]
        return frames
    if kind != "etfs":
        raise ValueError("Unknown universe")
    frames = {}
    for symbol in ETFS:
        bars = pd.read_parquet(PROJECT_ROOT / f"data/cache/{symbol.lower()}_1h.parquet")
        if bars.attrs.get("timestamp_semantics") != "bar_open":
            raise ValueError("Unknown timestamp convention")
        # Use a fixed intraday slice to avoid mixed 09:00 and shortened trading days.
        bars = bars.tz_convert("America/New_York").between_time("10:00", "12:00")
        grouped = bars.groupby(bars.index.tz_localize(None).normalize())
        if not (grouped.size() == 3).all() or not bars.index.is_unique:
            raise ValueError("Incomplete hourly slice")
        frames[symbol] = grouped.agg({"open": "first", "close": "last"})
    return frames


def walk_forward(frames):
    x, opens = features(frames)
    return np.stack([predict(x[i-WINDOW:i], opens[i-WINDOW:i]) for i in range(WINDOW, len(x))])


def simulate(frames, signals, bps=5, benchmark=False):
    dates = validate(frames)
    cash = CAPITAL
    shares = dict.fromkeys(frames, 0)
    equity = [float(cash)]
    weights, daily, trades = [], [], []
    for i in range(WINDOW, len(dates)):
        day = dates[i].date().isoformat()
        current = {s: float(f.open.iloc[i]) for s, f in frames.items()}
        opening_equity = cash + sum(shares[s] * p for s, p in current.items())
        blocked = opening_equity <= equity[-1] * (1 - LOSS_GATE)
        for j, (s, price) in enumerate(current.items()):
            desired = 1 if benchmark else target(signals[i-WINDOW, j], shares[s])
            delta = desired - shares[s]
            if not delta or (delta > 0 and (price > MAX_PRICE or blocked or cash < price * (1 + bps/10000))):
                continue
            cost = price * bps / 10000
            cash -= delta * price + cost
            shares[s] += delta
            trades.append(dict(date=day, symbol=s, side="buy" if delta > 0 else "sell",
                               qty=1, price=price, cost=cost, cash=cash))
        value = sum(shares[s] * float(f.close.iloc[i]) for s, f in frames.items())
        equity.append(cash + value)
        weights.append(value / equity[-1])
        daily.append(dict(date=day, equity=equity[-1], cash=cash, exposure=value, **shares))
    eq = np.array(equity)
    summary = compute_performance_summary(eq, np.diff(eq)/eq[:-1], np.array(weights),
                                          bars_per_year=252).to_dict()
    # Underlying helper's active-bar win rate excludes sell days. Do not report it as a trade win rate.
    for key in ("win_rate_pct", "avg_turnover"):
        del summary[key]
    summary.update(pnl=equity[-1]-CAPITAL, orders=len(trades), buys=sum(t["side"]=="buy" for t in trades),
                   costs=sum(t["cost"] for t in trades), mean_exposure_pct=100*float(np.mean(weights)),
                   end_shares=shares, one_way_bps=bps)
    return summary, pd.DataFrame(daily), pd.DataFrame(trades, columns=[
        "date", "symbol", "side", "qty", "price", "cost", "cash"])


def replay(kind, folder):
    frames = load_history(kind)
    dates = validate(frames)
    signals = walk_forward(frames)
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for i, group in enumerate(signals, WINDOW):
        for symbol, p in zip(frames, group):
            records.append([dates[i-1].date(), dates[i].date(), symbol, *p])
    pd.DataFrame(records, columns=["as_of", "trade_date", "symbol", "bull", "bear", "sideways"]).to_csv(
        folder / "signals.csv", index=False)
    report = dict(universe=list(frames), data_start=str(dates[0].date()), sessions=len(dates),
                  start=str(dates[WINDOW].date()), end=str(dates[-1].date()), initial_cash=CAPITAL)
    for name, bps, baseline in (("ai", 5, False), ("hold", 5, True), ("ai_0bp", 0, False), ("ai_10bp", 10, False)):
        stats, daily, trades = simulate(frames, signals, bps, baseline)
        report[name] = stats
        if bps == 5:
            daily.to_csv(folder / f"{name}_equity.csv", index=False)
            trades.to_csv(folder / f"{name}_trades.csv", index=False)
    (folder / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
