"""Daily paper order lifecycle, with durable intent and broker reconciliation."""
from __future__ import annotations

import hashlib
import json
import math
import time

import pandas as pd

from .broker import ET, Stop
from .strategy import STOCKS, MAX_PRICE, LOSS_GATE, features, predict, target

TERMINAL = {"filled", "canceled", "expired", "rejected"}


def snapshot(api):
    acct, clock = api.account(), api.clock()
    positions, pending = api.positions(), api.pending()
    return {"status": acct["status"], "cash": float(acct["cash"]), "equity": float(acct["equity"]),
            "daily_pnl": round(float(acct["equity"]) - float(acct["last_equity"]), 2),
            "positions": {p["symbol"]: {"qty": p["qty"], "unrealized_pl": p.get("unrealized_pl")}
                          for p in positions}, "pending": len(pending),
            "market_open": clock["is_open"], "timestamp": clock["timestamp"], "next_open": clock["next_open"]}


def trading_window(clock):
    t = pd.Timestamp(clock["timestamp"]).tz_convert(ET)
    return clock["is_open"] is True and (9, 30) <= (t.hour, t.minute) < (10, 0)


def check_account(acct, expected):
    if not expected or expected != acct["account_number"] or not expected.startswith("PA"):
        raise Stop("Wrong paper account")
    if (acct["status"] != "ACTIVE" or acct["trading_blocked"] is not False
            or acct["account_blocked"] is not False or acct.get("trade_suspended_by_user", False)):
        raise Stop("Trading unavailable")
    cash, equity, last = (float(acct[k]) for k in ("cash", "equity", "last_equity"))
    if not all(map(math.isfinite, (cash, equity, last))) or min(equity, last) <= 0:
        raise Stop("Bad account values")
    return cash, equity <= last * (1 - LOSS_GATE)


def price_for(quote, side, now):
    age = (now - pd.Timestamp(quote["t"])).total_seconds()
    bid, ask = float(quote["bp"]), float(quote["ap"])
    if not (-2 <= age <= 30 and 1 <= bid <= ask <= bid * 1.003 and math.isfinite(ask)):
        raise Stop("Stale/invalid IEX quote or spread over 0.3%")
    return round(ask if side == "buy" else bid, 2)


def receipt(api, path, order):
    """Resolve an intent via its ID. A missing or ambiguous reply never triggers another POST."""
    result = api.lookup(order["client_order_id"])
    if not result or any(result[k] != order[k] for k in ("client_order_id", "symbol", "side")):
        raise Stop("Unresolved intent: " + order["client_order_id"])
    status = result["status"]
    filled = float(result["filled_qty"])
    if status == "filled" and filled != 1 or status in TERMINAL - {"filled"} and filled != 0:
        raise Stop("Partial fill requires review")
    record = dict(order, status=status, filled_qty=filled, filled_avg_price=result.get("filled_avg_price"))
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record), encoding="utf-8")
    temp.replace(path)
    return record


def reconcile(api, folder):
    expected = {}
    for path in sorted(folder.glob("ts1-*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("status") not in TERMINAL:
            row = receipt(api, path, row)
        if row["status"] not in TERMINAL:
            raise Stop("Prior order still pending")
        if row["status"] == "filled":
            if row["side"] == "buy":
                expected[row["symbol"]] = 1
            else:
                expected.pop(row["symbol"])
    actual = {p["symbol"]: float(p["qty"]) for p in api.positions()}
    if actual != expected or api.pending():
        raise Stop("Unmanaged position, account mismatch or open order")
    return expected


def cycle(api, root, expected, submit=False):
    acct = api.account()
    cash, blocked = check_account(acct, expected)
    clock = api.clock()
    now = pd.Timestamp(clock["timestamp"]).tz_convert(ET)
    if not trading_window(clock):
        return {"state": "outside_window", "next_open": clock["next_open"]}
    folder = root / hashlib.sha256(expected.encode()).hexdigest()[:16]
    folder.mkdir(parents=True, exist_ok=True)
    held = reconcile(api, folder)
    frames = api.history(now.date())
    if tuple(frames) != STOCKS:
        raise Stop("Unexpected symbols")
    probs = predict(*features(frames))
    quotes = api.quotes()
    report = {"state": "paper" if submit else "preview", "as_of": str(frames[STOCKS[0]].index[-1].date()),
              "entry_blocked": blocked, "signals": {}, "orders": []}
    intents = []
    for s, p in zip(STOCKS, probs):
        qty = held.get(s, 0)
        desired = target(p, qty)
        info = {"prob_bull_bear_sideways": p.tolist(), "held": qty, "target": desired}
        report["signals"][s] = info
        if desired == qty:
            continue
        client_id = f"ts1-{now:%Y%m%d}-{s}"
        path = folder / (client_id + ".json")
        if path.exists() or api.lookup(client_id) is not None:
            info["skip"] = "already attempted"
            continue
        side = "buy" if desired else "sell"
        try:
            price = price_for(quotes[s], side, pd.Timestamp(api.clock()["timestamp"]))
        except Stop as exc:
            info["skip"] = str(exc)
            continue
        if side == "buy":
            if blocked or price > MAX_PRICE or price > cash:
                info["skip"] = "loss gate, cash or price cap"
                continue
            cash -= price
        order = dict(symbol=s, side=side, qty="1", type="limit", time_in_force="day",
                     limit_price=f"{price:.2f}", client_order_id=client_id)
        if not submit:
            report["orders"].append(order)
            continue
        fresh = api.clock()
        if not trading_window(fresh) or pd.Timestamp(fresh["timestamp"]).tz_convert(ET).date() != now.date():
            raise Stop("Trading window ended")
        with path.open("x", encoding="utf-8") as handle:
            json.dump(order, handle)
        try:
            api.submit(order)
        except Stop:
            # A timed-out write may already have reached Alpaca.
            receipt(api, path, order)
        intents.append((path, order))
    for path, order in intents:
        for attempt in range(6):
            result = receipt(api, path, order)
            if result["status"] in TERMINAL:
                break
            if attempt < 5:
                time.sleep(2)
        report["orders"].append(result)
    return report
