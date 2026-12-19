"""Study 3 forward paper account. All exchange requests are public market-data GETs."""
import argparse
import hashlib
import io
import json
import logging
import math
import sqlite3
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
import torch

from ts.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, SystemConfig
from ts.data.lob_processor import LOBWindowProcessor
from ts.eval.cost_model import compute_phase2_step_cost_rate, compute_wilder_atr
from ts.study1.ppo_expert import ACTION_WEIGHTS
from ts.study3.student_model import Student1DCNN, execute_student_actions


OUT = PROJECT_ROOT / "runs/study3_paper"
HOUR = 3_600_000
MINUTE = 60_000
BASE = "https://data-api.binance.vision/api/v3/"


def get_public(path, **params):
    response = requests.get(BASE + path, params=params, timeout=(3, 6))
    response.raise_for_status()
    return response.json()


def server_now():
    timestamp = int(get_public("time")["serverTime"])
    if abs(timestamp - time.time() * 1000) > 30_000:
        raise ValueError("Market clock is stale or local clock is incorrect")
    return timestamp


def bars(interval, step, count, boundary):
    rows = get_public("klines", symbol="BTCUSDT", interval=interval, limit=count, endTime=boundary-1)
    opens = [int(r[0]) for r in rows]
    if opens != list(range(boundary-count*step, boundary, step)):
        raise ValueError("Missing or stale " + interval + " bars")
    for r in rows:
        if int(r[6]) != int(r[0])+step-1:
            raise ValueError("Unexpected close time")
    values = np.asarray([[r[i] for i in (1, 2, 3, 4, 5, 8, 9)] for r in rows], dtype=float)
    if not np.isfinite(values).all() or (values[:, :4] <= 0).any() or (values[:, 4:] < 0).any():
        raise ValueError("Invalid market values")
    return pd.DataFrame(values, columns=["open","high","low","close","volume","num_trades",
                                         "taker_buy_base_vol"], index=pd.to_datetime(opens, unit="ms", utc=True))


def open_book(path):
    db = sqlite3.connect(path, timeout=15)
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS account (id INTEGER PRIMARY KEY CHECK(id=1), "
                   "created_utc TEXT, initial_cash REAL, model_sha256 TEXT)")
        db.execute("INSERT OR IGNORE INTO account VALUES (1, ?, 10000, NULL)",
                   (datetime.now(timezone.utc).isoformat(),))
        db.execute("CREATE TABLE IF NOT EXISTS decisions (bar_end_ms INTEGER PRIMARY KEY, "
                   "observed_ms INTEGER, target REAL, probabilities TEXT, price REAL, delta_btc REAL, "
                   "cost_usdt REAL, cash REAL, btc REAL, equity REAL)")
    return db


def decide(db, model, digest, cfg, boundary, initial_ms):
    if initial_ms - boundary > 120_000:
        return "Waiting for the next hourly close"
    if db.execute("SELECT 1 FROM decisions WHERE bar_end_ms>=?", (boundary,)).fetchone():
        return "Hourly close already recorded"
    frame = bars("1m", MINUTE, 100, boundary)
    hours = bars("1h", HOUR, 200, boundary)
    window, _ = LOBWindowProcessor().extract_from_subbar_klines(frame, 99)
    with torch.inference_mode():
        probs = model.act_online(torch.from_numpy(window[None]))[1].numpy()
    if not np.isfinite(probs).all() or not np.isclose(probs.sum(), 1):
        raise ValueError("Invalid model probabilities")
    atr = compute_wilder_atr(hours.high, hours.low, hours.close, cfg.evaluation.phase2_atr_period)[-1]
    with db:
        db.execute("BEGIN IMMEDIATE")
        initial, pinned = db.execute("SELECT initial_cash, model_sha256 FROM account WHERE id=1").fetchone()
        if pinned is not None and pinned != digest:
            raise ValueError("Checkpoint differs from the one used by this account")
        last = db.execute("SELECT bar_end_ms,target,cash,btc FROM decisions ORDER BY bar_end_ms DESC LIMIT 1").fetchone()
        if last and last[0] >= boundary:
            return "Hourly close already recorded"
        _, prev_target, cash, btc = last or (0, 0., initial, 0.)
        previous_action = int(np.flatnonzero(ACTION_WEIGHTS == prev_target)[0])
        action = execute_student_actions(probs, cfg.study3.action_confidence_threshold,
                                         cfg.study3.action_smoothing_span, previous_action)[0]
        quote = get_public("ticker/bookTicker", symbol="BTCUSDT")
        bid, ask = float(quote["bidPrice"]), float(quote["askPrice"])
        observed = server_now()
        if not (0 < bid <= ask and math.isfinite(ask) and initial_ms <= observed <= boundary+120_000):
            raise ValueError("Invalid or late execution quote")
        price = (bid+ask) / 2
        equity = cash + btc*price
        if equity <= 0:
            raise ValueError("Simulated account equity is exhausted")
        target = float(ACTION_WEIGHTS[action])
        delta = target*equity/price-btc if target != prev_target else 0.
        rate = compute_phase2_step_cost_rate(price, atr, hours.volume.iloc[-1], abs(delta)*price/equity,
            equity, cfg.evaluation.phase2_fee_rate, cfg.evaluation.phase2_kappa, cfg.evaluation.phase2_eta)
        cost = abs(delta)*price*rate
        cash -= delta*price+cost
        btc += delta
        db.execute("UPDATE account SET model_sha256=? WHERE id=1", (digest,))
        db.execute("INSERT INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?)",
                   (boundary,observed,target,json.dumps(probs[0].tolist()),price,delta,cost,cash,btc,cash+btc*price))
    return f"Paper target={target:+.2f}, simulated BTC change={delta:.8f}, equity={cash+btc*price:.2f} USDT"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="Check prerequisites and process at most one hourly close")
    parser.add_argument("--status", action="store_true", help="Read the local account and last observed mark")
    args = parser.parse_args()
    if args.status:
        uri = (OUT / "paper.sqlite3").resolve().as_uri() + "?mode=ro"
        with sqlite3.connect(uri, uri=True) as reader:
            reader.row_factory = sqlite3.Row
            account = dict(reader.execute("SELECT * FROM account WHERE id=1").fetchone())
            row = reader.execute("SELECT * FROM decisions ORDER BY bar_end_ms DESC LIMIT 1").fetchone()
            count = reader.execute("SELECT COUNT(*),COUNT(NULLIF(delta_btc,0)) FROM decisions").fetchone()
            print(json.dumps(dict(account=account, decisions=count[0], simulated_fills=count[1],
                                  last_mark=dict(row) if row else None), indent=2))
        return
    OUT.mkdir(exist_ok=True, parents=True)
    cfg = SystemConfig.from_json(DEFAULT_CONFIG_PATH)
    if cfg.study3.execution_mode != "gate" or cfg.study3.action_smoothing_span != 1:
        raise ValueError("Account expects the archived Study 3 execution settings")
    db = open_book(OUT / "paper.sqlite3")
    path = OUT / "student.pt"
    model = None
    previous_error = None
    while True:
        try:
            if model is None:
                weights = path.read_bytes()
                digest = hashlib.sha256(weights).hexdigest()
                saved = torch.load(io.BytesIO(weights), weights_only=True, map_location="cpu")
                if saved["report"]["config"] != cfg.config_sha256:
                    raise ValueError("Model configuration mismatch")
                if not saved["report"]["matches_archive"]:
                    logging.warning("Using the retrained Study 3 student; archived probabilities differ: %s",
                                    saved["report"])
                candidate = Student1DCNN()
                candidate.load_state_dict(saved["model"], strict=True)
                model = candidate.eval()
            now = server_now()
            boundary = now // HOUR * HOUR
            print(decide(db, model, digest, cfg, boundary, now), flush=True)
            previous_error = None
            delay = max(1, (boundary+HOUR+1000-now)/1000)
        except (OSError, requests.RequestException, ValueError, KeyError) as exc:
            if str(exc) != previous_error:
                logging.warning("Paper account waiting: %s", exc)
                previous_error = str(exc)
            if args.once:
                raise SystemExit(2)
            delay = 30
        if args.once:
            break
        time.sleep(delay)


if __name__ == "__main__":
    main()
