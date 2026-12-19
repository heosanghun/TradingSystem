"""From repository root: python -m scripts.run_alpaca_paper [replay|check|preview|paper]."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from getpass import getpass
import json
import time

import pandas as pd

from tools.collect_alpaca_hourly import read_credentials
from ts.alpaca.broker import PaperBroker, Stop, ET
from ts.alpaca.engine import cycle, snapshot, trading_window, check_account
from ts.config import PROJECT_ROOT

ROOT = PROJECT_ROOT / "runs/alpaca"


def log(event):
    ROOT.mkdir(parents=True, exist_ok=True)
    line = json.dumps({"utc": datetime.now(timezone.utc).isoformat(), **event}, allow_nan=False)
    print(line, flush=True)
    with (ROOT / "events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def wait_open(api, previous=None):
    deadline = time.monotonic() + 5 * 86400
    while time.monotonic() < deadline:
        clock = api.clock()
        now = pd.Timestamp(clock["timestamp"]).tz_convert(ET)
        if trading_window(clock) and now.date() != previous:
            return now.date()
        seconds = (pd.Timestamp(clock["next_open"]) - now).total_seconds()
        if not 0 < seconds <= 5 * 86400:
            raise Stop("Unexpected next open")
        print(f"Waiting for {clock['next_open']} (Ctrl+C to stop)", flush=True)
        time.sleep(min(seconds + 2, 900))
    raise Stop("No open session within five days")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["replay", "check", "preview", "paper"], nargs="?", default="replay")
    parser.add_argument("--prompt", action="store_true", help="Read keys privately from this terminal")
    parser.add_argument("--sessions", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--wait", action="store_true", help="Wait for the next 09:30-10:00 ET window")
    args = parser.parse_args()
    if args.mode == "replay":
        from ts.alpaca.replay import replay
        from ts.alpaca.report import render
        for kind in ("stocks", "etfs"):
            result = replay(kind, ROOT / "replay" / kind)
            print(kind, json.dumps(result, indent=2))
        render(ROOT / "replay")
        return
    if args.sessions > 1 and not args.wait:
        parser.error("--sessions > 1 requires --wait")
    credentials = (getpass("Paper key (PK): ").strip(), getpass("Paper secret: ").strip()) if args.prompt else (
        read_credentials(PROJECT_ROOT / ".env"))
    api = PaperBroker(credentials)
    if args.mode == "check":
        errors = []
        for name, probe in (("account", lambda: snapshot(api)),
                            ("data", lambda: {"symbols": sorted(api.quotes())})):
            try:
                log({"probe": name, "result": probe()})
            except Stop as exc:
                errors.append(str(exc))
                log({"probe": name, "error": str(exc)})
        if errors:
            raise SystemExit(1)
        return
    acct = api.account()
    expected = (getpass("Paper account number (PA...): ").strip()
                if args.mode == "paper" else acct["account_number"])
    check_account(acct, expected)
    log({"before": snapshot(api)})
    previous = None
    for _ in range(args.sessions):
        if args.wait:
            previous = wait_open(api, previous)
        result = cycle(api, ROOT / "orders", expected, submit=args.mode == "paper")
        log(result)
        log({"after": snapshot(api)})


if __name__ == "__main__":
    try:
        main()
    except Stop as exc:
        log({"stopped": str(exc)})
        raise SystemExit(1)
    except (KeyError, TypeError, ValueError, OSError, EOFError) as exc:
        log({"stopped": type(exc).__name__ + ": verify credentials, API data and local journal"})
        raise SystemExit(1)
