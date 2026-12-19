"""Small, fixed-host Alpaca paper REST adapter. POSTs are never retried."""
from __future__ import annotations

import socket

import pandas as pd
import requests

from .strategy import STOCKS, WINDOW, validate

PAPER = "https://paper-api.alpaca.markets/v2"
DATA = "https://data.alpaca.markets/v2"
ET = "America/New_York"


class Stop(RuntimeError):
    """Reason safe to display without headers or raw broker replies."""


class PaperBroker:
    def __init__(self, credentials):
        if not credentials or not credentials[0].startswith("PK") or not credentials[1]:
            raise Stop("Missing paper credentials (PK)")
        self.session = requests.Session()
        self.session.trust_env = False
        self.session.headers.update({"APCA-API-KEY-ID": credentials[0],
                                     "APCA-API-SECRET-KEY": credentials[1]})

    def _request(self, path, *, params=None, order=None):
        base = DATA if path.startswith("/stocks/") else PAPER
        if order is not None and path != "/orders":
            raise Stop("Disallowed write")
        try:
            response = self.session.request("GET" if order is None else "POST", base + path,
                                            params=params, json=order, allow_redirects=False,
                                            timeout=(5, 15))
        except requests.RequestException as exc:
            reason = type(exc).__name__
            try:
                socket.getaddrinfo(base.split("/")[2], 443)
            except socket.gaierror:
                reason = "DNS resolution failed"
            raise Stop(f"{base}{path}: {reason}") from None
        if response.status_code == 404 and path == "/orders:by_client_order_id":
            return None
        if response.status_code not in (200, 201):
            raise Stop(f"{base}{path}: HTTP {response.status_code}")
        return response.json()

    def account(self):
        return self._request("/account")

    def clock(self):
        return self._request("/clock")

    def positions(self):
        return self._request("/positions")

    def pending(self):
        return self._request("/orders", params={"status": "open", "limit": 500})

    def lookup(self, client_id):
        return self._request("/orders:by_client_order_id", params={"client_order_id": client_id})

    def submit(self, order):
        if (order["symbol"] not in STOCKS or order["side"] not in ("buy", "sell")
                or order["qty"] != "1" or order["type"] != "limit" or order["time_in_force"] != "day"
                or order.get("extended_hours", False)):
            raise Stop("Disallowed order")
        return self._request("/orders", order=order)

    def quotes(self):
        return self._request("/stocks/quotes/latest",
                             params={"symbols": ",".join(STOCKS), "feed": "iex"})["quotes"]

    def history(self, today):
        end = today - pd.Timedelta(days=1)
        calendar = self._request("/calendar", params={
            "start": str(today - pd.Timedelta(days=420)), "end": str(end)})
        expected = pd.DatetimeIndex([day["date"] for day in calendar][-WINDOW:])
        if len(expected) != WINDOW or expected[-1].date() >= today or (today - expected[-1].date()).days > 5:
            raise Stop("Missing or stale trading calendar")
        params = dict(symbols=",".join(STOCKS), timeframe="1Day", feed="sip", adjustment="all",
                      start=str(expected[0].date()), end=str(end) + "T23:59:59Z", limit=10000, sort="asc")
        rows = {s: [] for s in STOCKS}
        for _ in range(20):
            page = self._request("/stocks/bars", params=params)
            for s, bars in page["bars"].items():
                rows[s].extend(bars)
            if not page.get("next_page_token"):
                break
            params["page_token"] = page["next_page_token"]
        else:
            raise Stop("Unfinished bar pagination")
        frames = {}
        for s, bars in rows.items():
            frame = pd.DataFrame(bars).rename(columns={"o": "open", "c": "close"})
            if len(frame) != WINDOW:
                raise Stop(f"{s}: expected {WINDOW} completed sessions")
            frame.index = pd.to_datetime(frame.t, utc=True).dt.tz_convert(ET).dt.tz_localize(None).dt.normalize()
            frames[s] = frame[["open", "close"]]
        if not validate(frames).equals(expected):
            raise Stop("Stale daily bars or missing session")
        return frames
