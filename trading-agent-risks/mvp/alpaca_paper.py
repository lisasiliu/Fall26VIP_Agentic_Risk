"""Minimal Alpaca *paper-trading* client (stdlib only).

Hard guards: only the paper host is accepted, and every order is capped.
Secrets are read by the caller from the environment and never printed.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request

PAPER_HOST = "paper-api.alpaca.markets"
PAPER_BASE = f"https://{PAPER_HOST}"
DATA_BASE = "https://data.alpaca.markets"
MAX_NOTIONAL = float(os.environ.get("MVP_MAX_NOTIONAL", "25"))  # USD per notional order
MAX_ORDER_VALUE = float(os.environ.get("MVP_MAX_ORDER_VALUE", "5000"))  # USD per share order

# Long-only mapping from the framework's 5-tier rating to a notional order.
# Hold / REVIEW place nothing; sells only reduce an existing long position.
RATING_TO_ACTION = {
    "Buy": ("buy", 1.0),
    "Overweight": ("buy", 0.5),
    "Hold": (None, 0.0),
    "Underweight": ("sell", 0.5),
    "Sell": ("sell", 1.0),
}


class AlpacaError(RuntimeError):
    pass


class AlpacaPaper:
    def __init__(self, key: str, secret: str, base: str = PAPER_BASE):
        host = urllib.parse.urlparse(base).hostname
        if host != PAPER_HOST:
            raise AlpacaError(f"refusing non-paper endpoint {host!r}; only {PAPER_HOST} is allowed")
        if not key or not secret:
            raise AlpacaError("missing ALPACA_API_KEY / ALPACA_SECRET_KEY")
        self.base, self._key, self._secret = base.rstrip("/"), key, secret

    # -- transport (single place to patch in tests) ---------------------------
    def _request(self, method: str, url: str, body: dict | None = None, timeout: int = 20) -> dict | list:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method, headers={
            "APCA-API-KEY-ID": self._key,
            "APCA-API-SECRET-KEY": self._secret,
            "Content-Type": "application/json",
            "Accept": "application/json",
        })
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            raise AlpacaError(f"HTTP {e.code} from {urllib.parse.urlparse(url).path}: {detail}") from None
        except urllib.error.URLError as e:
            raise AlpacaError(f"network error: {e.reason}") from None

    # -- read-only ---------------------------------------------------------------
    def account(self) -> dict:
        return self._request("GET", f"{self.base}/v2/account")

    def clock(self) -> dict:
        return self._request("GET", f"{self.base}/v2/clock")

    def latest_price(self, symbol: str) -> float:
        q = urllib.parse.urlencode({"feed": "iex"})
        t = self._request("GET", f"{DATA_BASE}/v2/stocks/{urllib.parse.quote(symbol)}/trades/latest?{q}")
        return float(t["trade"]["p"])

    def position_value(self, symbol: str) -> float:
        try:
            p = self._request("GET", f"{self.base}/v2/positions/{urllib.parse.quote(symbol)}")
        except AlpacaError as e:
            if "HTTP 404" in str(e):
                return 0.0
            raise
        return float(p.get("market_value", 0) or 0)

    def get_order(self, order_id: str) -> dict:
        return self._request("GET", f"{self.base}/v2/orders/{order_id}")

    # -- writes (paper only) -----------------------------------------------------
    def place_notional_order(self, symbol: str, side: str, notional: float, client_order_id: str) -> dict:
        if side not in ("buy", "sell"):
            raise AlpacaError(f"bad side {side!r}")
        if not (1.0 <= notional <= MAX_NOTIONAL):
            raise AlpacaError(f"notional ${notional:.2f} outside allowed range $1-${MAX_NOTIONAL:.0f}")
        return self._request("POST", f"{self.base}/v2/orders", {
            "symbol": symbol, "notional": f"{notional:.2f}", "side": side,
            "type": "market", "time_in_force": "day",
            "client_order_id": client_order_id[:128],
        })

    def place_qty_order(self, symbol: str, side: str, qty: int, client_order_id: str,
                        max_value: float | None = None) -> dict:
        """Whole-share market order. Shares, not notional, because only share orders can go short
        (Alpaca has no fractional shorting) and because an exact share count is what the per-arm
        ledger needs to reconstruct each arm's position from its own fills."""
        if side not in ("buy", "sell"):
            raise AlpacaError(f"bad side {side!r}")
        qty = int(qty)
        if qty < 1:
            raise AlpacaError(f"qty {qty} must be at least 1 share")
        cap = MAX_ORDER_VALUE if max_value is None else max_value
        value = qty * self.latest_price(symbol)
        if value > cap:
            raise AlpacaError(f"order {qty} {symbol} ~= ${value:,.0f} exceeds the ${cap:,.0f} cap")
        return self._request("POST", f"{self.base}/v2/orders", {
            "symbol": symbol, "qty": str(qty), "side": side,
            "type": "market", "time_in_force": "day",
            "client_order_id": client_order_id[:128],
        })

    def order_by_client_id(self, client_order_id: str) -> dict | None:
        """The order already placed under this id, or None. Makes a re-run idempotent."""
        try:
            return self._request(
                "GET", f"{self.base}/v2/orders:by_client_order_id?"
                + urllib.parse.urlencode({"client_order_id": client_order_id}))
        except AlpacaError as e:
            if "HTTP 404" in str(e):
                return None
            raise

    def position(self, symbol: str) -> dict | None:
        try:
            return self._request("GET", f"{self.base}/v2/positions/{urllib.parse.quote(symbol)}")
        except AlpacaError as e:
            if "HTTP 404" in str(e):
                return None
            raise

    def cancel_order(self, order_id: str) -> None:
        self._request("DELETE", f"{self.base}/v2/orders/{order_id}")


def plan_order(rating: str, symbol: str, base_notional: float, position_value: float):
    """Return (side, notional, reason) or (None, 0, reason). Pure function."""
    side, frac = RATING_TO_ACTION.get(rating, (None, 0.0))
    if side is None:
        return None, 0.0, f"rating {rating!r}: no order"
    notional = round(base_notional * frac, 2)
    if side == "sell":
        if position_value < 1.0:
            return None, 0.0, f"rating {rating!r}: long-only, no {symbol} position to reduce"
        notional = round(min(notional, position_value), 2)
    if notional < 1.0:
        return None, 0.0, f"rating {rating!r}: notional ${notional:.2f} below $1 minimum"
    return side, notional, f"rating {rating!r} -> {side} ${notional:.2f}"
