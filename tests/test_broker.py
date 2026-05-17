"""OKX Broker 离线测试。"""

from __future__ import annotations

import unittest
from contextlib import redirect_stdout
from io import StringIO
from typing import Any, Optional

from ptrade.live.broker import BrokerConfig, OkxBroker


class FakeExchange:
    def __init__(self) -> None:
        self.markets = {
            "BTC/USDT": {
                "limits": {
                    "amount": {"min": 0.001},
                }
            }
        }
        self.created_orders: list[dict[str, Any]] = []
        self.cancelled_orders: list[str] = []
        self.pending_algo_orders: list[dict[str, Any]] = []
        self.cancelled_algo_orders: list[dict[str, Any]] = []

    def load_markets(self) -> dict[str, Any]:
        return self.markets

    def amount_to_precision(self, symbol: str, amount: float) -> str:
        return f"{amount:.3f}"

    def price_to_precision(self, symbol: str, price: float) -> str:
        return f"{price:.1f}"

    def create_order(
        self,
        symbol: str,
        type: str,
        side: str,
        amount: float,
        price: Optional[float] = None,
        params: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        order = {
            "id": f"order-{len(self.created_orders) + 1}",
            "symbol": symbol,
            "type": type,
            "side": side,
            "amount": amount,
            "price": price,
            "params": params or {},
        }
        self.created_orders.append(order)
        return order

    def cancel_order(
        self,
        id: str,
        symbol: Optional[str] = None,
        params: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        self.cancelled_orders.append(id)
        return {"id": id, "symbol": symbol, "status": "cancelled", "params": params or {}}

    def fetch_balance(self, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        return {"total": {"BTC": 0.0, "USDT": 10000.0}, "free": {"BTC": 0.0, "USDT": 10000.0}}

    def fetch_positions(
        self,
        symbols: Optional[list[str]] = None,
        params: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        return []

    def fetch_open_orders(
        self,
        symbol: Optional[str] = None,
        since: Optional[int] = None,
        limit: Optional[int] = None,
        params: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        return []

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1m",
        since: Optional[int] = None,
        limit: Optional[int] = None,
        params: Optional[dict[str, Any]] = None,
    ) -> list[list[float]]:
        return []

    def privateGetTradeOrdersAlgoPending(self, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        return {"data": self.pending_algo_orders}

    def privatePostTradeCancelAlgos(self, params):
        self.cancelled_algo_orders.extend(params)
        return {"data": params}


class BrokerTest(unittest.TestCase):
    def test_normalize_amount_and_price(self) -> None:
        broker = OkxBroker(BrokerConfig(), exchange=FakeExchange())

        self.assertEqual(broker.normalize_amount(0.123456), 0.123)
        self.assertEqual(broker.normalize_price(65432.16), 65432.2)

    def test_reject_amount_below_minimum(self) -> None:
        broker = OkxBroker(BrokerConfig(), exchange=FakeExchange())

        with self.assertRaises(ValueError):
            broker.normalize_amount(0.0004)

    def test_place_market_order_uses_precision_and_params(self) -> None:
        exchange = FakeExchange()
        broker = OkxBroker(BrokerConfig(), exchange=exchange)

        result = broker.place_market_order("buy", 0.123456)

        self.assertEqual(result.order_id, "order-1")
        self.assertEqual(exchange.created_orders[0]["amount"], 0.123)
        self.assertEqual(exchange.created_orders[0]["params"]["tdMode"], "cash")
        self.assertNotIn("posSide", exchange.created_orders[0]["params"])

    def test_replace_stop_market_order_cancels_old_and_places_new(self) -> None:
        exchange = FakeExchange()
        broker = OkxBroker(BrokerConfig(), exchange=exchange)

        result = broker.replace_stop_market_order(
            old_order_id="old-stop",
            side="sell",
            amount=0.123456,
            stop_price=65000.05,
        )

        self.assertEqual(exchange.cancelled_orders, ["old-stop"])
        self.assertEqual(result.price, 65000.1)
        self.assertNotIn("reduceOnly", exchange.created_orders[0]["params"])
        self.assertEqual(exchange.created_orders[0]["params"]["ordType"], "trigger")

    def test_fetch_spot_position_maps_balance_to_flat(self) -> None:
        broker = OkxBroker(BrokerConfig(default_type="spot"), exchange=FakeExchange())

        position = broker.fetch_position()

        self.assertEqual(position.side, "FLAT")

    def test_fetch_open_stop_orders_reads_algo_pending(self) -> None:
        exchange = FakeExchange()
        exchange.markets["BTC/USDT"]["id"] = "BTC-USDT"
        exchange.pending_algo_orders = [{"algoId": "algo-1"}]
        broker = OkxBroker(BrokerConfig(default_type="spot"), exchange=exchange)

        orders = broker.fetch_open_stop_orders()

        self.assertEqual(orders[0]["id"], "algo-1")

    def test_cancel_stop_order_calls_algo_cancel(self) -> None:
        exchange = FakeExchange()
        exchange.markets["BTC/USDT"]["id"] = "BTC-USDT"
        broker = OkxBroker(BrokerConfig(default_type="spot"), exchange=exchange)

        broker.cancel_stop_order("algo-1")

        self.assertEqual(exchange.cancelled_algo_orders[0]["algoId"], "algo-1")

    def test_dry_run_market_order_does_not_call_exchange_create_order(self) -> None:
        exchange = FakeExchange()
        broker = OkxBroker(BrokerConfig(dry_run=True), exchange=exchange)

        with redirect_stdout(StringIO()):
            result = broker.place_market_order("buy", 0.123456)

        self.assertTrue(result.order_id.startswith("mock_order_"))
        self.assertEqual(len(exchange.created_orders), 0)

    def test_dry_run_cancel_does_not_call_exchange_cancel(self) -> None:
        exchange = FakeExchange()
        broker = OkxBroker(BrokerConfig(dry_run=True), exchange=exchange)

        with redirect_stdout(StringIO()):
            result = broker.cancel_order("abc")

        self.assertEqual(result["status"], "dry_run_cancelled")
        self.assertEqual(exchange.cancelled_orders, [])


if __name__ == "__main__":
    unittest.main()
