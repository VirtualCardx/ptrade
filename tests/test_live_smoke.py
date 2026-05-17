"""live_smoke 只读冒烟测试的离线测试。"""

from __future__ import annotations

import argparse
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from ptrade.live.broker import BrokerConfig, OkxBroker
from ptrade.live_smoke import run_smoke
from tests.test_broker import FakeExchange


class SmokeFakeExchange(FakeExchange):
    def __init__(self) -> None:
        super().__init__()
        self.markets["BTC/USDT"]["base"] = "BTC"
        self.markets["BTC/USDT"]["quote"] = "USDT"
        self.markets["BTC/USDT"]["precision"] = {"amount": 0.001, "price": 0.1}
        self.markets["BTC/USDT"]["limits"]["cost"] = {"min": 5.0}

    def fetch_balance(self, params=None):
        return {"total": {"BTC": 0.0, "USDT": 10000.0}, "free": {"BTC": 0.0, "USDT": 10000.0}}

    def fetch_positions(self, symbols=None, params=None):
        return []

    def fetch_open_orders(self, symbol=None, since=None, limit=None, params=None):
        return []


class LiveSmokeTest(unittest.TestCase):
    def test_run_smoke_with_fake_broker(self) -> None:
        fake_broker = OkxBroker(BrokerConfig(symbol="BTC/USDT"), exchange=SmokeFakeExchange())
        args = argparse.Namespace(
            symbol="BTC/USDT",
            demo=True,
            market="spot",
            test_amount=0.1234567,
            test_price=65432.12345,
        )

        with patch("ptrade.live_smoke.OkxBroker", return_value=fake_broker), redirect_stdout(StringIO()):
            self.assertTrue(run_smoke(args))


if __name__ == "__main__":
    unittest.main()
