"""Broker / Execution API 抽象与 OKX Demo 执行器骨架。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN
from typing import Any, Optional, Protocol

import ccxt


class ExchangeProtocol(Protocol):
    """Broker 依赖的最小交易所接口，便于离线测试注入 fake exchange。"""

    markets: dict[str, Any]

    def load_markets(self) -> dict[str, Any]:
        ...

    def amount_to_precision(self, symbol: str, amount: float) -> str:
        ...

    def price_to_precision(self, symbol: str, price: float) -> str:
        ...

    def create_order(
        self,
        symbol: str,
        type: str,
        side: str,
        amount: float,
        price: Optional[float] = None,
        params: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        ...

    def cancel_order(
        self,
        id: str,
        symbol: Optional[str] = None,
        params: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        ...

    def fetch_positions(
        self,
        symbols: Optional[list[str]] = None,
        params: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        ...

    def fetch_open_orders(
        self,
        symbol: Optional[str] = None,
        since: Optional[int] = None,
        limit: Optional[int] = None,
        params: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        ...

    def fetch_balance(self, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        ...

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1m",
        since: Optional[int] = None,
        limit: Optional[int] = None,
        params: Optional[dict[str, Any]] = None,
    ) -> list[list[float]]:
        ...


@dataclass(frozen=True)
class BrokerConfig:
    """OKX Broker 参数。"""

    symbol: str = "BTC/USDT"
    demo: bool = True
    default_type: str = "spot"
    td_mode: str = "cash"
    position_mode: str = "net"
    dry_run: bool = False


@dataclass(frozen=True)
class OrderResult:
    """标准化订单返回。"""

    order_id: str
    symbol: str
    side: str
    amount: float
    price: Optional[float]
    raw: dict[str, Any]


@dataclass(frozen=True)
class BrokerPosition:
    """标准化交易所仓位。"""

    symbol: str
    side: str
    size: float
    entry_price: float


class OkxBroker:
    """OKX Demo 执行器。

    目标模式：
    - 单品种、单向持仓。
    - 用 ccxt 精度方法处理价格和数量。
    - 开仓/平仓使用市价单。
    - 吊灯止损使用交易所条件单，更新时撤旧挂新。
    """

    def __init__(
        self,
        config: BrokerConfig,
        exchange: Optional[ExchangeProtocol] = None,
    ) -> None:
        self.config = config
        self.exchange = exchange or self._build_okx_exchange(config)
        self.exchange.load_markets()
        self._validate_symbol(config.symbol)
        self._dry_run_order_seq = 0

    @staticmethod
    def _build_okx_exchange(config: BrokerConfig) -> ExchangeProtocol:
        exchange = ccxt.okx(
            {
                "apiKey": os.getenv("OKX_API_KEY", ""),
                "secret": os.getenv("OKX_API_SECRET", ""),
                "password": os.getenv("OKX_API_PASSWORD", ""),
                "enableRateLimit": True,
                "options": {
                    "defaultType": config.default_type,
                },
            }
        )
        if config.demo:
            exchange.set_sandbox_mode(True)
            exchange.headers = {**getattr(exchange, "headers", {}), "x-simulated-trading": "1"}
        return exchange

    def _validate_symbol(self, symbol: str) -> None:
        if symbol not in self.exchange.markets:
            raise ValueError(f"交易所 markets 中不存在标的：{symbol}")

    def normalize_amount(self, amount: float) -> float:
        """按交易所数量精度向下规整，并检查最小下单量。"""

        amount_text = self.exchange.amount_to_precision(self.config.symbol, amount)
        normalized = float(amount_text)
        min_amount = self._market_limit("amount", "min")
        if min_amount is not None and normalized < min_amount:
            raise ValueError(f"下单数量 {normalized} 小于交易所最小数量 {min_amount}")
        return normalized

    def normalize_price(self, price: float) -> float:
        """按交易所价格精度规整。"""

        price_text = self.exchange.price_to_precision(self.config.symbol, price)
        return float(price_text)

    def floor_to_step(self, value: float, step: float) -> float:
        """按 step 向下取整，作为 ccxt 精度信息缺失时的备用工具。"""

        if step <= 0:
            return value
        decimal_value = Decimal(str(value))
        decimal_step = Decimal(str(step))
        return float((decimal_value / decimal_step).to_integral_value(rounding=ROUND_DOWN) * decimal_step)

    def place_market_order(self, side: str, amount: float, reduce_only: bool = False) -> OrderResult:
        """发送市价单。side 为 buy 或 sell。"""

        normalized_amount = self.normalize_amount(amount)
        params: dict[str, Any] = self._base_order_params()
        if reduce_only and self.config.default_type != "spot":
            params["reduceOnly"] = True

        if self.config.dry_run:
            return self._dry_run_order(
                order_type="market",
                side=side,
                amount=normalized_amount,
                price=None,
                params=params,
            )

        raw = self.exchange.create_order(
            symbol=self.config.symbol,
            type="market",
            side=side,
            amount=normalized_amount,
            price=None,
            params=params,
        )
        return self._order_result(raw, side=side, amount=normalized_amount, price=None)

    def place_stop_market_order(
        self,
        side: str,
        amount: float,
        stop_price: float,
        reduce_only: bool = True,
    ) -> OrderResult:
        """挂交易所条件市价止损单。

        OKX 在 ccxt 中通常通过 triggerPrice + ordType/tdMode 参数表达。
        不同账户模式可能仍需在实盘前用 demo 小额校验。
        """

        normalized_amount = self.normalize_amount(amount)
        normalized_stop = self.normalize_price(stop_price)
        params: dict[str, Any] = {
            **self._base_order_params(),
            "triggerPrice": normalized_stop,
            "ordType": "trigger",
        }
        if reduce_only and self.config.default_type != "spot":
            params["reduceOnly"] = True

        if self.config.dry_run:
            return self._dry_run_order(
                order_type="stop_market",
                side=side,
                amount=normalized_amount,
                price=normalized_stop,
                params=params,
            )

        raw = self.exchange.create_order(
            symbol=self.config.symbol,
            type="market",
            side=side,
            amount=normalized_amount,
            price=None,
            params=params,
        )
        return self._order_result(raw, side=side, amount=normalized_amount, price=normalized_stop)

    def replace_stop_market_order(
        self,
        old_order_id: Optional[str],
        side: str,
        amount: float,
        stop_price: float,
    ) -> OrderResult:
        """撤销旧条件单并挂入新的交易所侧止损单。"""

        if old_order_id:
            self.cancel_order(old_order_id)
        return self.place_stop_market_order(side=side, amount=amount, stop_price=stop_price)

    def fetch_position(self) -> BrokerPosition:
        """读取交易所真实仓位，用于启动时对账。"""

        if self.config.default_type == "spot":
            return self._fetch_spot_position()

        positions = self.exchange.fetch_positions([self.config.symbol], params=self._base_order_params())
        for position in positions:
            symbol = position.get("symbol") or self.config.symbol
            if symbol != self.config.symbol:
                continue
            size = self._extract_position_size(position)
            if abs(size) <= 0:
                continue
            side = "LONG" if size > 0 else "SHORT"
            entry_price = float(position.get("entryPrice") or position.get("entry_price") or 0.0)
            return BrokerPosition(
                symbol=self.config.symbol,
                side=side,
                size=abs(size),
                entry_price=entry_price,
            )
        return BrokerPosition(symbol=self.config.symbol, side="FLAT", size=0.0, entry_price=0.0)

    def fetch_balance(self) -> dict[str, Any]:
        """读取账户余额，主要用于 smoke test 和 spot 对账。"""

        return self.exchange.fetch_balance(params=self._base_order_params())

    def fetch_open_orders(self) -> list[dict[str, Any]]:
        """读取当前未完成订单。"""

        return self.exchange.fetch_open_orders(self.config.symbol, params=self._base_order_params())

    def fetch_open_stop_orders(self) -> list[dict[str, Any]]:
        """读取 OKX 条件单/算法单池中的未完成止损单。"""

        method = getattr(self.exchange, "privateGetTradeOrdersAlgoPending", None)
        if method is None:
            return []

        market = self.exchange.markets[self.config.symbol]
        params = {
            "instId": market.get("id") or self.config.symbol,
            "ordType": "trigger",
        }
        try:
            response = method(params)
        except Exception:
            return []

        rows = response.get("data", []) if isinstance(response, dict) else []
        return [
            {
                "id": str(row.get("algoId") or row.get("id") or ""),
                "algoId": str(row.get("algoId") or ""),
                "symbol": self.config.symbol,
                "raw": row,
            }
            for row in rows
        ]

    def cancel_order(self, order_id: str) -> dict[str, Any]:
        """撤销订单。"""

        if self.config.dry_run:
            print(f"[DRY RUN] 模拟撤销订单 {order_id}")
            return {"id": order_id, "status": "dry_run_cancelled", "symbol": self.config.symbol}
        return self.exchange.cancel_order(order_id, self.config.symbol, params=self._base_order_params())

    def cancel_stop_order(self, order_id: str) -> dict[str, Any]:
        """撤销 OKX 条件单/算法单。"""

        if self.config.dry_run:
            print(f"[DRY RUN] 模拟撤销条件单 {order_id}")
            return {"id": order_id, "status": "dry_run_cancelled", "symbol": self.config.symbol}

        method = getattr(self.exchange, "privatePostTradeCancelAlgos", None)
        if method is None:
            raise RuntimeError("当前 ccxt.okx 实例不支持 privatePostTradeCancelAlgos")

        market = self.exchange.markets[self.config.symbol]
        response = method(
            [
                {
                    "algoId": order_id,
                    "instId": market.get("id") or self.config.symbol,
                }
            ]
        )
        return {"id": order_id, "status": "cancel_requested", "raw": response}

    def _base_order_params(self) -> dict[str, Any]:
        params = {
            "tdMode": self.config.td_mode,
        }
        if self.config.default_type != "spot" and self.config.position_mode == "net":
            params["posSide"] = "net"
        return params

    def _market_limit(self, group: str, field: str) -> Optional[float]:
        market = self.exchange.markets[self.config.symbol]
        value = market.get("limits", {}).get(group, {}).get(field)
        return None if value is None else float(value)

    def _fetch_spot_position(self) -> BrokerPosition:
        """Spot 没有合约仓位，用 base asset 余额映射为 LONG/FLAT。"""

        base_asset = self._base_asset()
        balance = self.fetch_balance()
        total = balance.get("total", {}).get(base_asset)
        free = balance.get("free", {}).get(base_asset)
        size = float(total if total is not None else free or 0.0)
        min_amount = self._market_limit("amount", "min") or 0.0
        if size <= max(min_amount * 0.1, 0.0):
            return BrokerPosition(symbol=self.config.symbol, side="FLAT", size=0.0, entry_price=0.0)
        return BrokerPosition(symbol=self.config.symbol, side="LONG", size=size, entry_price=0.0)

    def _base_asset(self) -> str:
        market = self.exchange.markets[self.config.symbol]
        return str(market.get("base") or self.config.symbol.split("/")[0].split(":")[0])

    def _order_result(
        self,
        raw: dict[str, Any],
        side: str,
        amount: float,
        price: Optional[float],
    ) -> OrderResult:
        order_id = str(raw.get("id") or raw.get("orderId") or "")
        return OrderResult(
            order_id=order_id,
            symbol=self.config.symbol,
            side=side,
            amount=amount,
            price=price,
            raw=raw,
        )

    def _dry_run_order(
        self,
        order_type: str,
        side: str,
        amount: float,
        price: Optional[float],
        params: dict[str, Any],
    ) -> OrderResult:
        self._dry_run_order_seq += 1
        prefix = "mock_stop" if order_type == "stop_market" else "mock_order"
        order_id = f"{prefix}_{self._dry_run_order_seq}"
        if order_type == "stop_market":
            print(f"[DRY RUN] 模拟挂载条件止损单 side={side}, amount={amount}, trigger={price} -> {order_id}")
        else:
            print(f"[DRY RUN] 模拟市价单 side={side}, amount={amount} -> {order_id}")
        raw = {
            "id": order_id,
            "status": "dry_run",
            "symbol": self.config.symbol,
            "type": order_type,
            "side": side,
            "amount": amount,
            "price": price,
            "params": params,
        }
        return self._order_result(raw, side=side, amount=amount, price=price)

    @staticmethod
    def _extract_position_size(position: dict[str, Any]) -> float:
        size_value = (
            position.get("contracts")
            or position.get("contractSize")
            or position.get("size")
            or position.get("positionAmt")
            or position.get("info", {}).get("pos")
            or 0.0
        )
        size = float(size_value)
        side = str(position.get("side") or position.get("info", {}).get("posSide") or "").lower()
        if side in {"short", "sell"} and size > 0:
            return -size
        return size
