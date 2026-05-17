"""路径依赖撮合与绩效统计模块。"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd


class ExitLogic(str, Enum):
    """支持横向对比的离场逻辑。"""

    BB_MID = "bb_mid"
    FIXED_R = "fixed_r"
    CHANDELIER = "chandelier"


@dataclass(frozen=True)
class BacktestConfig:
    """回测撮合参数。"""

    initial_cash: float = 10_000.0
    fee_rate: float = 0.0005
    slippage_rate: float = 0.001
    atr_stop_multiplier: float = 2.0
    risk_per_trade: float = 0.02
    max_position_fraction: float = 1.0
    exit_logic: ExitLogic = ExitLogic.BB_MID
    take_profit_r_multiple: float = 3.0
    chandelier_atr_multiplier: float = 2.5
    bars_per_year: int = 365 * 6


@dataclass
class Trade:
    """单笔交易记录。"""

    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    direction: int
    entry_price: float
    exit_price: float
    quantity: float
    entry_equity: float
    exit_equity: float
    entry_fee: float
    exit_fee: float
    pnl: float
    return_pct: float
    exit_reason: str


class BacktestSimulator:
    """核心撮合引擎，负责根据信号模拟开平仓和计算资金曲线。"""

    def __init__(self, config: BacktestConfig) -> None:
        self.config = config
        self.trades: list[Trade] = []

    def run(self, data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
        """逐根 K 线撮合，返回资金曲线和绩效指标。"""

        self.trades = []
        cfg = self.config
        cash = cfg.initial_cash
        position = 0
        quantity = 0.0
        entry_price = 0.0
        entry_equity = 0.0
        entry_fee = 0.0
        entry_time: Optional[pd.Timestamp] = None
        stop_price = 0.0
        take_profit_price = 0.0
        highest_high_since_entry = 0.0
        lowest_low_since_entry = 0.0

        equity_rows: list[dict[str, float]] = []

        # 交易撮合有持仓状态和止损路径依赖，因此这里保留逐 K 线循环。
        for ts, row in data.iterrows():
            close = float(row["close"])
            high = float(row["high"])
            low = float(row["low"])
            signal = int(row["signal"])

            if position == 0 and signal != 0 and pd.notna(row["atr_14"]):
                entry_equity = cash
                entry_price = self._apply_entry_slippage(close, signal)
                stop_distance = cfg.atr_stop_multiplier * float(row["atr_14"])
                quantity = self._calculate_quantity(entry_equity, entry_price, stop_distance)
                if quantity <= 0:
                    equity_rows.append({"timestamp": ts, "equity": cash, "position": 0.0})
                    continue

                entry_fee = quantity * entry_price * cfg.fee_rate
                position = signal
                entry_time = ts
                stop_price = entry_price - signal * stop_distance
                take_profit_price = entry_price + signal * cfg.take_profit_r_multiple * stop_distance
                highest_high_since_entry = high
                lowest_low_since_entry = low
                cash = max(entry_equity - quantity * entry_price - entry_fee, 0.0)

            elif position != 0:
                exit_reason = None
                raw_exit_price = close

                active_stop_price = stop_price

                if position == 1 and low <= active_stop_price:
                    raw_exit_price = active_stop_price
                    exit_reason = "chandelier_stop" if cfg.exit_logic == ExitLogic.CHANDELIER else "stop_loss"
                elif position == -1 and high >= active_stop_price:
                    raw_exit_price = active_stop_price
                    exit_reason = "chandelier_stop" if cfg.exit_logic == ExitLogic.CHANDELIER else "stop_loss"
                elif cfg.exit_logic == ExitLogic.FIXED_R and position == 1 and high >= take_profit_price:
                    raw_exit_price = take_profit_price
                    exit_reason = "take_profit_fixed_r"
                elif cfg.exit_logic == ExitLogic.FIXED_R and position == -1 and low <= take_profit_price:
                    raw_exit_price = take_profit_price
                    exit_reason = "take_profit_fixed_r"
                elif cfg.exit_logic == ExitLogic.BB_MID and position == 1 and low <= float(row["bb_mid"]):
                    raw_exit_price = float(row["bb_mid"])
                    exit_reason = "take_profit_mid_band"
                elif cfg.exit_logic == ExitLogic.BB_MID and position == -1 and high >= float(row["bb_mid"]):
                    raw_exit_price = float(row["bb_mid"])
                    exit_reason = "take_profit_mid_band"

                if exit_reason:
                    cash = self._close_position(
                        ts=ts,
                        raw_exit_price=raw_exit_price,
                        position=position,
                        quantity=quantity,
                        entry_price=entry_price,
                        entry_equity=entry_equity,
                        entry_fee=entry_fee,
                        entry_time=entry_time or ts,
                        exit_reason=exit_reason,
                    )
                    position = 0
                    quantity = 0.0
                    entry_price = 0.0
                    entry_equity = 0.0
                    entry_fee = 0.0
                    entry_time = None
                    stop_price = 0.0
                    take_profit_price = 0.0
                    highest_high_since_entry = 0.0
                    lowest_low_since_entry = 0.0
                elif cfg.exit_logic == ExitLogic.CHANDELIER:
                    highest_high_since_entry = max(highest_high_since_entry, high)
                    lowest_low_since_entry = min(lowest_low_since_entry, low)
                    stop_price = self._chandelier_stop_price(
                        position=position,
                        current_atr=float(row["atr_14"]),
                        current_stop_price=stop_price,
                        highest_high=highest_high_since_entry,
                        lowest_low=lowest_low_since_entry,
                    )

            equity = cash
            if position != 0:
                equity += self._position_value(quantity, entry_price, close, position)
            equity_rows.append({"timestamp": ts, "equity": equity, "position": float(position)})

        if position != 0 and equity_rows:
            cash = self._close_position(
                ts=data.index[-1],
                raw_exit_price=float(data.iloc[-1]["close"]),
                position=position,
                quantity=quantity,
                entry_price=entry_price,
                entry_equity=entry_equity,
                entry_fee=entry_fee,
                entry_time=entry_time or data.index[-1],
                exit_reason="end_of_backtest",
            )
            equity_rows[-1]["equity"] = cash
            equity_rows[-1]["position"] = 0.0

        equity_curve = pd.DataFrame(equity_rows).set_index("timestamp")
        metrics = self._calculate_metrics(equity_curve)
        return equity_curve, metrics

    def trades_frame(self) -> pd.DataFrame:
        """将交易记录转为 DataFrame，便于导出或进一步分析。"""

        return pd.DataFrame([trade.__dict__ for trade in self.trades])

    def _chandelier_stop_price(
        self,
        position: int,
        current_atr: float,
        current_stop_price: float,
        highest_high: float,
        lowest_low: float,
    ) -> float:
        """使用动态 ATR 计算吊灯止损，并保证止损只朝盈利方向移动。"""

        if position == 1:
            trailing_stop = highest_high - self.config.chandelier_atr_multiplier * current_atr
            return max(current_stop_price, trailing_stop)

        trailing_stop = lowest_low + self.config.chandelier_atr_multiplier * current_atr
        return min(current_stop_price, trailing_stop)

    def _calculate_quantity(self, equity: float, entry_price: float, stop_distance: float) -> float:
        """按固定风险比例计算开仓数量，并限制最大名义仓位。"""

        if equity <= 0 or entry_price <= 0 or stop_distance <= 0:
            return 0.0

        risk_budget = equity * self.config.risk_per_trade
        risk_sized_quantity = risk_budget / stop_distance
        max_notional = equity * self.config.max_position_fraction
        max_quantity = max_notional / entry_price
        return max(min(risk_sized_quantity, max_quantity), 0.0)

    def _close_position(
        self,
        ts: pd.Timestamp,
        raw_exit_price: float,
        position: int,
        quantity: float,
        entry_price: float,
        entry_equity: float,
        entry_fee: float,
        entry_time: pd.Timestamp,
        exit_reason: str,
    ) -> float:
        """统一处理平仓滑点、手续费、资金回收和交易记录。"""

        exit_price = self._apply_exit_slippage(raw_exit_price, position)
        gross_equity = self._position_value(quantity, entry_price, exit_price, position)
        gross_equity = max(gross_equity, 0.0)
        exit_fee = gross_equity * self.config.fee_rate
        released_cash = max(gross_equity - exit_fee, 0.0)
        unused_cash = max(entry_equity - quantity * entry_price - entry_fee, 0.0)
        exit_equity = unused_cash + released_cash
        pnl = exit_equity - entry_equity
        return_pct = pnl / entry_equity if entry_equity else 0.0

        self.trades.append(
            Trade(
                entry_time=entry_time,
                exit_time=ts,
                direction=position,
                entry_price=entry_price,
                exit_price=exit_price,
                quantity=quantity,
                entry_equity=entry_equity,
                exit_equity=exit_equity,
                entry_fee=entry_fee,
                exit_fee=exit_fee,
                pnl=pnl,
                return_pct=return_pct,
                exit_reason=exit_reason,
            )
        )
        return exit_equity

    def _apply_entry_slippage(self, price: float, direction: int) -> float:
        """开仓滑点：做多买贵，做空卖低。"""

        return price * (1 + direction * self.config.slippage_rate)

    def _apply_exit_slippage(self, price: float, direction: int) -> float:
        """平仓滑点：做多卖低，做空买贵。"""

        return price * (1 - direction * self.config.slippage_rate)

    @staticmethod
    def _position_value(quantity: float, entry_price: float, current_price: float, direction: int) -> float:
        """计算多空仓位当前权益。"""

        if direction == 1:
            return quantity * current_price
        return quantity * (2 * entry_price - current_price)

    def _calculate_metrics(self, equity_curve: pd.DataFrame) -> dict[str, float]:
        """计算初始资金、最终资金、交易次数、胜率、最大回撤和夏普比率。"""

        if equity_curve.empty:
            return {
                "initial_cash": self.config.initial_cash,
                "final_cash": self.config.initial_cash,
                "total_trades": 0.0,
                "win_rate": 0.0,
                "max_drawdown": 0.0,
                "sharpe_ratio": 0.0,
            }

        equity = equity_curve["equity"]
        returns = equity.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
        running_max = equity.cummax()
        drawdown = equity / running_max - 1.0

        total_trades = len(self.trades)
        wins = sum(1 for trade in self.trades if trade.pnl > 0)
        win_rate = wins / total_trades if total_trades else 0.0

        if not returns.empty and returns.std(ddof=0) > 0:
            sharpe = returns.mean() / returns.std(ddof=0) * np.sqrt(self.config.bars_per_year)
        else:
            sharpe = 0.0

        return {
            "initial_cash": self.config.initial_cash,
            "final_cash": float(equity.iloc[-1]),
            "total_trades": float(total_trades),
            "win_rate": float(win_rate),
            "max_drawdown": float(drawdown.min()),
            "sharpe_ratio": float(sharpe),
        }
