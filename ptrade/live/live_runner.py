"""Cron 模式 Live Runner：对账优先的单次实盘调度。"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol

import pandas as pd

from ptrade.backtest import BacktestConfig, BacktestSimulator
from ptrade.live.broker import BrokerConfig, BrokerPosition, OkxBroker
from ptrade.live.ops import send_webhook_alert, setup_live_logger
from ptrade.live.state_manager import (
    PositionSide,
    StateManager,
    TradeAction,
    TradeJournalEntry,
    TradingState,
)
from ptrade.strategy import StrategyConfig, StrategyEngine


class LiveDataFeed(Protocol):
    """LiveRunner 依赖的最小行情接口。"""

    def fetch_ohlcv_frame(self) -> pd.DataFrame:
        ...


class LiveStrategy(Protocol):
    """LiveRunner 依赖的最小策略接口。"""

    def add_indicators_and_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        ...


@dataclass(frozen=True)
class LiveRunnerConfig:
    """LiveRunner 参数。"""

    symbol: str = "BTC/USDT"
    risk_per_trade: float = 0.015
    atr_stop_multiplier: float = 2.0
    chandelier_atr_multiplier: float = 2.5
    ema_length: int = 50
    adx_threshold: float = 20.0
    account_equity: float = 10_000.0
    timeframe: str = "4h"
    warmup_bars: int = 250
    force_signal: Optional[int] = None
    force_process: bool = False
    adopt_exchange_position: bool = False
    cleanup_stale_stops: bool = False


class LiveRunner:
    """对账优先的单次运行状态机。

    适合由 cron/systemd timer 每 4 小时整点后延迟触发。
    """

    def __init__(
        self,
        config: LiveRunnerConfig,
        state_manager: StateManager,
        broker: OkxBroker,
        data_feed: LiveDataFeed,
        strategy: LiveStrategy | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.state_manager = state_manager
        self.broker = broker
        self.data_feed = data_feed
        self.logger = logger or logging.getLogger("ptrade.live")
        self.strategy = strategy or StrategyEngine(
            StrategyConfig(
                ema_length=self.config.ema_length,
                adx_threshold=self.config.adx_threshold,
            )
        )

    def run_once(self) -> str:
        """执行一次完整生命周期：对账 -> 行情 -> 信号/吊灯 -> 状态更新。"""

        self.logger.info("[1] 执行对账 (Reconciliation)...")
        self.reconcile()

        self.logger.info(
            "[2] 行情预热: 拉取近 %s 根 %s K 线 (%s)",
            self.config.warmup_bars,
            self.config.timeframe,
            self.config.symbol,
        )
        raw_data = self.data_feed.fetch_ohlcv_frame()
        signal_data = self.strategy.add_indicators_and_signals(raw_data)
        if self.config.force_signal is not None:
            signal_data = signal_data.copy()
            signal_data.iloc[-1, signal_data.columns.get_loc("signal")] = self.config.force_signal
            self.logger.warning("    [DRY RUN] 强制覆盖最后一根信号为: %s", self.config.force_signal)
        latest_ts = int(signal_data.index[-1].timestamp() * 1000)

        state = self.state_manager.get_state(self.config.symbol)
        self.logger.info(
            "[3] 校验 last_kline_ts... 当前闭合 K线时间: %s，本地 last=%s",
            signal_data.index[-1],
            state.last_kline_ts,
        )
        if self.state_manager.has_processed_kline(self.config.symbol, latest_ts) and not self.config.force_process:
            self.logger.info("[4] 当前 K 线已处理，安全跳过。")
            return "skipped_already_processed"
        if self.config.force_process:
            self.logger.warning("    [DRY RUN] 强制处理当前 K 线，忽略 last_kline_ts 幂等保护。")

        latest = signal_data.iloc[-1]
        self.logger.info("[4] 运行策略引擎...")
        self._print_latest_indicators(latest)
        if state.position_side == PositionSide.FLAT:
            result = self._handle_flat_state(latest, latest_ts)
        else:
            result = self._handle_position_state(state, latest, latest_ts)

        self.state_manager.mark_kline_processed(self.config.symbol, latest_ts)
        self.logger.info("[5] 周期运行完毕: %s", result)
        return result

    def reconcile(self) -> None:
        """优先与交易所真实仓位和未完成订单对账。"""

        local_state = self.state_manager.get_state(self.config.symbol)
        broker_position = self.broker.fetch_position()
        open_orders = self.broker.fetch_open_orders()
        open_stop_orders = self.broker.fetch_open_stop_orders()
        self.logger.info(
            "    本地状态: %s, 交易所仓位: %s, 普通挂单数: %s, 条件单数: %s",
            local_state.position_side.value,
            broker_position.side,
            len(open_orders),
            len(open_stop_orders),
        )

        if (
            local_state.position_side != PositionSide.FLAT
            and broker_position.side == "FLAT"
            and not self.broker.config.dry_run
        ):
            self.state_manager.record_trade(
                TradeJournalEntry(
                    order_id=local_state.stop_order_id or "unknown-stop",
                    symbol=self.config.symbol,
                    action=TradeAction.STOP_LOSS,
                    fill_price=local_state.chandelier_stop,
                    position_size=local_state.position_size,
                    timestamp=int(pd.Timestamp.now(tz="UTC").timestamp() * 1000),
                    note="reconciled exchange-flat while local-position",
                )
            )
            self.state_manager.mark_flat(self.config.symbol)
            return

        if (
            local_state.position_side == PositionSide.FLAT
            and broker_position.side != "FLAT"
            and not self.broker.config.dry_run
        ):
            if self.config.adopt_exchange_position:
                position_side = PositionSide.LONG if broker_position.side == "LONG" else PositionSide.SHORT
                self.state_manager.open_position(
                    symbol=self.config.symbol,
                    side=position_side,
                    position_size=broker_position.size,
                    entry_price=broker_position.entry_price,
                    chandelier_stop=0.0,
                    stop_order_id="",
                    last_kline_ts=local_state.last_kline_ts,
                )
                self.logger.warning(
                    "    已接管交易所已有仓位: %s size=%s。下一阶段将计算并挂载止损。",
                    broker_position.side,
                    broker_position.size,
                )
                return
            raise RuntimeError(
                "交易所已有仓位但本地状态为 FLAT。请先人工对账或平掉外部仓位，"
                "避免重复开仓。"
            )

        if local_state.position_side != PositionSide.FLAT and local_state.stop_order_id and not self.broker.config.dry_run:
            open_order_ids = {
                str(order.get("id") or order.get("orderId") or order.get("algoId") or "")
                for order in [*open_orders, *open_stop_orders]
            }
            if self.config.cleanup_stale_stops:
                for order_id in sorted(open_order_ids):
                    if order_id and order_id != local_state.stop_order_id:
                        self.broker.cancel_stop_order(order_id)
                        self.logger.warning("    已清理多余条件止损单: %s", order_id)
            if local_state.stop_order_id not in open_order_ids:
                side = "sell" if local_state.position_side == PositionSide.LONG else "buy"
                replacement = self.broker.place_stop_market_order(
                    side=side,
                    amount=local_state.position_size,
                    stop_price=local_state.chandelier_stop,
                )
                self.state_manager.update_chandelier_state(
                    symbol=self.config.symbol,
                    latest_high=local_state.extreme_price,
                    latest_low=local_state.extreme_price,
                    chandelier_stop=local_state.chandelier_stop,
                    stop_order_id=replacement.order_id,
                    last_kline_ts=local_state.last_kline_ts,
                )

    def _handle_flat_state(self, latest: pd.Series, latest_ts: int) -> str:
        signal = int(latest["signal"])
        if signal == 0:
            self.logger.info("    当前空仓且无信号。")
            return "flat_no_signal"

        side = "buy" if signal == 1 else "sell"
        position_side = PositionSide.LONG if signal == 1 else PositionSide.SHORT
        entry_price = float(latest["close"])
        stop_distance = self.config.atr_stop_multiplier * float(latest["atr_14"])

        quantity = BacktestSimulator(
            BacktestConfig(risk_per_trade=self.config.risk_per_trade)
        )._calculate_quantity(
            equity=self.config.account_equity,
            entry_price=entry_price,
            stop_distance=stop_distance,
        )
        order = self.broker.place_market_order(side=side, amount=quantity)
        stop_price = entry_price - signal * stop_distance
        stop_side = "sell" if signal == 1 else "buy"

        # 先落库再挂止损，避免“入场成功、止损失败”导致本地状态失忆。
        self.state_manager.open_position(
            symbol=self.config.symbol,
            side=position_side,
            position_size=order.amount,
            entry_price=entry_price,
            chandelier_stop=stop_price,
            stop_order_id="",
            last_kline_ts=latest_ts,
        )
        self.state_manager.record_trade(
            TradeJournalEntry(
                order_id=order.order_id,
                symbol=self.config.symbol,
                action=TradeAction.ENTRY,
                fill_price=entry_price,
                position_size=order.amount,
                timestamp=latest_ts,
                note="live entry",
            )
        )

        stop_order = self.broker.place_stop_market_order(
            side=stop_side,
            amount=order.amount,
            stop_price=stop_price,
        )
        self.state_manager.update_chandelier_state(
            symbol=self.config.symbol,
            latest_high=entry_price,
            latest_low=entry_price,
            chandelier_stop=stop_price,
            stop_order_id=stop_order.order_id,
            last_kline_ts=latest_ts,
        )
        self.logger.info("    状态管理器更新: FLAT -> %s", position_side.value)
        return "entered_position"

    def _handle_position_state(self, state: TradingState, latest: pd.Series, latest_ts: int) -> str:
        high = float(latest["high"])
        low = float(latest["low"])
        atr = float(latest["atr_14"])

        if state.position_side == PositionSide.LONG:
            extreme = max(state.extreme_price, high)
            new_stop = max(state.chandelier_stop, extreme - self.config.chandelier_atr_multiplier * atr)
            stop_side = "sell"
        else:
            extreme = min(state.extreme_price, low)
            new_stop = min(state.chandelier_stop, extreme + self.config.chandelier_atr_multiplier * atr)
            stop_side = "buy"

        if new_stop == state.chandelier_stop:
            self.logger.info("    持仓中，吊灯止损无需更新。")
            return "position_no_stop_update"

        stop_order = self.broker.replace_stop_market_order(
            old_order_id=state.stop_order_id,
            side=stop_side,
            amount=state.position_size,
            stop_price=new_stop,
        )
        self.state_manager.update_chandelier_state(
            symbol=self.config.symbol,
            latest_high=high,
            latest_low=low,
            chandelier_stop=new_stop,
            stop_order_id=stop_order.order_id,
            last_kline_ts=latest_ts,
        )
        self.logger.info("    吊灯止损更新: %.4f -> %.4f", state.chandelier_stop, new_stop)
        return "updated_stop_order"

    def _print_latest_indicators(self, latest: pd.Series) -> None:
        ema_value = latest.get("ema_200", latest.get("ema_50", float("nan")))
        self.logger.info("    - Close: %.4f", float(latest["close"]))
        if pd.notna(ema_value):
            self.logger.info("    - EMA: %.4f", float(ema_value))
        if "adx_14" in latest and pd.notna(latest["adx_14"]):
            self.logger.info("    - ADX: %.2f", float(latest["adx_14"]))
        self.logger.info("    - Signal: %s", int(latest["signal"]))


class OkxOhlcvDataFeed:
    """通过 OKX REST 拉取闭合 K 线，并提供指标 warm-up 上下文。"""

    def __init__(
        self,
        broker: OkxBroker,
        symbol: str,
        timeframe: str = "4h",
        warmup_bars: int = 250,
    ) -> None:
        self.broker = broker
        self.symbol = symbol
        self.timeframe = timeframe
        self.warmup_bars = warmup_bars

    def fetch_ohlcv_frame(self) -> pd.DataFrame:
        rows = self.broker.exchange.fetch_ohlcv(
            self.symbol,
            timeframe=self.timeframe,
            limit=self.warmup_bars + 2,
        )
        if not rows:
            raise RuntimeError("未能从交易所拉取 OHLCV 数据。")

        data = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
        data["timestamp"] = pd.to_datetime(data["timestamp"], unit="ms", utc=True)
        data = data.drop_duplicates("timestamp").sort_values("timestamp").set_index("timestamp")
        numeric_cols = ["open", "high", "low", "close", "volume"]
        data[numeric_cols] = data[numeric_cols].apply(pd.to_numeric, errors="coerce")
        data = data.dropna(subset=numeric_cols)

        data = self._drop_unclosed_last_bar(data)
        if len(data) < self.warmup_bars:
            raise RuntimeError(f"K 线预热不足：需要 {self.warmup_bars} 根，实际 {len(data)} 根。")
        return data.tail(self.warmup_bars)

    def _drop_unclosed_last_bar(self, data: pd.DataFrame) -> pd.DataFrame:
        if data.empty:
            return data
        timeframe_delta = self._timeframe_delta()
        last_open = data.index[-1]
        if pd.Timestamp.now(tz="UTC") < last_open + timeframe_delta:
            return data.iloc[:-1]
        return data

    def _timeframe_delta(self) -> pd.Timedelta:
        if self.timeframe.endswith("h"):
            return pd.Timedelta(hours=int(self.timeframe[:-1]))
        if self.timeframe.endswith("m"):
            return pd.Timedelta(minutes=int(self.timeframe[:-1]))
        raise ValueError(f"暂不支持的 timeframe: {self.timeframe}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ptrade Cron-style Live Runner")
    parser.add_argument("--symbol", default="BTC/USDT")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--market", choices=["spot", "swap"], default="spot")
    parser.add_argument("--timeframe", default="4h")
    parser.add_argument("--warmup-bars", type=int, default=250)
    parser.add_argument("--state-db", default=None)
    parser.add_argument("--risk-per-trade", type=float, default=0.015)
    parser.add_argument("--account-equity", type=float, default=10_000.0)
    parser.add_argument("--ema-length", type=int, default=50)
    parser.add_argument("--adx-threshold", type=float, default=20.0)
    parser.add_argument("--force-signal", type=int, choices=[-1, 0, 1], default=None)
    parser.add_argument("--force-process", action="store_true")
    parser.add_argument("--allow-demo-force-signal", default=None)
    parser.add_argument("--adopt-exchange-position", action="store_true")
    parser.add_argument("--cleanup-stale-stops", action="store_true")
    parser.add_argument("--log-file", default="logs/live_runner.log")
    parser.add_argument("--alert-webhook", default=None)
    parser.add_argument("--no-alert-events", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    demo_force_phrase = "I_UNDERSTAND_DEMO_ORDER"
    if args.force_signal is not None and not args.dry_run:
        if not args.demo or args.allow_demo_force_signal != demo_force_phrase:
            raise SystemExit(
                "--force-signal 默认只能在 --dry-run 模式下使用。"
                f"如需 OKX Demo 实单演练，必须同时提供 --demo --allow-demo-force-signal {demo_force_phrase}"
            )
    if args.force_process and not args.dry_run:
        raise SystemExit("--force-process 只能在 --dry-run 模式下使用。")
    if args.adopt_exchange_position and not args.demo:
        raise SystemExit("--adopt-exchange-position 当前只允许在 --demo 模式下使用。")
    if args.cleanup_stale_stops and not args.demo:
        raise SystemExit("--cleanup-stale-stops 当前只允许在 --demo 模式下使用。")

    state_db = args.state_db
    if state_db is None:
        state_db = "dry_run_state.db" if args.dry_run else "live_state.db"

    mode = "DRY-RUN" if args.dry_run else "LIVE"
    logger = setup_live_logger(args.log_file)
    logger.info("[0] 启动 Live Runner (模式: %s) -> 状态库: %s", mode, Path(state_db).resolve())
    if args.dry_run:
        logger.info("    当前运行在沙盒状态库和 dry-run 下单拦截模式。")

    broker = OkxBroker(
        BrokerConfig(
            symbol=args.symbol,
            demo=args.demo,
            default_type=args.market,
            td_mode="cash" if args.market == "spot" else "cross",
            position_mode="net",
            dry_run=args.dry_run,
        )
    )
    state_manager = StateManager(state_db)
    try:
        runner = LiveRunner(
            config=LiveRunnerConfig(
                symbol=args.symbol,
                risk_per_trade=args.risk_per_trade,
                ema_length=args.ema_length,
                adx_threshold=args.adx_threshold,
                account_equity=args.account_equity,
                timeframe=args.timeframe,
                warmup_bars=args.warmup_bars,
                force_signal=args.force_signal,
                force_process=args.force_process,
                adopt_exchange_position=args.adopt_exchange_position,
                cleanup_stale_stops=args.cleanup_stale_stops,
            ),
            state_manager=state_manager,
            broker=broker,
            data_feed=OkxOhlcvDataFeed(
                broker=broker,
                symbol=args.symbol,
                timeframe=args.timeframe,
                warmup_bars=args.warmup_bars,
            ),
            logger=logger,
        )
        result = runner.run_once()
        if not args.no_alert_events and result in {"entered_position", "updated_stop_order"}:
            send_webhook_alert(
                f"ptrade live_runner event: {result} ({args.symbol}, mode={mode})",
                webhook_url=args.alert_webhook,
            )
    except Exception as exc:
        logger.exception("Live Runner 执行失败")
        send_webhook_alert(
            f"ptrade live_runner ERROR: {type(exc).__name__}: {exc}",
            webhook_url=args.alert_webhook,
        )
        raise
    finally:
        state_manager.close()


if __name__ == "__main__":
    main()
