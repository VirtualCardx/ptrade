"""主控脚本：串联数据、策略、回测和报告。"""

from __future__ import annotations

import argparse
from pathlib import Path

from ptrade.backtest import BacktestConfig, BacktestSimulator, ExitLogic
from ptrade.config import AppConfig
from ptrade.data_fetcher import DataFetcher, FetchConfig
from ptrade.dataset import filter_by_date
from ptrade.reporting import export_results, print_metrics, print_signal_diagnostics
from ptrade.strategy import StrategyConfig, StrategyEngine
from ptrade.visualization import BacktestChart


def build_parser() -> argparse.ArgumentParser:
    """构建极简 CLI，便于调整回测参数。"""

    parser = argparse.ArgumentParser(description="BTC/USDT 4H BB-KC Squeeze 本地回测")
    parser.add_argument("--symbol", default="BTC/USDT", help="交易标的，默认 BTC/USDT")
    parser.add_argument("--timeframe", default="4h", help="K 线周期，默认 4h")
    parser.add_argument("--since", default="2018-01-01", help="起始日期，默认 2018-01-01")
    parser.add_argument("--start-date", default=None, help="回测切片开始日期，例如 2024-01-01")
    parser.add_argument("--end-date", default=None, help="回测切片结束日期，例如 2026-05-16")
    parser.add_argument("--max-bars", type=int, default=20000, help="最多拉取 K 线数量")
    parser.add_argument("--initial-cash", type=float, default=10_000.0, help="初始资金")
    parser.add_argument("--fee-rate", type=float, default=0.0005, help="单边手续费率")
    parser.add_argument("--slippage-rate", type=float, default=0.001, help="每次成交滑点")
    parser.add_argument("--risk-per-trade", type=float, default=0.02, help="单笔最大风险占权益比例")
    parser.add_argument("--max-position-fraction", type=float, default=1.0, help="最大名义仓位占权益比例")
    parser.add_argument("--ema-length", type=int, default=200, help="趋势过滤 EMA 周期")
    parser.add_argument("--adx-threshold", type=float, default=20.0, help="ADX 过滤阈值；设为 0 近似关闭过滤")
    parser.add_argument(
        "--exit-logic",
        default="bb_mid",
        help="离场逻辑：bb_mid、3R、fixed_r、chandelier 或 chandelier_2.5",
    )
    parser.add_argument("--chart", action="store_true", help="导出 HTML/SVG 可视化对账图")
    parser.add_argument("--chart-bars", type=int, default=1200, help="可视化最近多少根 K 线")
    parser.add_argument("--no-cache", action="store_true", help="禁用本地 K 线缓存")
    parser.add_argument("--output-dir", default="output", help="结果导出目录")
    return parser


def config_from_args(args: argparse.Namespace) -> AppConfig:
    """从命令行参数生成项目配置。"""

    exit_logic, take_profit_r, chandelier_multiplier = parse_exit_logic(args.exit_logic)
    return AppConfig(
        fetch=FetchConfig(
            symbol=args.symbol,
            timeframe=args.timeframe,
            since=args.since,
            max_bars=args.max_bars,
            use_cache=not args.no_cache,
        ),
        strategy=StrategyConfig(
            ema_length=args.ema_length,
            adx_threshold=args.adx_threshold,
        ),
        backtest=BacktestConfig(
            initial_cash=args.initial_cash,
            fee_rate=args.fee_rate,
            slippage_rate=args.slippage_rate,
            risk_per_trade=args.risk_per_trade,
            max_position_fraction=args.max_position_fraction,
            exit_logic=exit_logic,
            take_profit_r_multiple=take_profit_r,
            chandelier_atr_multiplier=chandelier_multiplier,
        ),
        output_dir=Path(args.output_dir),
        chart=args.chart,
        chart_bars=args.chart_bars,
        start_date=args.start_date,
        end_date=args.end_date,
    )


def parse_exit_logic(value: str) -> tuple[ExitLogic, float, float]:
    """解析离场逻辑参数，支持 3R 和 chandelier_2.5 这类简洁写法。"""

    normalized = value.strip().lower()
    if normalized == "bb_mid":
        return ExitLogic.BB_MID, 3.0, 2.5
    if normalized in {"fixed_r", "3r"}:
        return ExitLogic.FIXED_R, 3.0, 2.5
    if normalized.endswith("r") and normalized[:-1].replace(".", "", 1).isdigit():
        return ExitLogic.FIXED_R, float(normalized[:-1]), 2.5
    if normalized == "chandelier":
        return ExitLogic.CHANDELIER, 3.0, 2.5
    if normalized.startswith("chandelier_"):
        multiplier_text = normalized.split("_", 1)[1]
        return ExitLogic.CHANDELIER, 3.0, float(multiplier_text)
    raise ValueError("不支持的 --exit-logic，请使用 bb_mid、3R、fixed_r、chandelier 或 chandelier_2.5")


def run_backtest(config: AppConfig) -> dict[str, float]:
    """执行完整回测流程，并导出结果。"""

    fetcher = DataFetcher(config.fetch)
    raw_data = fetcher.fetch_ohlcv()
    raw_data = filter_by_date(raw_data, None, config.end_date)

    strategy = StrategyEngine(config.strategy)
    signal_data = strategy.add_indicators_and_signals(raw_data)
    signal_data = filter_by_date(signal_data, config.start_date, config.end_date)
    print_signal_diagnostics(signal_data)

    simulator = BacktestSimulator(config.backtest)
    equity_curve, metrics = simulator.run(signal_data)

    print_metrics(metrics)
    trades = simulator.trades_frame()
    export_results(config.output_dir, equity_curve, trades)
    if config.chart:
        chart_path = config.output_dir / "backtest_chart.html"
        BacktestChart().export(signal_data, trades, chart_path, bars=config.chart_bars)
        print(f"可视化对账图已导出到: {chart_path.resolve()}")
    print(f"\n结果文件已导出到: {config.output_dir.resolve()}")
    return metrics


def main() -> None:
    args = build_parser().parse_args()
    run_backtest(config_from_args(args))


if __name__ == "__main__":
    main()
