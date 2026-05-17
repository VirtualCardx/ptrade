"""OKX Demo 只读冒烟测试。

运行示例：
    venv\\Scripts\\python.exe -m ptrade.live_smoke --symbol BTC/USDT --demo --market spot

该脚本不会下单，只检查鉴权、market 精度、余额/仓位与挂单接口。
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import ccxt

from ptrade.live.broker import BrokerConfig, OkxBroker


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OKX Demo 只读冒烟测试")
    parser.add_argument("--symbol", default="BTC/USDT", help="交易标的，例如 BTC/USDT 或 BTC/USDT:USDT")
    parser.add_argument("--demo", action="store_true", help="启用 OKX simulated trading")
    parser.add_argument("--market", choices=["spot", "swap"], default="spot", help="市场类型")
    parser.add_argument("--test-amount", type=float, default=0.1234567, help="精度测试数量")
    parser.add_argument("--test-price", type=float, default=65432.12345, help="精度测试价格")
    return parser


def run_smoke(args: argparse.Namespace) -> bool:
    print(f"[1] 初始化 CCXT OKX 实例... [SANDBOX: {str(args.demo).upper()}]")
    broker = OkxBroker(
        BrokerConfig(
            symbol=args.symbol,
            demo=args.demo,
            default_type=args.market,
            td_mode="cash" if args.market == "spot" else "cross",
            position_mode="net",
        )
    )

    print("[2] 鉴权与时钟同步测试 -> ", end="")
    started = time.perf_counter()
    balance = broker.fetch_balance()
    latency_ms = (time.perf_counter() - started) * 1000
    print(f"OK (延迟: {latency_ms:.0f}ms)")

    print(f"[3] 加载 Market 数据 ({args.symbol})...")
    market = broker.exchange.markets[args.symbol]
    print_market_details(market)

    normalized_amount = broker.normalize_amount(args.test_amount)
    normalized_price = broker.normalize_price(args.test_price)
    print(f"[4] 精度规整测试 (输入 {args.test_amount} BTC) -> 规整后: {normalized_amount}")
    print(f"    价格规整测试 (输入 {args.test_price}) -> 规整后: {normalized_price}")

    print("[5] 获取当前仓位 (fetch_position) -> ", end="")
    position = broker.fetch_position()
    if position.side == "FLAT":
        print("空仓")
    else:
        print(f"{position.side} {position.size}")

    print("[6] 获取当前挂单 (fetch_open_orders) -> ", end="")
    open_orders = broker.fetch_open_orders()
    print(f"{len(open_orders)} 个挂单")

    print("[7] 账户模式校验 -> ", end="")
    if args.market == "spot":
        print("OK (Spot 无双向持仓模式)")
    else:
        print("请确认 OKX 网页端为 One-way / Net Mode；脚本订单参数使用 posSide=net")

    quote_asset = market.get("quote") or args.symbol.split("/")[-1].split(":")[0]
    quote_total = balance.get("total", {}).get(quote_asset)
    if quote_total is not None:
        print(f"    {quote_asset} 总余额: {quote_total}")

    print("[OK] 冒烟测试全线通过，API 已就绪！")
    return True


def print_market_details(market: dict[str, Any]) -> None:
    precision = market.get("precision", {})
    limits = market.get("limits", {})
    print(f"    - Base: {market.get('base')}")
    print(f"    - Quote: {market.get('quote')}")
    print(f"    - 价格精度: {precision.get('price')}")
    print(f"    - 数量精度: {precision.get('amount')}")
    print(f"    - 最小下单量: {limits.get('amount', {}).get('min')}")
    print(f"    - 最小下单额: {limits.get('cost', {}).get('min')}")
    if market.get("contract"):
        print(f"    - 合约面值 contractSize: {market.get('contractSize')}")


def main() -> None:
    try:
        run_smoke(build_parser().parse_args())
    except ccxt.AuthenticationError as exc:
        print("\n[AUTH ERROR] OKX 鉴权失败。")
        print("可能原因：")
        print("  1. API Key 来自真实盘，但当前使用了 --demo。")
        print("  2. API Key 来自模拟盘，但请求没有进入 simulated trading 环境。")
        print("  3. OKX_API_PASSWORD 不是创建 API Key 时填写的 Passphrase。")
        print("  4. API Key 已被撤销、权限不足，或 IP 白名单不匹配。")
        print(f"原始错误: {exc}")
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
