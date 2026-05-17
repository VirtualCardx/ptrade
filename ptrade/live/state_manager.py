"""SQLite 状态管理器。

实盘机器人是有状态系统：程序重启后必须恢复持仓、入场价、吊灯止损位、
最后处理 K 线时间戳和本地交易审计日志。本模块只使用 Python 标准库 sqlite3。
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterator, Optional


class PositionSide(str, Enum):
    """当前持仓方向。"""

    LONG = "LONG"
    SHORT = "SHORT"
    FLAT = "FLAT"


class TradeAction(str, Enum):
    """本地交易流水动作。"""

    ENTRY = "ENTRY"
    TAKE_PROFIT = "TAKE_PROFIT"
    STOP_LOSS = "STOP_LOSS"
    EXIT = "EXIT"


@dataclass(frozen=True)
class TradingState:
    """当前交易状态快照。"""

    symbol: str
    position_side: PositionSide = PositionSide.FLAT
    position_size: float = 0.0
    entry_price: float = 0.0
    extreme_price: float = 0.0
    chandelier_stop: float = 0.0
    stop_order_id: str = ""
    last_kline_ts: int = 0
    updated_at: int = 0


@dataclass(frozen=True)
class TradeJournalEntry:
    """本地交易流水。"""

    order_id: str
    symbol: str
    action: TradeAction
    fill_price: float
    position_size: float
    timestamp: int
    note: str = ""


class StateManager:
    """负责 SQLite 初始化、状态快照和交易流水读写。"""

    def __init__(self, db_path: str | Path = "live_state.db", timeout: float = 30.0) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(
            self.db_path,
            timeout=timeout,
            isolation_level=None,
            check_same_thread=False,
        )
        self.connection.row_factory = sqlite3.Row
        self._initialize()

    def close(self) -> None:
        """关闭数据库连接。"""

        self.connection.close()

    def _initialize(self) -> None:
        """创建表结构并开启 WAL，提高读写稳定性。"""

        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA foreign_keys=ON")
        with self.transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trading_state (
                    symbol TEXT PRIMARY KEY,
                    position_side TEXT NOT NULL CHECK(position_side IN ('LONG', 'SHORT', 'FLAT')),
                    position_size REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    extreme_price REAL NOT NULL,
                    chandelier_stop REAL NOT NULL,
                    stop_order_id TEXT NOT NULL DEFAULT '',
                    last_kline_ts INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                )
                """
            )
            columns = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(trading_state)").fetchall()
            }
            if "stop_order_id" not in columns:
                conn.execute("ALTER TABLE trading_state ADD COLUMN stop_order_id TEXT NOT NULL DEFAULT ''")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trade_journal (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    order_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    action TEXT NOT NULL,
                    fill_price REAL NOT NULL,
                    position_size REAL NOT NULL,
                    timestamp INTEGER NOT NULL,
                    note TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_trade_journal_symbol_ts
                ON trade_journal(symbol, timestamp)
                """
            )

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """显式事务上下文，确保写入原子性。"""

        try:
            self.connection.execute("BEGIN IMMEDIATE")
            yield self.connection
            self.connection.commit()
        except Exception:
            self.connection.rollback()
            raise

    def get_state(self, symbol: str) -> TradingState:
        """读取当前状态；不存在时返回 FLAT 默认状态。"""

        row = self.connection.execute(
            """
            SELECT symbol, position_side, position_size, entry_price,
                   extreme_price, chandelier_stop, stop_order_id, last_kline_ts, updated_at
            FROM trading_state
            WHERE symbol = ?
            """,
            (symbol,),
        ).fetchone()
        if row is None:
            return TradingState(symbol=symbol)
        return self._row_to_state(row)

    def upsert_state(self, state: TradingState) -> None:
        """插入或更新交易状态。"""

        updated_at = state.updated_at or int(time.time())
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO trading_state (
                    symbol, position_side, position_size, entry_price,
                    extreme_price, chandelier_stop, stop_order_id, last_kline_ts, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    position_side = excluded.position_side,
                    position_size = excluded.position_size,
                    entry_price = excluded.entry_price,
                    extreme_price = excluded.extreme_price,
                    chandelier_stop = excluded.chandelier_stop,
                    stop_order_id = excluded.stop_order_id,
                    last_kline_ts = excluded.last_kline_ts,
                    updated_at = excluded.updated_at
                """,
                (
                    state.symbol,
                    state.position_side.value,
                    state.position_size,
                    state.entry_price,
                    state.extreme_price,
                    state.chandelier_stop,
                    state.stop_order_id,
                    state.last_kline_ts,
                    updated_at,
                ),
            )

    def open_position(
        self,
        symbol: str,
        side: PositionSide,
        position_size: float,
        entry_price: float,
        chandelier_stop: float,
        stop_order_id: str,
        last_kline_ts: int,
    ) -> TradingState:
        """记录新开仓状态，初始化极值为入场价。"""

        if side == PositionSide.FLAT:
            raise ValueError("open_position 不接受 FLAT 方向。")
        state = TradingState(
            symbol=symbol,
            position_side=side,
            position_size=position_size,
            entry_price=entry_price,
            extreme_price=entry_price,
            chandelier_stop=chandelier_stop,
            stop_order_id=stop_order_id,
            last_kline_ts=last_kline_ts,
        )
        self.upsert_state(state)
        return self.get_state(symbol)

    def mark_flat(self, symbol: str, last_kline_ts: Optional[int] = None) -> TradingState:
        """清空持仓状态，但保留最后处理 K 线时间戳。"""

        current = self.get_state(symbol)
        state = TradingState(
            symbol=symbol,
            position_side=PositionSide.FLAT,
            position_size=0.0,
            entry_price=0.0,
            extreme_price=0.0,
            chandelier_stop=0.0,
            stop_order_id="",
            last_kline_ts=current.last_kline_ts if last_kline_ts is None else last_kline_ts,
        )
        self.upsert_state(state)
        return self.get_state(symbol)

    def update_chandelier_state(
        self,
        symbol: str,
        latest_high: float,
        latest_low: float,
        chandelier_stop: float,
        stop_order_id: Optional[str],
        last_kline_ts: int,
    ) -> TradingState:
        """持久化极值和最新吊灯止损位。"""

        current = self.get_state(symbol)
        if current.position_side == PositionSide.FLAT:
            raise ValueError("空仓状态不能更新吊灯止损。")

        if current.position_side == PositionSide.LONG:
            extreme_price = max(current.extreme_price, latest_high)
        else:
            extreme_price = min(current.extreme_price, latest_low)

        state = TradingState(
            symbol=symbol,
            position_side=current.position_side,
            position_size=current.position_size,
            entry_price=current.entry_price,
            extreme_price=extreme_price,
            chandelier_stop=chandelier_stop,
            stop_order_id=current.stop_order_id if stop_order_id is None else stop_order_id,
            last_kline_ts=last_kline_ts,
        )
        self.upsert_state(state)
        return self.get_state(symbol)

    def has_processed_kline(self, symbol: str, kline_ts: int) -> bool:
        """检查 K 线是否已经处理，防止重启后重复开单。"""

        return self.get_state(symbol).last_kline_ts >= kline_ts

    def mark_kline_processed(self, symbol: str, kline_ts: int) -> TradingState:
        """只更新最后处理 K 线时间戳。"""

        current = self.get_state(symbol)
        state = TradingState(
            symbol=current.symbol,
            position_side=current.position_side,
            position_size=current.position_size,
            entry_price=current.entry_price,
            extreme_price=current.extreme_price,
            chandelier_stop=current.chandelier_stop,
            stop_order_id=current.stop_order_id,
            last_kline_ts=max(current.last_kline_ts, kline_ts),
        )
        self.upsert_state(state)
        return self.get_state(symbol)

    def record_trade(self, entry: TradeJournalEntry) -> None:
        """写入本地交易流水。"""

        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO trade_journal (
                    order_id, symbol, action, fill_price,
                    position_size, timestamp, note
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.order_id,
                    entry.symbol,
                    entry.action.value,
                    entry.fill_price,
                    entry.position_size,
                    entry.timestamp,
                    entry.note,
                ),
            )

    def list_trades(self, symbol: str, limit: int = 100) -> list[TradeJournalEntry]:
        """读取最近交易流水。"""

        rows = self.connection.execute(
            """
            SELECT order_id, symbol, action, fill_price, position_size, timestamp, note
            FROM trade_journal
            WHERE symbol = ?
            ORDER BY timestamp DESC, id DESC
            LIMIT ?
            """,
            (symbol, limit),
        ).fetchall()
        return [self._row_to_trade(row) for row in rows]

    @staticmethod
    def _row_to_state(row: sqlite3.Row) -> TradingState:
        return TradingState(
            symbol=str(row["symbol"]),
            position_side=PositionSide(str(row["position_side"])),
            position_size=float(row["position_size"]),
            entry_price=float(row["entry_price"]),
            extreme_price=float(row["extreme_price"]),
            chandelier_stop=float(row["chandelier_stop"]),
            stop_order_id=str(row["stop_order_id"]),
            last_kline_ts=int(row["last_kline_ts"]),
            updated_at=int(row["updated_at"]),
        )

    @staticmethod
    def _row_to_trade(row: sqlite3.Row) -> TradeJournalEntry:
        return TradeJournalEntry(
            order_id=str(row["order_id"]),
            symbol=str(row["symbol"]),
            action=TradeAction(str(row["action"])),
            fill_price=float(row["fill_price"]),
            position_size=float(row["position_size"]),
            timestamp=int(row["timestamp"]),
            note=str(row["note"]),
        )
