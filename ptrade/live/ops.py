"""实盘运维工具：持久化日志与 webhook 报警。"""

from __future__ import annotations

import json
import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path
from urllib import request
from urllib.error import URLError


def setup_live_logger(
    log_path: str | Path = "logs/live_runner.log",
    level: int = logging.INFO,
) -> logging.Logger:
    """配置 live runner 日志，同时输出到控制台和滚动文件。"""

    logger = logging.getLogger("ptrade.live")
    logger.setLevel(level)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        fmt="%(asctime)s %(levelname)s %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        log_path,
        maxBytes=5 * 1024 * 1024,
        backupCount=10,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def send_webhook_alert(
    message: str,
    webhook_url: str | None = None,
    timeout: float = 10.0,
) -> bool:
    """发送通用 webhook 报警；未配置 URL 时安全 no-op。"""

    url = webhook_url or os.getenv("PTRADE_ALERT_WEBHOOK_URL")
    if not url:
        return False

    payload = json.dumps({"text": message, "content": message}).encode("utf-8")
    req = request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=timeout) as response:
            return 200 <= response.status < 300
    except URLError:
        return False
