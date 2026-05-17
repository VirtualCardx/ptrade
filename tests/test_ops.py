"""实盘运维工具测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ptrade.live.ops import send_webhook_alert, setup_live_logger


class OpsTest(unittest.TestCase):
    def test_setup_live_logger_writes_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            log_path = Path(tmp_dir) / "live_runner.log"
            logger = setup_live_logger(log_path)
            logger.info("hello logging")
            for handler in logger.handlers:
                handler.flush()

            self.assertTrue(log_path.exists())
            self.assertIn("hello logging", log_path.read_text(encoding="utf-8"))
            for handler in list(logger.handlers):
                logger.removeHandler(handler)
                handler.close()

    def test_send_webhook_alert_without_url_is_noop(self) -> None:
        self.assertFalse(send_webhook_alert("hello", webhook_url=None))


if __name__ == "__main__":
    unittest.main()
