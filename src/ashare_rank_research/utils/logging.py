"""Logging utilities for ashare_rank_research.

All log output must:
- Never print Tushare tokens
- Always indicate data_source (mock/synthetic/tushare)
"""

import logging
import re
import sys


class TokenFilter(logging.Filter):
    """Filter that redacts anything that looks like a Tushare token."""

    _TOKEN_PATTERN = re.compile(r"[a-f0-9]{32,}", re.IGNORECASE)

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self._TOKEN_PATTERN.sub("[REDACTED_TOKEN]", record.msg)
        return True


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Create a logger with token-safe filtering."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        handler.addFilter(TokenFilter())
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger
