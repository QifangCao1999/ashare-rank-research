"""Tushare client — token resolution and API initialization.

Token sources (checked in order):
  1. TUSHARE_TOKEN environment variable
  2. .env file in project root (if python-dotenv available)
  3. Tushare's own ~/.tushare/token (set via ts.set_token())

Token MUST NOT appear in logs, reports, tests, or git.
If token is unavailable, callers should fall back to mock/synthetic data.
"""

from __future__ import annotations

import os
from pathlib import Path

from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


def _try_dotenv() -> str | None:
    """Try to load .env from project root via python-dotenv."""
    try:
        from dotenv import load_dotenv
        # Walk up from this file to find project root
        cur = Path(__file__).resolve()
        for parent in [cur.parent, *cur.parents]:
            env_file = parent / ".env"
            if env_file.exists():
                load_dotenv(env_file, override=False)
                token = os.environ.get("TUSHARE_TOKEN")
                if token and token.strip() and token.strip() != "your_token_here":
                    return token.strip()
                break
    except ImportError:
        pass
    return None


def _try_tushare_config() -> str | None:
    """Try to read token from Tushare's own config file (~/.tushare/token)."""
    token_path = Path.home() / ".tushare" / "token"
    if token_path.exists():
        try:
            token = token_path.read_text().strip()
            if token and token != "your_token_here":
                return token
        except Exception:
            pass
    return None


def get_tushare_token() -> str | None:
    """Read token from available sources. Returns None if not found.

    Priority: env var → .env file → ~/.tushare/token
    Token is NEVER logged.
    """
    # 1. Environment variable
    token = os.environ.get("TUSHARE_TOKEN")
    if token and token.strip() and token.strip() != "your_token_here":
        logger.info("Tushare token detected from TUSHARE_TOKEN env var (not printed for security).")
        return token.strip()

    # 2. .env file
    token = _try_dotenv()
    if token:
        logger.info("Tushare token detected from .env file (not printed for security).")
        return token

    # 3. Tushare's own config
    token = _try_tushare_config()
    if token:
        logger.info("Tushare token detected from ~/.tushare/token (not printed for security).")
        return token

    logger.warning("TUSHARE_TOKEN not found in env, .env, or ~/.tushare/token — will use mock/synthetic data.")
    return None


def has_tushare_token() -> bool:
    """Check if a valid Tushare token is available."""
    return get_tushare_token() is not None
