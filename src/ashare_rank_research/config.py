"""Configuration loader with deep-merge and CLI override support.

Merge priority (highest wins):
  1. CLI overrides
  2. Mode overlay (smoke.yaml / full.yaml)
  3. default.yaml
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into a copy of *base*."""
    result = copy.deepcopy(base)
    for key, val in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            result[key] = _deep_merge(result[key], val)
        else:
            result[key] = copy.deepcopy(val)
    return result


def _load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def resolve_data_source(cfg: dict) -> str:
    """Determine the effective data source from config.

    Returns 'tushare' or 'synthetic'.
    Logic:
      - If data_source.provider == 'tushare', return 'tushare'.
      - Otherwise return 'synthetic'.
    """
    ds = cfg.get("data_source", {})
    if isinstance(ds, str):
        return "tushare" if ds == "tushare" else "synthetic"
    provider = ds.get("provider", "mock")
    return "tushare" if provider == "tushare" else "synthetic"


def resolve_data_dir(cfg: dict, project_root: Path) -> Path:
    """Resolve the raw data directory based on data source.

    Returns the path to either raw/tushare or raw/mock.
    """
    source = resolve_data_source(cfg)
    paths = cfg.get("data_paths", {})
    if source == "tushare":
        return project_root / paths.get("raw_tushare", "data/raw/tushare")
    else:
        return project_root / paths.get("raw_mock", "data/raw/mock")


class ConfigResolver:
    """Load, merge, and resolve YAML configs.

    Usage:
        resolver = ConfigResolver(config_path="configs/smoke.yaml")
        cfg = resolver.resolve()
    """

    # Keys that MUST exist in the final resolved config for Batch 1A.
    REQUIRED_KEYS_1A = {"mode", "start_date", "end_date", "labels"}

    def __init__(
        self,
        config_path: str | Path | None = None,
        cli_overrides: dict[str, Any] | None = None,
        project_root: Path | None = None,
    ):
        self.project_root = Path(project_root) if project_root else self._find_project_root()
        self.config_path = Path(config_path) if config_path else None
        self.cli_overrides = cli_overrides or {}

    # ------------------------------------------------------------------
    @staticmethod
    def _find_project_root() -> Path:
        """Walk up from cwd looking for pyproject.toml."""
        cur = Path.cwd()
        for parent in [cur, *cur.parents]:
            if (parent / "pyproject.toml").exists():
                return parent
        return cur

    # ------------------------------------------------------------------
    def resolve(self) -> dict[str, Any]:
        """Return the final merged config dict."""
        # 1. Load default.yaml
        default_path = self.project_root / "configs" / "default.yaml"
        if not default_path.exists():
            raise FileNotFoundError(f"default.yaml not found at {default_path}")
        cfg = _load_yaml(default_path)
        logger.info(f"Loaded base config: {default_path}")

        # 2. Overlay mode config if provided
        if self.config_path is not None:
            overlay_path = self.project_root / self.config_path if not Path(self.config_path).is_absolute() else Path(self.config_path)
            if overlay_path.exists():
                overlay = _load_yaml(overlay_path)
                cfg = _deep_merge(cfg, overlay)
                logger.info(f"Merged overlay config: {overlay_path}")
            else:
                raise FileNotFoundError(f"Config overlay not found: {overlay_path}")

        # 3. CLI overrides (flat key=value for now)
        if self.cli_overrides:
            cfg = _deep_merge(cfg, self.cli_overrides)

        # 4. Validate required keys
        missing = self.REQUIRED_KEYS_1A - set(cfg.keys())
        if missing:
            raise ValueError(f"Missing required config keys: {missing}")

        return cfg
