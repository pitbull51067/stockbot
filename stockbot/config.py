"""Configuration loading and repository-relative path helpers."""

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
SECRET_KEYS = ("DISCORD_WEBHOOK_URL", "DISCORD_STATUS_WEBHOOK_URL", "FINNHUB_API_KEY", "SEC_USER_AGENT")


def load(path=None):
    """Load YAML configuration and inject secrets from environment variables."""
    config_path = Path(path) if path else ROOT / "config.yaml"
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    cfg["root"] = str(ROOT)
    cfg["secrets"] = {key: os.environ.get(key, "").strip() for key in SECRET_KEYS}
    if cfg["secrets"].get("SEC_USER_AGENT"):
        cfg.setdefault("events", {})["sec_user_agent"] = cfg["secrets"]["SEC_USER_AGENT"]
    return cfg


def path(cfg, key):
    """Resolve a configured data path relative to the repository root."""
    value = cfg.get("paths", {}).get(key)
    if not value:
        raise KeyError(f"Missing paths.{key} in config.yaml")
    candidate = Path(value)
    return candidate if candidate.is_absolute() else Path(cfg["root"]) / candidate
