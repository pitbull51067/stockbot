import os
import pathlib
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
SECRET_KEYS = ("DISCORD_WEBHOOK_URL", "FINNHUB_API_KEY", "REDDIT_CLIENT_ID", "REDDIT_CLIENT_SECRET", "SEC_USER_AGENT")


def load(path=None):
    p = pathlib.Path(path) if path else ROOT / "config.yaml"
    cfg = yaml.safe_load(p.read_text())
    cfg["root"] = str(ROOT)
    cfg["secrets"] = {k: os.environ.get(k, "").strip() for k in SECRET_KEYS}
    if cfg["secrets"]["SEC_USER_AGENT"]:  # keeps your email out of the (possibly public) files
        cfg["events"]["sec_user_agent"] = cfg["secrets"]["SEC_USER_AGENT"]
    return cfg


def path(cfg, key):
    p = pathlib.Path(cfg["paths"][key])
    return p if p.is_absolute() else pathlib.Path(cfg["root"]) / p
