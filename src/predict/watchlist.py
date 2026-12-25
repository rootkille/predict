"""Watchlist — the set of symbols tracked automatically.

Stored at project root (watchlist.json), deliberately OUTSIDE predictions/
so record-globbing code (history, scoring, tracking) never sees it.

Entry shape:
  {
    "symbol": "^XSP",
    "horizon": "30m",            # horizon used by the intraday predictor
    "enabled": true,
    "telegram_chat_id": "-100…"  # optional per-symbol routing override
  }
"""
from __future__ import annotations

import json

from . import config, settings

WATCHLIST_FILE = config._ROOT / "watchlist.json"

DEFAULTS = {"horizon": "30m", "enabled": True, "telegram_chat_id": ""}


def load() -> list[dict]:
    """Read the watchlist; seed with ^XSP on first use. Never raises."""
    try:
        if WATCHLIST_FILE.exists():
            items = json.loads(WATCHLIST_FILE.read_text())
            if isinstance(items, list):
                out = []
                for it in items:
                    if isinstance(it, dict) and it.get("symbol"):
                        out.append({**DEFAULTS, **it, "symbol": it["symbol"].upper()})
                if out:
                    return out
    except Exception:
        pass
    return [{"symbol": "^XSP", **DEFAULTS}]


def save(items: list[dict]) -> None:
    WATCHLIST_FILE.write_text(json.dumps(items, indent=2))


def add(symbol: str, horizon: str = "30m", telegram_chat_id: str = "") -> list[dict]:
    items = load()
    symbol = symbol.strip().upper()
    for it in items:
        if it["symbol"] == symbol:  # update in place
            it.update({"horizon": horizon or it["horizon"],
                       "telegram_chat_id": telegram_chat_id or it.get("telegram_chat_id", "")})
            save(items)
            return items
    items.append({"symbol": symbol, "horizon": horizon or DEFAULTS["horizon"],
                  "enabled": True, "telegram_chat_id": telegram_chat_id})
    save(items)
    return items


def remove(symbol: str) -> list[dict]:
    symbol = symbol.strip().upper()
    items = [it for it in load() if it["symbol"] != symbol]
    save(items)
    return items


def set_enabled(symbol: str, enabled: bool) -> list[dict]:
    symbol = symbol.strip().upper()
    items = load()
    for it in items:
        if it["symbol"] == symbol:
            it["enabled"] = bool(enabled)
    save(items)
    return items


def update(symbol: str, horizon: str | None = None, enabled: bool | None = None,
           telegram_chat_id: str | None = None) -> list[dict]:
    """Partial edit of one entry (Settings page). None = leave unchanged."""
    symbol = symbol.strip().upper()
    items = load()
    for it in items:
        if it["symbol"] == symbol:
            if horizon is not None:
                it["horizon"] = horizon.strip() or DEFAULTS["horizon"]
            if enabled is not None:
                it["enabled"] = bool(enabled)
            if telegram_chat_id is not None:
                it["telegram_chat_id"] = telegram_chat_id.strip()
    save(items)
    return items


def get(symbol: str) -> dict | None:
    symbol = symbol.strip().upper()
    for it in load():
        if it["symbol"] == symbol:
            return it
    return None


def enabled() -> list[dict]:
    return [it for it in load() if it.get("enabled", True)]


def chat_for(symbol: str) -> str | None:
    """Telegram chat for a symbol: its watchlist override, else the default
    (settings.json override -> .env)."""
    it = get(symbol)
    if it and it.get("telegram_chat_id"):
        return str(it["telegram_chat_id"])
    return settings.tg_default_chat() or None