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

from . import atomicio, config, settings

WATCHLIST_FILE = config._ROOT / "watchlist.json"

DEFAULTS = {"horizon": "30m", "enabled": True, "telegram_chat_id": ""}
SEED = [{"symbol": "^XSP", **DEFAULTS}]


def _normalize(items) -> list[dict]:
    """Keep only well-formed entries, with defaults filled in."""
    out = []
    if isinstance(items, list):
        for it in items:
            if isinstance(it, dict) and it.get("symbol"):
                out.append({**DEFAULTS, **it, "symbol": it["symbol"].upper()})
    return out


def load() -> list[dict]:
    """Read the watchlist; seed with ^XSP on first use. Never raises."""
    items = _normalize(atomicio.read_json_or_default(WATCHLIST_FILE, []))
    return items or list(SEED)


def save(items: list[dict]) -> None:
    atomicio.write_json(WATCHLIST_FILE, items)


def _mutate(fn) -> list[dict]:
    """Locked read-modify-write.

    Every edit here used to load, change the list in memory, and write the
    whole file back. Two edits in flight — two Settings tabs, or the watchlist
    input firing on both Enter and blur — each wrote from their own older
    read, so the second silently undid the first."""

    def _apply(cur) -> list[dict]:
        items = _normalize(cur) or list(SEED)
        fn(items)
        return items

    return atomicio.update_json(WATCHLIST_FILE, _apply, [])


def add(symbol: str, horizon: str = "30m", telegram_chat_id: str = "") -> list[dict]:
    symbol = symbol.strip().upper()

    def _fn(items: list[dict]) -> None:
        for it in items:
            if it["symbol"] == symbol:  # update in place
                it.update({"horizon": horizon or it["horizon"],
                           "telegram_chat_id": telegram_chat_id
                           or it.get("telegram_chat_id", "")})
                return
        items.append({"symbol": symbol, "horizon": horizon or DEFAULTS["horizon"],
                      "enabled": True, "telegram_chat_id": telegram_chat_id})

    return _mutate(_fn)


def remove(symbol: str) -> list[dict]:
    symbol = symbol.strip().upper()
    return _mutate(
        lambda items: items.__setitem__(
            slice(None), [it for it in items if it["symbol"] != symbol]))


def set_enabled(symbol: str, enabled: bool) -> list[dict]:
    symbol = symbol.strip().upper()

    def _fn(items: list[dict]) -> None:
        for it in items:
            if it["symbol"] == symbol:
                it["enabled"] = bool(enabled)

    return _mutate(_fn)


def update(symbol: str, horizon: str | None = None, enabled: bool | None = None,
           telegram_chat_id: str | None = None) -> list[dict]:
    """Partial edit of one entry (Settings page). None = leave unchanged."""
    symbol = symbol.strip().upper()

    def _fn(items: list[dict]) -> None:
        for it in items:
            if it["symbol"] == symbol:
                if horizon is not None:
                    it["horizon"] = horizon.strip() or DEFAULTS["horizon"]
                if enabled is not None:
                    it["enabled"] = bool(enabled)
                if telegram_chat_id is not None:
                    it["telegram_chat_id"] = telegram_chat_id.strip()

    return _mutate(_fn)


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