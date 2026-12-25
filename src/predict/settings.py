"""Runtime-editable settings — the Settings page backend.

.env holds secrets and boot-time defaults; settings.json holds the values
the user can change from the UI WITHOUT a restart. Resolution order for
every value: settings.json override -> .env / config default (empty string
in settings.json always means "follow .env").

Stored at project root (like watchlist.json), deliberately OUTSIDE
predictions/ so record-globbing code paths never see it.
"""
from __future__ import annotations

import copy
import json

from . import config

SETTINGS_FILE = config._ROOT / "settings.json"

DEFAULTS = {
    "telegram": {
        "enabled": True,          # master switch for all pushes
        "bot_token": "",          # empty = .env TELEGRAM_BOT_TOKEN
        "default_chat_id": "",    # empty = .env TELEGRAM_CHAT_ID
        "dm_chat_id": "",         # empty = .env TELEGRAM_DM_CHAT_ID
    },
    "predict": {
        "default_horizon": "close",
    },
    "options": {
        "enabled": True,        # CALL/PUT/SKIP verdicts + paper loop
        "call_min_prob": 0.60,  # P(up) >= this -> CALL candidate
        "put_max_prob": 0.40,   # P(up) <= this -> PUT candidate
        "flip_margin": 0.10,    # extra prob needed to REVERSE an open position
        "min_move_pct": 0.15,   # horizon sigma must clear this to trade
        "max_vix1d": 30.0,      # buy veto above this 1-day IV
        "cost_pct": 20.0,       # round-trip friction allowance, % of premium
    },
}

# Whitelist the PATCH endpoint accepts: {section: {key: python type}}.
# Unknown sections/keys are ignored; wrong types are ignored per-key.
# float accepts ints too (JSON sends 1 for 1.0) and coerces on store.
WRITABLE = {
    "telegram": {"enabled": bool, "bot_token": str,
                 "default_chat_id": str, "dm_chat_id": str},
    "predict": {"default_horizon": str},
    "options": {"enabled": bool, "call_min_prob": float, "put_max_prob": float,
                "flip_margin": float,
                "min_move_pct": float, "max_vix1d": float, "cost_pct": float},
}


def _type_ok(v, typ) -> bool:
    if typ is float:
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    return isinstance(v, typ)


def _coerce(v, typ):
    if typ is str:
        return str(v).strip()
    if typ is bool:
        return bool(v)
    if typ is float:
        return float(v)
    return v


def load() -> dict:
    """Current settings (defaults merged with the file). Never raises."""
    st = copy.deepcopy(DEFAULTS)
    try:
        raw = json.loads(SETTINGS_FILE.read_text())
        if isinstance(raw, dict):
            for section, keys in WRITABLE.items():
                sec = raw.get(section)
                if isinstance(sec, dict):
                    for k, typ in keys.items():
                        if k in sec and _type_ok(sec[k], typ):
                            st[section][k] = _coerce(sec[k], typ)
    except Exception:
        pass
    return st


def save(patch: dict) -> dict:
    """Apply a whitelisted partial patch, persist, return the full state."""
    cur = load()
    if isinstance(patch, dict):
        for section, keys in WRITABLE.items():
            sec = patch.get(section)
            if not isinstance(sec, dict):
                continue
            for k, typ in keys.items():
                if k in sec and _type_ok(sec[k], typ):
                    cur[section][k] = _coerce(sec[k], typ)
    SETTINGS_FILE.write_text(json.dumps(cur, indent=2))
    return cur


def public_view() -> dict:
    """Settings safe to expose via the API: the token is never echoed back —
    only whether one is set and its last-4 mask."""
    st = load()
    tok = st["telegram"]["bot_token"] or config.TELEGRAM_BOT_TOKEN
    st["telegram"]["bot_token"] = ""  # write-only via the API
    st["telegram"]["token_set"] = bool(tok)
    st["telegram"]["token_mask"] = ("…" + tok[-4:]) if len(tok) > 4 else ""
    return st


# ---------------------------------------------------------------- resolution helpers
# (settings.json override -> .env; call these instead of touching config directly)

def tg_enabled() -> bool:
    return load()["telegram"]["enabled"]


def tg_token() -> str:
    return load()["telegram"]["bot_token"] or config.TELEGRAM_BOT_TOKEN


def tg_default_chat() -> str:
    return load()["telegram"]["default_chat_id"] or config.TELEGRAM_CHAT_ID


def tg_dm_chat() -> str:
    return load()["telegram"]["dm_chat_id"] or config.TELEGRAM_DM_CHAT_ID


def default_horizon() -> str:
    return load()["predict"]["default_horizon"] or "close"