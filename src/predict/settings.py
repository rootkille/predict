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
import os

from . import atomicio, config

# Imported at module scope, not inside _defaults(): the signal bot's thresholds
# belong in DEFAULTS itself, and a DEFAULTS that only reaches them at load time
# would make `settings.load() == settings.DEFAULTS` false on a fresh install —
# which is the one thing that invariant is there to catch. signalbot.config
# imports nothing from this package, so there is no cycle.
from .signalbot import config as signalbot_config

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
        # Account size for position-sizing and risk warnings. The ticket prints
        # the affordable contract count and the max-loss as a percent of the
        # account. Overridable from the Settings page without a restart; the
        # default comes from .env ACCOUNT_SIZE, re-read on every load() — see
        # _defaults(), because a literal here would freeze it at import.
        "account_size": config.ACCOUNT_SIZE,
        # One direction rule for the whole app (validate.resolve_direction).
        # Cautious starting values, not fitted ones.
        "direction_up_min": 0.55,
        "direction_down_max": 0.45,
        # A trade is never shown on a price older than this.
        "price_max_age_sec": 60.0,
    },
    "server": {
        # Shared secret for the HTTP API. Empty (the default) means no auth:
        # anything that can reach the port can reset calibration, rewrite
        # settings and spend a model call. Set it in .env as PREDICT_TOKEN, or
        # here from the UI, and every non-loopback /api/ request must present
        # it. The UI remembers it in localStorage and sends X-Predict-Token.
        "api_token": "",
    },
    "options": {
        "enabled": True,        # CALL/PUT/SKIP verdicts + paper loop
        "call_min_prob": 0.60,  # P(up) >= this -> CALL candidate
        "put_max_prob": 0.40,   # P(up) <= this -> PUT candidate
        "flip_margin": 0.10,    # extra prob needed to REVERSE an open position
        "min_move_pct": 0.15,   # horizon sigma must clear this to trade
        "max_vix1d": 30.0,      # buy veto above this 1-day IV
        "cost_pct": 20.0,       # round-trip friction allowance, % of premium
        # YOUR broker's round-trip commission, in CENTS per contract. The old
        # cost model guessed friction as a flat % of premium, which is wrong
        # in both directions; the trade ticket now MEASURES the spread off the
        # live chain, so commission is the one part it cannot know. Set 0 if
        # you pay none — at a $1.65 premium, $1.30 of commission is most of
        # the money at risk, and guessing it wrong hides real trades.
        "commission_rt_x100": 130.0,
        # Release the IV-crush gate when the news digest has classified the
        # burst as low_information (columns, op-eds, gift guides). It fired on
        # 21 of 25 stored analyses, so with it hard-blocking the tool could
        # not trade at all. An `informational` burst, or one the digest never
        # classified, still blocks either way.
        "burst_release_low_information": True,
    },
    # Alpaca PAPER broker — the empirical check on the simulated paper loop.
    # Both switches default off, and they are switched separately on purpose:
    # `enabled` admits READ-ONLY calls (account, contract lookup, positions);
    # `place_orders` is a second, independent gate on anything that submits.
    # The API keys are NOT here — they live in .env and never in a file that
    # the Settings page can read back. The host is a module constant in
    # broker.py with no override, so no setting can point this at the live
    # endpoint; a stray live key must not be able to place a real order.
    "broker": {
        "enabled": False,
        "place_orders": False,
    },
    # The signal bot. Its ~25 thresholds are NOT retyped here —
    # signalbot.config.DEFAULTS is the single copy of them and is spliced in
    # below, so there is one place to change a threshold and no way for the
    # two lists to drift. Two lists is exactly the failure the spec's "keep
    # every one of them in config" is guarding against.
    #
    # Only these two are written here, because only these two are decisions
    # about the deployment rather than about the market.
    "signalbot": {"enabled": False, "notify": False,
                  **signalbot_config.DEFAULTS},
}

# Whitelist the PATCH endpoint accepts: {section: {key: python type}}.
# Unknown sections/keys are ignored; wrong types are ignored per-key.
# float accepts ints too (JSON sends 1 for 1.0) and coerces on store.
WRITABLE = {
    "telegram": {"enabled": bool, "bot_token": str,
                 "default_chat_id": str, "dm_chat_id": str},
    "predict": {"default_horizon": str, "account_size": float,
                "direction_up_min": float, "direction_down_max": float,
                "price_max_age_sec": float},
    "server": {"api_token": str},
    "options": {"enabled": bool, "call_min_prob": float, "put_max_prob": float,
                "flip_margin": float,
                "min_move_pct": float, "max_vix1d": float, "cost_pct": float,
                "commission_rt_x100": float,
                "burst_release_low_information": bool},
    # No keys here — only the two switches. An endpoint that accepted a secret
    # would be an endpoint that stores and echoes one.
    "broker": {"enabled": bool, "place_orders": bool},
    # Spec §3: "The thresholds below are untested starting points. Keep every
    # one of them in config." They live in signalbot.config.DEFAULTS; this
    # section is how one of them gets changed without editing a .py file, and
    # the types here are what signalbot.config.build() then validates.
    #
    # The manual levels are absent on purpose. They default to null and
    # _type_ok has no type for null, so a value written through the API would
    # be dropped rather than stored — better to leave them out than to accept
    # a write that silently does nothing.
    "signalbot": {
        "enabled": bool,     # off by default: a live timetable is the
                             # operator's decision, not a deploy side effect
        "notify": bool,      # off means build, log and show every message and
                             # send none — the dry run a new engine earns
        "mode": str,
        "level_mode": str,
        "timezone": str,
        "expiry": str,
        "entry_start": str,
        "entry_end": str,
        "hard_exit": str,
        "opening_start": str,
        "plan_at": str,
        "summary_at": str,
        "confirm_candles": float,
        "contracts": float,
        "max_trades_per_day": float,
        "opening_range_minutes": float,
        "update_every_min": float,
        "warn_cooldown_min": float,
        "quote_max_age_sec": float,
        "max_chase_points": float,
        "max_spread_usd": float,
        "max_cost_usd": float,
        "stop_pct": float,
        "target_pct": float,
    },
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


def _merge(st: dict, raw) -> dict:
    """Overlay the whitelisted, type-checked keys of `raw` onto `st`."""
    if isinstance(raw, dict):
        for section, keys in WRITABLE.items():
            sec = raw.get(section)
            if isinstance(sec, dict):
                for k, typ in keys.items():
                    if k in sec and _type_ok(sec[k], typ):
                        st[section][k] = _coerce(sec[k], typ)
    return st


def _apply_patch(cur: dict, patch) -> dict:
    if isinstance(patch, dict):
        for section, keys in WRITABLE.items():
            sec = patch.get(section)
            if not isinstance(sec, dict):
                continue
            for k, typ in keys.items():
                if k in sec and _type_ok(sec[k], typ):
                    cur[section][k] = _coerce(sec[k], typ)
    return cur


def _defaults() -> dict:
    """A fresh copy of the defaults, with the live values resolved.

    `account_size` defaults to config.ACCOUNT_SIZE (from .env). A module-level
    literal would capture it once at import, so a later change to it would never
    reach the ticket and the .env path would be untestable. Callers still merge
    the file on top, so a saved value wins over the default."""
    st = copy.deepcopy(DEFAULTS)
    st["predict"]["account_size"] = config.ACCOUNT_SIZE
    return st


def load() -> dict:
    """Current settings (defaults merged with the file). Never raises.

    Reads need no lock: writes are atomic renames, so a reader sees either
    the whole old file or the whole new one. A file that will not parse is
    quarantined rather than quietly ignored — otherwise the app runs on
    defaults forever while the file still looks present and correct."""
    raw = atomicio.read_json_or_default(SETTINGS_FILE, {})
    return _merge(_defaults(), raw)


def save(patch: dict) -> dict:
    """Apply a whitelisted partial patch, persist, return the full state.

    One locked read-modify-write: two concurrent PATCH requests used to each
    write the full file from their own older read, so the second silently
    dropped the first's change."""

    def _apply(raw) -> dict:
        return _apply_patch(_merge(_defaults(), raw), patch)

    return atomicio.update_json(SETTINGS_FILE, _apply, {})


def public_view() -> dict:
    """Settings safe to expose via the API: the token is never echoed back —
    only whether one is set and its last-4 mask."""
    st = load()
    tok = st["telegram"]["bot_token"] or config.TELEGRAM_BOT_TOKEN
    st["telegram"]["bot_token"] = ""  # write-only via the API
    st["telegram"]["token_set"] = bool(tok)
    st["telegram"]["locked_off"] = tg_locked_off()
    st["telegram"]["active"] = tg_enabled()
    st["telegram"]["token_mask"] = ("…" + tok[-4:]) if len(tok) > 4 else ""
    # Same treatment for the API token: an endpoint that handed it back would
    # hand the key to whoever asked, which is the one thing it is guarding.
    at = api_token()
    st["server"]["api_token"] = ""
    st["server"]["api_token_set"] = bool(at)
    st["server"]["api_token_mask"] = ("…" + at[-4:]) if len(at) > 4 else ""
    # Broker wiring, so the Settings page can say whether the keys are loaded
    # and which switches are armed. status() carries a last-4 of the key id and
    # nothing else — the secret never reaches this payload.
    try:
        from . import broker as broker_mod
        st["broker"] = broker_mod.status()
    except Exception:
        st["broker"] = {"credentials": False, "key_mask": "", "enabled": False,
                        "place_orders": False, "armed": False,
                        "paper_only": True, "base": ""}
    return st


# ---------------------------------------------------------------- resolution helpers
# (settings.json override -> .env; call these instead of touching config directly)

_OFF = ("0", "false", "no", "off")


def tg_locked_off() -> bool:
    """TELEGRAM_ENABLED=false in the environment turns Telegram off for this
    MACHINE and beats settings.json, so a settings file copied from another
    host, or a click in the UI, cannot start calls to a blocked service."""
    return os.environ.get("TELEGRAM_ENABLED", "").strip().lower() in _OFF


def tg_enabled() -> bool:
    return not tg_locked_off() and load()["telegram"]["enabled"]


def tg_token() -> str:
    return load()["telegram"]["bot_token"] or config.TELEGRAM_BOT_TOKEN


def tg_default_chat() -> str:
    return load()["telegram"]["default_chat_id"] or config.TELEGRAM_CHAT_ID


def tg_dm_chat() -> str:
    return load()["telegram"]["dm_chat_id"] or config.TELEGRAM_DM_CHAT_ID


def default_horizon() -> str:
    return load()["predict"]["default_horizon"] or "close"


def signalbot() -> dict:
    """The signal bot's switches and thresholds, type-checked with the defaults
    merged over the file."""
    return load()["signalbot"]


def api_token() -> str:
    """The shared secret for the HTTP API, or "" for no auth.

    settings.json wins over PREDICT_TOKEN so the token can be rotated from the
    UI without a restart, but .env still supplies the boot-time default."""
    return load()["server"]["api_token"] or os.environ.get("PREDICT_TOKEN", "").strip()