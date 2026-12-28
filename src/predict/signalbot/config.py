"""Config — spec §3. Every threshold the spec names lives here.

"The thresholds below are untested starting points. Keep every one of them in
config." So none of these numbers is a literal buried in a rule: a rule reads
them from a Config, and a Config is built from settings.json over the defaults
below. Changing a threshold must not require touching rules.py.

Two additions the spec's own §3 block omits but its other sections require:

  * `expiry` — the bot is titled 0DTE and §5 picks a strike, but nothing in
    the spec says which EXPIRY. "Strike: nearest to the current price" without
    an expiry selects an arbitrary contract months out. Defaulted to same-day.
  * `manual_put_target` / `manual_call_target` — §4 gives manual targets
    (PUT 735.5, CALL 743) and §5's exit ladder reads them, but the §3 block
    lists no keys for them.

Both are reported by `unknown` so a caller can tell what came from config and
what was filled in.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict

# Spec §3 verbatim. America/Toronto and America/New_York share North American
# DST rules, so the two are the same instant all year — but the spec's own
# message templates print "{time} ET", and the market this trades is US. The
# value is kept as written; `tz_label` is what gets printed.
DEFAULTS: dict = {
    "timezone": "America/Toronto",
    "mode": "paper",                 # only allowed value in v1
    "level_mode": "opening_range",   # opening_range | manual
    "manual_put_level": None,
    "manual_call_level": None,
    "manual_put_target": None,
    "manual_call_target": None,
    "entry_start": "10:00",
    "entry_end": "11:30",
    "hard_exit": "14:00",
    "confirm_candles": 2,
    "max_chase_points": 1.0,
    "max_spread_usd": 0.10,
    "max_cost_usd": 150.0,
    "stop_pct": -30.0,
    "target_pct": 40.0,
    "contracts": 1,
    "max_trades_per_day": 1,
    "quote_max_age_sec": 60,
    # --- additions (see module docstring) ---
    "expiry": "same_day",
    "opening_range_minutes": 30,     # 09:30-10:00
    "opening_start": "09:30",
    "plan_at": "10:01",
    "update_every_min": 30,
    "summary_at": "14:05",
    "warn_cooldown_min": 15,
}

MODES = ("paper",)
LEVEL_MODES = ("opening_range", "manual")
_HHMM = re.compile(r"^([01]?\d|2[0-3]):([0-5]\d)$")


class ConfigError(ValueError):
    """A config the bot must not run on. Raised at build time, never per tick:
    a bad time string found at 09:59 costs the whole day."""


@dataclass
class Config:
    values: dict = field(default_factory=lambda: dict(DEFAULTS))
    # Which thresholds are NOT the spec's, so a caller can tell "the trader set
    # this" from "this is what the spec shipped". Filled in by build() by
    # comparing values, not by recording what arrived in `overrides` — see there.
    supplied: list = field(default_factory=list)

    # ---- access -------------------------------------------------------
    def __getitem__(self, k):
        return self.values[k]

    def get(self, k, default=None):
        return self.values.get(k, default)

    def as_dict(self) -> dict:
        return dict(self.values)

    # Convenience, because `cfg["entry_start"]` at every call site is noise
    # and a typo in a key is a KeyError at 10:04 rather than at boot.
    @property
    def timezone(self) -> str: return self.values["timezone"]
    @property
    def mode(self) -> str: return self.values["mode"]
    @property
    def level_mode(self) -> str: return self.values["level_mode"]
    @property
    def entry_start(self) -> str: return self.values["entry_start"]
    @property
    def entry_end(self) -> str: return self.values["entry_end"]
    @property
    def hard_exit(self) -> str: return self.values["hard_exit"]
    @property
    def confirm_candles(self) -> int: return int(self.values["confirm_candles"])
    @property
    def max_chase_points(self) -> float: return float(self.values["max_chase_points"])
    @property
    def max_spread_usd(self) -> float: return float(self.values["max_spread_usd"])
    @property
    def max_cost_usd(self) -> float: return float(self.values["max_cost_usd"])
    @property
    def stop_pct(self) -> float: return float(self.values["stop_pct"])
    @property
    def target_pct(self) -> float: return float(self.values["target_pct"])
    @property
    def contracts(self) -> int: return int(self.values["contracts"])
    @property
    def max_trades_per_day(self) -> int: return int(self.values["max_trades_per_day"])
    @property
    def quote_max_age_sec(self) -> int: return int(self.values["quote_max_age_sec"])
    @property
    def expiry(self) -> str: return self.values["expiry"]

    def manual_level(self, side: str):
        return self.values.get(f"manual_{side.lower()}_level")

    def manual_target(self, side: str):
        return self.values.get(f"manual_{side.lower()}_target")


def _hhmm(value, name: str) -> str:
    if not isinstance(value, str) or not _HHMM.match(value.strip()):
        raise ConfigError(f"{name}={value!r} is not HH:MM")
    h, m = value.strip().split(":")
    return f"{int(h):02d}:{int(m):02d}"


def build(overrides: dict | None = None) -> Config:
    """Merge overrides over the defaults and validate.

    Validation is total and happens once, here: every threshold the spec names
    must be present and the right shape, or the bot refuses to start. A time
    string that only fails to parse at 09:59 costs the day.
    """
    vals = dict(DEFAULTS)
    for k, v in (overrides or {}).items():
        if v is None:
            continue          # an explicit null in settings means "use default"
        vals[k] = v

    if vals["mode"] not in MODES:
        raise ConfigError(
            f"mode={vals['mode']!r}: v1 allows only {MODES}. Placing real "
            f"orders is out of scope for this spec.")
    if vals["level_mode"] not in LEVEL_MODES:
        raise ConfigError(
            f"level_mode={vals['level_mode']!r}: must be one of {LEVEL_MODES}")

    for name in ("entry_start", "entry_end", "hard_exit",
                 "opening_start", "plan_at", "summary_at"):
        vals[name] = _hhmm(vals[name], name)

    # The entry window and the opening range have to line up: the range is
    # what the trigger compares against, so a window that opens before the
    # range closes would trade on a level that is still forming.
    if vals["entry_start"] < vals["opening_start"]:
        raise ConfigError(
            f"entry_start {vals['entry_start']} is before the opening range "
            f"starts at {vals['opening_start']}")
    if not (vals["entry_start"] < vals["entry_end"]):
        raise ConfigError(
            f"entry window {vals['entry_start']}-{vals['entry_end']} is empty")
    if vals["entry_end"] > vals["hard_exit"]:
        raise ConfigError(
            f"entry_end {vals['entry_end']} is after hard_exit "
            f"{vals['hard_exit']}")

    n = int(vals["confirm_candles"])
    if n < 1:
        raise ConfigError(f"confirm_candles={vals['confirm_candles']!r}: "
                          f"at least 1. Spec §10 test 1 needs 2 to mean "
                          f"'one close is not enough'.")
    vals["confirm_candles"] = n

    if int(vals["contracts"]) < 1:
        raise ConfigError(f"contracts={vals['contracts']!r}: at least 1")
    if float(vals["stop_pct"]) >= 0:
        raise ConfigError(f"stop_pct={vals['stop_pct']!r}: must be negative "
                          f"(it is a loss limit on premium)")
    if float(vals["target_pct"]) <= 0:
        raise ConfigError(f"target_pct={vals['target_pct']!r}: must be positive")
    for name in ("max_chase_points", "max_spread_usd", "max_cost_usd",
                 "quote_max_age_sec", "max_trades_per_day"):
        if float(vals[name]) < 0:
            raise ConfigError(f"{name}={vals[name]!r}: cannot be negative")

    # manual mode with no levels is a bot that can never trade and says nothing
    if vals["level_mode"] == "manual":
        missing = [s for s in ("put", "call") if vals.get(f"manual_{s}_level") is None]
        if missing:
            raise ConfigError(
                f"level_mode=manual but no level for {'/'.join(missing)}. "
                f"Set manual_put_level / manual_call_level, or use "
                f"level_mode=opening_range.")

    # Which numbers are NOT the spec's — worked out here, after every value has
    # been normalised, and compared by VALUE rather than by whether the key
    # arrived in `overrides`. settings.save() persists the whole merged state,
    # so every threshold is present in settings.json whether or not anyone ever
    # typed it; an origin-based list would name all twenty-five and tell the
    # operator nothing. "These three are yours" is the question the status page
    # exists to answer, and it is only answerable by comparison.
    supplied = sorted(k for k in vals if k in DEFAULTS and vals[k] != DEFAULTS[k])

    cfg = Config(values=vals)
    cfg.supplied = supplied
    return cfg


# The two switches that decide whether the bot runs at all. They are settings,
# not thresholds: build() validates thresholds, and "should this talk to
# Telegram" is a question about the deployment rather than about the market.
SWITCHES = ("enabled", "notify")


def from_settings(st: dict | None) -> tuple[Config, dict]:
    """(Config, switches) from the app's settings.json section.

    Split in two on purpose. A bad threshold must stop the bot from starting —
    a time string that only fails at 09:59 costs the day — but a bad or missing
    switch must not, because the fallback (off, and silent) is the safe one.
    """
    st = st if isinstance(st, dict) else {}
    switches = {k: bool(st.get(k, False)) for k in SWITCHES}
    thresholds = {k: v for k, v in st.items() if k not in SWITCHES}
    return build(thresholds), switches