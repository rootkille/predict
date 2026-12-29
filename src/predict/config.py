"""Configuration for the predict tool."""
import os
import pathlib

# --- load .env from the project root (token stays out of code/shell history) ---
_ROOT = pathlib.Path(__file__).resolve().parents[2]
_ENV_FILE = _ROOT / ".env"
if _ENV_FILE.exists():
    for _line in _ENV_FILE.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _, _v = _line.partition("=")
            os.environ.setdefault(_k.strip(), _v.strip())

# --- Telegram push (optional; silently disabled if not configured) ---
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")      # channel
TELEGRAM_DM_CHAT_ID = os.environ.get("TELEGRAM_DM_CHAT_ID", "")  # personal alerts

# --- Alpaca PAPER broker (optional; disabled if not configured) ---
# Credentials from .env; the host is a module constant in broker.py and
# cannot be overridden — a stray live key must not reach the live endpoint.
ALPACA_KEY_ID = os.environ.get("ALPACA_KEY_ID", "")
ALPACA_SECRET_KEY = os.environ.get("ALPACA_SECRET_KEY", "")

# --- Account size (for position-sizing and risk warnings) ---
# The ticket sizes the trade against this: how many contracts it is affordable,
# and the worst case restated as a percent of the account. Default 200;
# override in .env as ACCOUNT_SIZE=500 or from the Settings page. It is the
# trader's stated ceiling, NOT a broker balance — nothing here queries Alpaca.
ACCOUNT_SIZE = float(os.environ.get("ACCOUNT_SIZE", "200.0"))

# --- oMLX local LLM ---
OMLX_BASE_URL = os.environ.get("OMLX_BASE_URL", "http://localhost:18000/v1")
OMLX_API_KEY = os.environ.get("OMLX_API_KEY", "omlx")
OMLX_MODEL = os.environ.get("OMLX_MODEL", "")  # empty = auto-detect from /v1/models
# "false" asks the server to skip the model's thinking phase. Some reasoning
# models spend the whole token budget thinking and never answer. Empty = the
# model's own default.
OMLX_THINKING = os.environ.get("OMLX_THINKING", "").strip().lower()
OMLX_TIMEOUT = int(os.environ.get("OMLX_TIMEOUT", "600"))

# Audit mode: force greedy decoding (temperature 0) + a fixed seed so an
# analysis is reproducible from its stored provenance. Off by default — live
# reads sample at temperature and let the stability chain filter the noise.
AUDIT_MODE = os.environ.get("PREDICT_AUDIT_MODE", "").lower() in ("1", "true", "yes", "on")
AUDIT_SEED = int(os.environ.get("PREDICT_AUDIT_SEED", "20261224"))

# --- Volatility proxies fetched alongside any symbol ---
VOL_SYMBOLS = ["^VIX", "^VIX1D", "^VVIX", "^TNX"]

# --- Known index symbols -> human name for news queries ---
INDEX_NAMES = {
    "^XSP": "S&P 500",
    "^GSPC": "S&P 500",
    "SPX": "S&P 500",
    "^DJI": "Dow Jones",
    "^IXIC": "Nasdaq",
    "^VIX": "VIX volatility",
    "^RUT": "Russell 2000",
    "^N225": "Nikkei",
    "^SX5E": "Euro Stoxx",
}

# Trading session (US) in New York time
MARKET_OPEN_MIN = 9 * 60 + 30    # 09:30
MARKET_CLOSE_MIN = 16 * 60       # 16:00
TRADING_MINUTES_PER_DAY = MARKET_CLOSE_MIN - MARKET_OPEN_MIN  # 390

# --- market calendar (US equities, NYSE) ---
# Source: nyse.com/markets/hours-calendars, "All NYSE markets observe U.S.
# holidays as listed below for 2026, 2027, and 2028."
#
# These were wrong before, and wrongly in the expensive direction: 2026-07-03
# and 2026-11-26 were listed as HALF days when both are full closures, and
# every other 2026 holiday was missing. A full closure read as a live session
# with a 13:00 bell means the scheduler analyzed a day with no tape at all.
#
# Early-close (13:00 ET) sessions. Unknown dates fall back to the regular
# Mon-Fri 09:30-16:00 session; extend these sets as the calendar is known.
HALF_DAYS = {
    "2026-11-27",  # day after Thanksgiving
    "2026-12-24",  # Christmas Eve
    "2027-11-26",  # day after Thanksgiving
    # 2027-12-24 is NOT here: it is the observed Christmas holiday itself
}
# Full closure days (NYSE schedule).
MARKET_HOLIDAYS = {
    # 2026
    "2026-01-01",  # New Year's Day
    "2026-01-19",  # MLK Day
    "2026-02-16",  # Washington's Birthday
    "2026-04-03",  # Good Friday
    "2026-05-25",  # Memorial Day
    "2026-06-19",  # Juneteenth
    "2026-07-03",  # Independence Day (observed; Jul 4 is a Saturday)
    "2026-09-07",  # Labor Day
    "2026-11-26",  # Thanksgiving
    "2026-12-25",  # Christmas
    # 2027
    "2027-01-01",  # New Year's Day
    "2027-01-18",  # MLK Day
    "2027-02-15",  # Presidents' Day
    "2027-03-26",  # Good Friday
    "2027-05-31",  # Memorial Day
    "2027-06-18",  # Juneteenth (observed; Jun 19 is a Saturday)
    "2027-07-05",  # Independence Day (observed; Jul 4 is a Sunday)
    "2027-09-06",  # Labor Day
    "2027-11-25",  # Thanksgiving
    "2027-12-24",  # Christmas (observed; Dec 25 is a Saturday)
}

# Last year this calendar actually covers. Past it, every weekday looks like a
# normal trading day — silently wrong, and loudly wrong on the holidays.
CALENDAR_THROUGH = "2027-12-31"


def session_close_min(d) -> int:
    """Close time as minutes-from-midnight for date `d` (13:00 on half days)."""
    return 13 * 60 if d.isoformat() in HALF_DAYS else 16 * 60


def is_trading_day(d) -> bool:
    return d.weekday() < 5 and d.isoformat() not in MARKET_HOLIDAYS


# How long either side of the tape the live loop stays awake. Pre-open so a
# fill logged before the bell is still polled; post-close so settlement and the
# exit watch can grade the day. Both were hardcoded 9:25–16:30 in three places,
# none of which knew about half days — on a 13:00 bell the loop slept through
# the only window in which the day's fills could be settled.
PRE_OPEN_MARGIN_MIN = 5
POST_CLOSE_MARGIN_MIN = 30


def session_window_min(d):
    """(start, end) minutes-from-midnight the live loop should be awake.

    None when `d` is not a trading day at all, so a caller can `continue`
    without reimplementing the holiday list."""
    if not is_trading_day(d):
        return None
    cm = session_close_min(d)
    return (MARKET_OPEN_MIN - PRE_OPEN_MARGIN_MIN, cm + POST_CLOSE_MARGIN_MIN)


def calendar_is_stale(d) -> bool:
    """True once `d` is past the last year this calendar covers.

    Callers surface this rather than letting an unknown December look like an
    ordinary trading day."""
    return d.isoformat() > CALENDAR_THROUGH


TRADING_DAYS_PER_YEAR = 252

# Where predictions are stored for later verification
DATA_DIR = _ROOT / "predictions"
DATA_DIR.mkdir(exist_ok=True)
