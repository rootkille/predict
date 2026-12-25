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

# --- oMLX local LLM ---
OMLX_BASE_URL = os.environ.get("OMLX_BASE_URL", "http://localhost:18000/v1")
OMLX_API_KEY = os.environ.get("OMLX_API_KEY", "omlx")
OMLX_MODEL = os.environ.get("OMLX_MODEL", "")  # empty = auto-detect from /v1/models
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

# --- market calendar (US equities) ---
# Early-close (13:00 ET) sessions. Unknown dates fall back to the regular
# Mon-Fri 09:30-16:00 session; extend these sets as the calendar is known.
HALF_DAYS = {"2026-07-03", "2026-11-26", "2026-12-24"}
# Full closure days (NYSE schedule).
MARKET_HOLIDAYS = {
    "2026-12-25",  # Christmas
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


def session_close_min(d) -> int:
    """Close time as minutes-from-midnight for date `d` (13:00 on half days)."""
    return 13 * 60 if d.isoformat() in HALF_DAYS else 16 * 60


def is_trading_day(d) -> bool:
    return d.weekday() < 5 and d.isoformat() not in MARKET_HOLIDAYS

TRADING_DAYS_PER_YEAR = 252

# Where predictions are stored for later verification
DATA_DIR = _ROOT / "predictions"
DATA_DIR.mkdir(exist_ok=True)
