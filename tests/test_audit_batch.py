"""Second audit batch — the findings that were each a small wrong answer rather
than a big missing feature.

Each test here reproduces the specific wrong output that was observed, so a
refactor cannot quietly restore it:

- the live loop's hardcoded 9:25–16:30 "weekdays" window slept through holidays
  and stayed awake for hours after a 13:00 half-day bell
- /api/health answered "ok" through a total oMLX outage, because it asked the
  model-name cache rather than the network
- status_line printed "last call 13:-30" on a half-day
- a range_85 band of 1.36σ passed a 1.35σ floor while covering ~82%, not 85%
- /api/history sliced the file list before filtering by symbol, so the
  second-alphabetically symbol could return nothing while records existed
- a symbol from a URL query parameter went straight into a filesystem path
"""
import json
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from predict import app as app_mod, config, llm, scoring, session, validate

ET = ZoneInfo("America/New_York")
HALF_DAY = date(2026, 11, 27)          # day after Thanksgiving: 13:00 bell
HOLIDAY = date(2026, 12, 25)
NORMAL = date(2026, 12, 28)


# ------------------------------------------------------- session window

def test_no_session_window_on_a_holiday():
    assert config.session_window_min(HOLIDAY) is None
    assert config.session_window_min(date(2026, 12, 26)) is None   # Saturday


def test_window_tracks_the_half_day_bell():
    """The old guard was a constant 16:30. On a 13:00 bell it left the loop
    running for three and a half hours past the close and, worse, the same
    constant meant nothing about when the day could actually be settled."""
    lo, hi = config.session_window_min(HALF_DAY)
    assert lo == 9 * 60 + 25
    assert hi == 13 * 60 + 30


def test_window_on_a_normal_day():
    lo, hi = config.session_window_min(NORMAL)
    assert (lo, hi) == (9 * 60 + 25, 16 * 60 + 30)


# ------------------------------------------------------------- records

def test_safe_symbol_cannot_escape_the_directory():
    # ".." survives as literal characters in the name, which is fine — it is
    # only a path component when it stands alone.
    assert scoring.safe_symbol("../settings") == "..SETTINGS"
    assert scoring.safe_symbol("^XSP") == "^XSP"
    assert scoring.safe_symbol("BRK.B") == "BRK.B"
    assert scoring.safe_symbol("*") == ""
    assert scoring.safe_symbol("a/b\\c") == "ABC"


def test_record_path_is_sanitized_and_timestamped(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    p = scoring.record_path("../../etc/passwd", datetime(2026, 12, 28, 9, 30, tzinfo=ET))
    assert p.parent == tmp_path
    assert p.name == "....ETCPASSWD_20261228_093000.json"   # the slashes are gone
    assert p.resolve().is_relative_to(tmp_path.resolve())


@pytest.fixture
def records_dir(tmp_path, monkeypatch):
    """Two symbols whose names sort OPPOSITE to the order their records were
    written — the case that made history come back empty."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    # "SPY" sorts before "^XSP" by codepoint, so a reverse filename sort puts
    # ^XSP first and the limit*3 slice never reaches a single SPY record.
    for i in range(6):
        (tmp_path / f"^XSP_2026122{i}_120000.json").write_text(json.dumps(
            {"symbol": "^XSP", "created_at": f"2026-12-2{i}T12:00:00",
             "prediction": {"prob_up": 0.5}}))
    for i in range(3):
        (tmp_path / f"SPY_2026122{i}_130000.json").write_text(json.dumps(
            {"symbol": "SPY", "created_at": f"2026-12-2{i}T13:00:00",
             "prediction": {"prob_up": 0.6}}))
    (tmp_path / "scorecard.json").write_text("{}")
    return tmp_path


def test_history_for_the_late_sorting_symbol_is_not_starved(records_dir):
    got = scoring.iter_records("SPY")
    assert len(got) == 3
    assert all(r["symbol"] == "SPY" for _c, _f, r in got)


def test_records_come_back_newest_first_by_time_not_by_name(records_dir):
    got = scoring.iter_records()
    stamps = [c for c, _f, _r in got]
    assert stamps == sorted(stamps, reverse=True)
    assert stamps[0].startswith("2026-12-25")      # newest ^XSP, not the newest name


def test_state_files_are_never_offered_as_records(records_dir):
    assert all(not scoring.is_state_file(f.name) for _c, f, _r in scoring.iter_records())


def test_an_unreadable_file_is_skipped_not_raised(records_dir):
    (records_dir / "SPY_broken.json").write_text("{not json")
    assert all(r["symbol"] != "SPY" or r.get("created_at")
               for _c, _f, r in scoring.iter_records("SPY"))


# ---------------------------------------------------------- health probe

def test_probe_model_actually_opens_a_socket(monkeypatch):
    """detect_model() with OMLX_MODEL set returns the configured name without
    touching the network, which is why health could never see an outage."""
    called = []

    class _Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return json.dumps({"data": [{"id": "served-model"}]}).encode()

    def fake_urlopen(req, timeout=None):
        called.append(timeout)
        return _Resp()

    monkeypatch.setattr(llm.config, "OMLX_MODEL", "")
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    assert llm.probe_model(timeout=3) == "served-model"
    assert called == [3]


def test_probe_rejects_a_server_serving_the_wrong_model(monkeypatch):
    class _Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return json.dumps({"data": [{"id": "somebody-elses-model"}]}).encode()

    monkeypatch.setattr(llm.config, "OMLX_MODEL", "the-configured-model")
    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda req, timeout=None: _Resp())
    with pytest.raises(RuntimeError, match="does not serve"):
        llm.probe_model()


def test_health_does_not_hide_behind_the_model_cache(monkeypatch):
    """The endpoint must go to the network even when a model is configured."""
    monkeypatch.setattr(llm.config, "OMLX_MODEL", "configured")
    monkeypatch.setattr(llm, "probe_model",
                        lambda timeout=8: (_ for _ in ()).throw(OSError("connection refused")))
    r = app_mod.health()
    assert r.status_code == 503
    assert "connection refused" in r.body.decode()


def test_health_surfaces_quarantined_files(monkeypatch):
    from predict import atomicio
    monkeypatch.setattr(llm, "probe_model", lambda timeout=8: "m")
    monkeypatch.setattr(atomicio, "corruption_report",
                        lambda: [{"path": "/x/settings.json", "reason": "bad json"}])
    body = app_mod.health()          # degraded-but-serving returns a dict, not a 503
    assert body["status"] == "degraded"
    assert body["corrupted_files"][0]["path"] == "/x/settings.json"


# ------------------------------------------------------------ half day

def test_status_line_never_prints_a_negative_minute():
    """Was "last call 13:-30" — subtraction on the minutes field of a string
    clock, which only works while the minute is 30 or more."""
    slots = [{"start": "09:30", "end": "13:00"}]
    line = session.status_line(datetime(2026, 11, 27, 12, 45, tzinfo=ET), slots)
    assert "-" not in line.split("last call")[1][:8] or ":--" not in line
    assert "13:-30" not in line
    assert "12:30" in line


# ---------------------------------------------------------- band sigma

def test_a_band_narrower_than_85_percent_is_widened():
    """1.36σ clears the old 1.35 floor and covers about 82.7%. The gate now
    uses the actual z for 85%, so the band it ships really is an 85% band."""
    feats = {"horizon_sigma_pct": 1.0, "spot": 100.0}
    pred = {"range_85": [98.64, 101.36]}          # half-width 1.36
    out, flags = validate.validate(dict(pred), feats)
    assert any("widened" in f for f in flags)
    lo, hi = out["range_85"]
    assert (hi - lo) / 2 / 100 * 100 >= validate.Z_85 - 1e-6


def test_a_wide_enough_band_is_left_alone():
    feats = {"horizon_sigma_pct": 1.0, "spot": 100.0}
    pred = {"range_85": [97.0, 103.0]}            # 3.0σ
    out, flags = validate.validate(dict(pred), feats)
    assert out["range_85"] == [97.0, 103.0]
    assert not any("widened" in f for f in flags)


def test_z_85_is_the_real_quantile():
    import math
    # 85% two-sided => 7.5% in each tail => Φ⁻¹(0.925)
    assert abs(validate.Z_85 - 1.4395) < 1e-3
    # Φ(Z_85) must be 0.925 — 7.5% in the upper tail, 85% between the tails.
    assert abs(0.5 * (1 + math.erf(validate.Z_85 / math.sqrt(2))) - 0.925) < 1e-3

# ------------------------------------------------------------ TTL cache

def test_cache_is_bounded_and_evicts():
    """The chain and bars caches were plain dicts keyed by a URL query
    parameter, with no eviction — a slow leak with a stranger choosing keys."""
    from predict.cache import TTLCache, MISSING
    t = TTLCache(1000.0, max_entries=4)
    for i in range(50):
        t.set(f"k{i}", i)
    assert len(t) == 4
    assert t.get("k0") is MISSING          # the oldest is gone
    assert t.get("k49") == 49


def test_cache_remembers_a_none_value():
    """minute_bars caches None for "the feed returned nothing". If a cached
    miss looked like no entry, a dead feed would be re-fetched every 15s from
    a 2-minute board poll — the exact hammering the cache exists to stop."""
    from predict.cache import TTLCache, MISSING
    t = TTLCache(1000.0)
    t.set("dead", None)
    assert t.get("dead") is None
    assert t.get("dead") is not MISSING


def test_cache_ttl_is_read_at_call_time():
    from predict.cache import TTLCache, MISSING
    ttl = [1000.0]
    t = TTLCache(lambda: ttl[0])
    t.set("k", 1)
    assert t.get("k") == 1
    ttl[0] = 0.0
    assert t.get("k") is MISSING


# ------------------------------------------------- scheduler restart safety

def test_a_restarted_scheduler_does_not_replay_the_morning_brief():
    """The last-fired markers lived in a dict that died with the process, so a
    restart at 09:05 ran the 09:00 brief again and pushed it to Telegram a
    second time. The markers are persisted now, and a persisted marker is a
    STRING — comparing it against a date object is always unequal, which is
    how the bug would have come straight back."""
    from predict.app import _fired_key, scheduler_due
    noon = datetime(2026, 12, 28, 9, 5, tzinfo=ET)
    fresh = dict(scheduler_due(noon, {}))
    assert "brief" in fresh
    # what the state file looks like after that fire, read back from JSON
    persisted = {j: _fired_key(k) for j, k in fresh.items()}
    assert persisted["brief"] == "2026-12-28"
    after = dict(scheduler_due(noon, persisted))
    assert "brief" not in after and "digest" not in after


def test_fired_keys_ignore_the_utc_offset():
    """A marker built with isoformat() carries the offset, so one written
    before the clocks change would stop matching after it and re-fire."""
    from datetime import timezone
    from predict.app import _fired_key
    winter = datetime(2026, 1, 20, 9, 0, tzinfo=timezone(timedelta(hours=-5)))
    summer = datetime(2026, 1, 20, 9, 0, tzinfo=timezone(timedelta(hours=-4)))
    assert _fired_key(winter) == _fired_key(summer) == "2026-01-20T09:00:00"


def test_fired_key_accepts_what_the_state_file_holds():
    from predict.app import _fired_key
    from datetime import date
    assert _fired_key("2026-12-28") == "2026-12-28"
    assert _fired_key(date(2026, 12, 28)) == "2026-12-28"
    assert _fired_key(None) is None


# ------------------------------------------------------------ bridge age

def _bars(close, when):
    import pandas as pd
    return pd.DataFrame({"Open": [close], "High": [close], "Low": [close],
                         "Close": [close], "Volume": [1.0]},
                        index=pd.DatetimeIndex([when], tz=ET))


@pytest.fixture
def bridge_env(monkeypatch):
    """A session-shaped "now" so the staleness guard is actually exercised —
    outside a session the guard is deliberately off."""
    from predict import quality
    # Mon 2026-12-28 10:30 ET, inside the session window
    now = datetime(2026, 12, 28, 10, 30, tzinfo=ET)
    monkeypatch.setattr(quality.config, "session_window_min",
                        lambda d: (9 * 60 + 25, 16 * 60 + 30))
    return quality, now


def test_a_dead_proxy_feed_does_not_become_a_live_price(bridge_env, monkeypatch):
    """bridged_price had no staleness guard while realized_vol_pct() two
    functions up refuses a tape older than MAX_LAG_MIN. A dead proxy meant an
    old print returned as "the live bridged price", shown at 34px, with no
    marker, and used to anchor the analysis."""
    quality, now = bridge_env
    monkeypatch.setattr(quality, "minute_bars",
                        lambda s, period="1d", use_cache=True: _bars(
                            738.0, now - timedelta(minutes=quality.BRIDGE_MAX_AGE_MIN + 30)))
    monkeypatch.setattr(quality, "_bridge_ratio", lambda s, b: (1.0, "test"))
    price, method = quality.bridged_price("^XSP", target=now)
    assert price is None and method is None


def test_a_fresh_proxy_still_bridges(bridge_env, monkeypatch):
    quality, now = bridge_env
    monkeypatch.setattr(quality, "minute_bars",
                        lambda s, period="1d", use_cache=True: _bars(738.0, now - timedelta(minutes=2)))
    monkeypatch.setattr(quality, "_bridge_ratio", lambda s, b: (1.003, "test"))
    price, method = quality.bridged_price("^XSP", target=now)
    assert price == pytest.approx(740.21, rel=1e-3)
    assert "test" in method


def test_the_guard_is_off_outside_the_session(bridge_env, monkeypatch):
    """Overnight, on a weekend and on a holiday the last bar of the previous
    session IS the right answer. An unconditional age check would have switched
    bridging off for most of the hours this tool runs."""
    quality, _ = bridge_env
    night = datetime(2026, 12, 28, 23, 0, tzinfo=ET)
    monkeypatch.setattr(quality.config, "session_window_min", lambda d: None)
    monkeypatch.setattr(quality, "minute_bars",
                        lambda s, period="1d", use_cache=True: _bars(
                            738.0, night - timedelta(hours=9)))
    monkeypatch.setattr(quality, "_bridge_ratio", lambda s, b: (1.0, "test"))
    assert quality.bridged_price("^XSP", target=night)[0] == pytest.approx(738.0)


# ------------------------------------------------------------- one clock
#
# The application dates everything in New York: scoring.record_path names
# records with an ET stamp, session.board and autorefresh glob on
# datetime.now(ET), and created_at is stored naive but MEANT as ET wall clock
# — app.py, session.py and scoring.py each `replace(tzinfo=ET)` the naive
# value. The container sets TZ=America/New_York, which is the only reason a
# bare datetime.now() anywhere in this code has never produced a wrong answer.
# Run it on a laptop in another zone and the record's timestamp is off by the
# UTC offset, silently: horizon_minutes wrong by hours, the 30-min slot grid
# matching the wrong slot, the stability chain globbing for yesterday.

# quarantine stamps and lock-file PIDs: nobody parses these for logic, they
# exist so a human can tell when a file was moved aside. Everything else that
# dates something has to be ET.
_NAIVE_NOW_ALLOWED = {"atomicio.py"}


def test_nothing_dates_a_record_with_the_host_clock():
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    offenders = []
    pattern = re.compile(r"datetime\.now\(\s*\)")
    for path in sorted((root / "src" / "predict").glob("*.py")) + \
            sorted((root / "scripts").glob("*.py")):
        if path.name in _NAIVE_NOW_ALLOWED:
            continue
        for n, line in enumerate(path.read_text().splitlines(), 1):
            stripped = line.split("#", 1)[0]      # comments are not calls
            if pattern.search(stripped):
                offenders.append(f"{path.name}:{n}: {line.strip()}")
    assert not offenders, (
        "datetime.now() with no zone writes the HOST's wall clock, and this "
        "application treats every timestamp as New York:\n  "
        + "\n  ".join(offenders))


def test_the_suite_runs_on_the_new_york_clock():
    """conftest pins TZ so the suite exercises the clock the container uses.
    If that ever stops working, every timezone test above is testing
    something else and this says so."""
    import time
    assert time.strftime("%Z") in ("EST", "EDT"), (
        f"the test session is running on {time.strftime('%Z')}, not New York — "
        f"tests/conftest.py's TZ pin is not taking effect")
