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