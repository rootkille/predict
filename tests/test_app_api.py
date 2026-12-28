"""App API surface — the pieces the UI trusts blindly:

- /api/live must expose the BRIDGED price for symbols whose native feed
  Yahoo doesn't stream (the header used to show a 15-min-stale print as
  "the price" while the analysis anchored elsewhere, and even mislabeled
  the stale print "bridged est")
- /api/tracking must grade the record the hero shows — several records can
  share one target (a manual re-run of a clamped close), and matching on
  target alone displayed the wrong grade
- the market-state fallback must know the session calendar (half-days,
  holidays), not a fixed 9:30-16:00 rule
"""
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from predict import app as app_mod, config

ET = ZoneInfo("America/New_York")


# ---------------------------------------------------------- market state

def test_infer_market_state_knows_half_days_and_holidays():
    assert app_mod._infer_market_state(
        datetime(2026, 12, 24, 13, 5, tzinfo=ET)) == "CLOSED"   # half-day bell
    assert app_mod._infer_market_state(
        datetime(2026, 12, 25, 10, 0, tzinfo=ET)) == "CLOSED"   # Christmas
    assert app_mod._infer_market_state(
        datetime(2026, 12, 28, 10, 0, tzinfo=ET)) == "REGULAR"
    assert app_mod._infer_market_state(
        datetime(2026, 12, 28, 8, 0, tzinfo=ET)) == "PRE"


# ------------------------------------------------------------- /api/live

def test_api_live_exposes_bridged_price_for_stale_feeds(monkeypatch):
    from predict import data as data_mod, quality, session as session_mod
    monkeypatch.setattr(data_mod, "fetch_quote", lambda s: {
        "last_price": 743.01, "previous_close": 737.81, "day_high": 743.66,
        "day_low": 739.39, "market_state": None})
    monkeypatch.setattr(quality, "minute_bars", lambda s, period="1d": None)
    monkeypatch.setattr(
        quality, "bridged_price",
        lambda s, target=None: (742.48, "bridged via SPY (ratio 1.00431 @ 12:36)"))
    monkeypatch.setattr(session_mod, "market_status",
                        lambda now=None: {"state": "open", "label": "OPEN",
                                          "detail": ""})
    out = app_mod.api_live("^XSP")
    assert out["bridged_price"] == 742.48
    assert "SPY" in out["bridge_note"]
    assert out["price"] == 743.01  # native kept for honesty; the UI picks


def test_api_live_omits_bridge_when_symbol_has_none(monkeypatch):
    from predict import data as data_mod, quality
    monkeypatch.setattr(data_mod, "fetch_quote", lambda s: {
        "last_price": 100.0, "previous_close": 99.0, "market_state": "REGULAR"})
    monkeypatch.setattr(quality, "minute_bars", lambda s, period="1d": None)
    monkeypatch.setattr(quality, "bridged_price", lambda s, target=None: (None, None))
    out = app_mod.api_live("SPY")
    assert "bridged_price" not in out
    assert "bridge_note" not in out


# ---------------------------------------------------------- /api/tracking

REC = {
    "symbol": "^XSP",
    "created_at": "2026-12-24T12:48:29",
    "horizon": {"target_et": "2026-12-24T13:00:00-05:00",
                "label": "today's close (13:00 ET)"},
    "snapshot_at_analysis": {"spot": 742.16, "previous_close": 737.81,
                             "sigma_pct": 0.123},
    "prediction": {"point_prediction": 742.81, "direction": "up",
                   "prob_up": 0.402},
}


def _write_rec(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    (tmp_path / "^XSP_20261224_124829.json").write_text(json.dumps(REC))


def test_tracking_prefers_exact_record_match_over_shared_target(tmp_path, monkeypatch):
    from predict import analyze as analyze_mod
    _write_rec(tmp_path, monkeypatch)
    entries = [
        {"symbol": "^XSP", "target_et": REC["horizon"]["target_et"],
         "created_at": "2026-12-24T11:20:00", "marker": "stale 11:20 grade"},
        {"symbol": "^XSP", "target_et": REC["horizon"]["target_et"],
         "created_at": "2026-12-24T12:48:29", "marker": "hero grade"},
    ]
    monkeypatch.setattr(analyze_mod.scoring, "load_scorecard", lambda: entries)
    out = app_mod.api_tracking("^XSP")
    assert out["score"]["marker"] == "hero grade"


def test_tracking_falls_back_to_legacy_entry_without_created_at(tmp_path, monkeypatch):
    from predict import analyze as analyze_mod
    _write_rec(tmp_path, monkeypatch)
    entries = [{"symbol": "^XSP", "target_et": REC["horizon"]["target_et"],
                "marker": "legacy"}]
    monkeypatch.setattr(analyze_mod.scoring, "load_scorecard", lambda: entries)
    out = app_mod.api_tracking("^XSP")
    assert out["score"]["marker"] == "legacy"


def test_tracking_exposes_sigma_and_horizon_minutes(tmp_path, monkeypatch):
    from predict import analyze as analyze_mod
    _write_rec(tmp_path, monkeypatch)
    monkeypatch.setattr(analyze_mod.scoring, "load_scorecard", lambda: [])
    out = app_mod.api_tracking("^XSP")
    assert out["sigma_pct"] == 0.123
    # 12:48:29 -> 13:00:00 ET = 11.52 min
    assert out["horizon_minutes"] == pytest.approx(11.5, abs=0.1)


# ------------------------------------------------- the open bet on the tracker

def test_tracking_carries_the_open_position_and_its_exit_levels(
        tmp_path, monkeypatch):
    """The countdown on the tracking card runs to grading, which is NOT the
    exit deadline. A trader watching that card needs the levels the position
    actually exits at, and they are already stored on it — no network call."""
    from predict import analyze as analyze_mod, options
    _write_rec(tmp_path, monkeypatch)
    monkeypatch.setattr(analyze_mod.scoring, "load_scorecard", lambda: [])
    p = tmp_path / "paper_positions.json"
    # api_tracking takes no `now`, so _open_position compares against the real
    # clock; a target past it would be settled-and-gone and the assertion
    # would fail for a reason that has nothing to do with this test.
    p.write_text(json.dumps({"positions": [{
        "symbol": "^XSP", "side": "put", "strike": 740.0, "premium": 4.80,
        "target_et": "2099-01-02T16:00:00", "created_at": "2026-12-23T12:48:29",
        "opened_at": "2026-12-23T12:50:00", "exit_target": 743.70,
        "exit_stop": 736.30, "sigma_pct": 0.5, "status": "open"}]}))
    monkeypatch.setattr(options, "PAPER_FILE", p)

    out = app_mod.api_tracking("^XSP")
    assert out["position"]["side"] == "put"
    assert out["position"]["exit_target"] == 743.70
    assert out["position"]["exit_stop"] == 736.30


def test_tracking_without_a_position_says_none_rather_than_failing(
        tmp_path, monkeypatch):
    from predict import analyze as analyze_mod, options
    _write_rec(tmp_path, monkeypatch)
    monkeypatch.setattr(analyze_mod.scoring, "load_scorecard", lambda: [])
    monkeypatch.setattr(options, "PAPER_FILE", tmp_path / "absent.json")
    assert app_mod.api_tracking("^XSP")["position"] is None


def test_no_helper_is_registered_as_a_route():
    """A private function sitting under an @app.get decorator is an endpoint
    FastAPI will demand query parameters for — the route stops working and the
    breakage is a 422 on a page that used to load.

    This happened: a helper was inserted between @app.get("/api/broker") and
    its function, so /api/broker became that helper and returned
    {"detail":[{"loc":["query","job"],"msg":"Field required"}]}. Every caller
    of the helper still passed its own tests, because none of them went through
    the route.

    Read from the AST rather than the source text so the check survives
    reformatting, and asserted over the whole module so the next orphaned
    helper is caught the same way."""
    import ast
    from predict import app as app_mod

    ROUTE_DECORATORS = {"get", "post", "put", "delete", "patch", "head",
                        "options", "websocket"}
    handlers = []
    for node in ast.walk(ast.parse(open(app_mod.__file__).read())):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            # @app.get("/path") and friends — but not @app.middleware("http"),
            # which is a wrapper and is meant to be a private function
            if (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute)
                    and isinstance(dec.func.value, ast.Name)
                    and dec.func.value.id == "app"
                    and dec.func.attr in ROUTE_DECORATORS):
                handlers.append(node.name)

    assert handlers, "no routes found — the parser or the decorator shape changed"
    private = [n for n in handlers if n.startswith("_")]
    assert not private, f"private helpers registered as routes: {private}"


def test_every_writable_section_reaches_the_patch_model(tmp_path, monkeypatch):
    """settings.WRITABLE is the whitelist. The PATCH model used to be a second
    copy of it, and the copies drifted: `server` and `broker` were in WRITABLE
    but not in the model, so PATCH /api/settings answered 200 and threw the
    change away. The Settings page showed an API-token field and two Alpaca
    switches that did nothing — and the token one is the dangerous direction,
    because a trader who set it would believe the API was locked when it was
    not.

    Driven through the real endpoint rather than the model, so what is asserted
    is that a posted change lands on disk."""
    from predict import app as app_mod, settings

    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    settings.save({})                      # seed the file from the defaults

    for section, keys in settings.WRITABLE.items():
        key = next(iter(keys))             # one representative key per section
        payload = {section: {key: _probe_value(keys[key])}}
        resp = app_mod.api_settings_patch(app_mod.SettingsPatch(**payload))
        landed = settings.load()[section][key]
        assert landed == _probe_value(keys[key]), (
            f"{section}.{key} was posted and silently dropped — the PATCH model "
            f"does not accept {section!r} (got {landed!r})")


def _probe_value(typ):
    """A value of the right type that is visibly different from the default."""
    if typ is bool:
        return True
    if typ is float:
        return 1234.5
    if typ is int:
        return 4321
    if typ is str:
        return "probe"
    return object()
