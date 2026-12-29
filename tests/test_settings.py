"""Settings-page backend tests: the settings store (whitelist + merge),
token masking (never echoed by the API), the Telegram kill switch,
watchlist partial edits, and controller reset."""
import json

import pytest

from predict import adaptive, settings, telegram, watchlist


@pytest.fixture
def settings_file(tmp_path, monkeypatch):
    p = tmp_path / "settings.json"
    monkeypatch.setattr(settings, "SETTINGS_FILE", p)
    return p


# ---------------------------------------------------------------- store

def test_defaults_without_file(settings_file):
    assert settings.load() == settings.DEFAULTS
    assert settings.tg_enabled() is True
    assert settings.default_horizon() == "close"


def test_patch_merges_and_ignores_junk(settings_file):
    settings.save({"telegram": {"default_chat_id": "-100"},
                   "predict": {"default_horizon": "30m"}})
    st = settings.load()
    assert st["telegram"]["default_chat_id"] == "-100"
    assert st["predict"]["default_horizon"] == "30m"
    # unknown sections/keys and wrong types are ignored
    settings.save({"telegram": {"evil": 1, "enabled": "yes"}, "nope": {"x": 2}})
    st = settings.load()
    assert "evil" not in st["telegram"] and st["telegram"]["enabled"] is True
    # a partial patch never wipes other keys
    settings.save({"predict": {"default_horizon": "1h"}})
    assert settings.load()["telegram"]["default_chat_id"] == "-100"


def test_token_never_leaks_through_api_view(settings_file, monkeypatch):
    monkeypatch.setattr(settings.config, "TELEGRAM_BOT_TOKEN", "123:ENVENV")
    settings.save({"telegram": {"bot_token": "secret-token-value"}})
    view = settings.public_view()
    assert view["telegram"]["bot_token"] == ""
    assert view["telegram"]["token_set"] is True
    assert view["telegram"]["token_mask"] == "…alue"
    assert "secret-token-value" not in json.dumps(view)
    # …but resolution still uses the override
    assert settings.tg_token() == "secret-token-value"


def test_empty_override_falls_back_to_env(settings_file, monkeypatch):
    monkeypatch.setattr(settings.config, "TELEGRAM_CHAT_ID", "-555")
    settings.save({"telegram": {"default_chat_id": "-100"}})
    assert settings.tg_default_chat() == "-100"
    settings.save({"telegram": {"default_chat_id": ""}})
    assert settings.tg_default_chat() == "-555"


# ---------------------------------------------------------------- telegram kill switch

def test_telegram_disabled_blocks_all_sends(settings_file, monkeypatch):
    calls = []
    monkeypatch.setattr(telegram, "_post", lambda m, p: calls.append(m))
    settings.save({"telegram": {"enabled": False, "default_chat_id": "-1"}})
    assert telegram.send("hello") is False
    assert calls == []                       # nothing hit the network
    settings.save({"telegram": {"enabled": True}})
    telegram.send("hello")
    assert calls == ["sendMessage"]


# ---------------------------------------------------------------- watchlist edits

@pytest.fixture
def wl_file(tmp_path, monkeypatch):
    p = tmp_path / "watchlist.json"
    monkeypatch.setattr(watchlist, "WATCHLIST_FILE", p)
    return p


def test_watchlist_update_is_partial(wl_file):
    watchlist.add("^XSP")
    items = watchlist.update("^XSP", horizon="1h", telegram_chat_id="-99",
                             enabled=False)
    it = items[0]
    assert (it["horizon"], it["telegram_chat_id"], it["enabled"]) == ("1h", "-99", False)
    # None fields stay untouched
    items = watchlist.update("^XSP", horizon="45m")
    assert items[0]["horizon"] == "45m" and items[0]["enabled"] is False
    assert items[0]["telegram_chat_id"] == "-99"


def test_chat_for_symbol_then_settings_then_env(wl_file, settings_file, monkeypatch):
    monkeypatch.setattr(settings.config, "TELEGRAM_CHAT_ID", "-555")
    watchlist.add("SPY", telegram_chat_id="-100")
    assert watchlist.chat_for("SPY") == "-100"      # per-symbol override wins
    assert watchlist.chat_for("^XSP") == "-555"     # else .env default
    settings.save({"telegram": {"default_chat_id": "-777"}})
    assert watchlist.chat_for("^XSP") == "-777"     # settings overrides .env


# ---------------------------------------------------------------- controller reset

def test_reset_wipes_learned_state(tmp_path, monkeypatch):
    monkeypatch.setattr(adaptive, "STATE", tmp_path / "adaptive_state.json")
    for _ in range(2):
        adaptive.update({"symbol": "^XSP", "in_85": False, "residual_pct": 0.8})
    assert adaptive.load_state("^XSP")["band_scale"] > 1.0
    s = adaptive.reset("^XSP")
    assert s["n_updates"] == 0
    assert adaptive.get_band_scale("^XSP") == pytest.approx(1.0)
    assert s["recent_updates"][0]["param"] == "reset"
    assert "^XSP" in adaptive.all_summaries()


# ---------------------------------------------------------------- chat naming

def test_notify_prediction_sends_and_writes_back(tmp_path, monkeypatch):
    """Regression: _send_ret arity mismatch made every 🎯 push raise TypeError
    inside its thread and die silently. Pin the whole path."""
    import time
    from predict import telegram
    # A record that actually carries a prediction: notify_prediction formats
    # one, and a prediction-less record now takes the ⚠ NO PREDICTION branch
    # instead — which would leave this test passing without exercising the
    # 🎯 path it exists to pin.
    fp = tmp_path / "rec.json"
    fp.write_text(json.dumps({
        "symbol": "^XSP",
        "created_at": "2026-12-24T10:00:00",
        "horizon": {"label": "in 30 min",
                    "target_et": "2026-12-24T10:30:00-05:00",
                    "trading_minutes_ahead": 30},
        "snapshot_at_analysis": {"spot": 735.0, "sigma_pct": 0.30},
        "prediction": {"point_prediction": 737.2, "direction": "up",
                       "prob_up": 0.62, "range_85": [732.8, 737.2]},
        "features": {"vol_proxies": {"^VIX1D": 15.0, "^TNX": 4.3}},
    }))
    seen = {}

    def fake_post(method, payload):
        seen["payload"] = payload
        return {"ok": True, "result": {"message_id": 42}}

    monkeypatch.setattr(telegram, "_post", fake_post)
    monkeypatch.setattr(telegram.config, "TELEGRAM_CHAT_ID", "-558")
    telegram.notify_prediction(json.loads(fp.read_text()), str(fp))
    for _ in range(50):  # non-daemon thread finishes fast with a fake post
        if json.loads(fp.read_text()).get("telegram_message_id"):
            break
        time.sleep(0.1)
    r = json.loads(fp.read_text())
    assert r.get("telegram_message_id") == 42
    assert r.get("telegram_chat_id") == "-558"
    assert seen["payload"]["chat_id"] == "-558"
    assert "🎯" in seen["payload"]["text"]


def test_chat_info_resolution_and_cache(tmp_path, monkeypatch):
    from predict import telegram
    monkeypatch.setattr(telegram, "CHAT_CACHE_FILE", tmp_path / "chats.json")
    calls = []

    def fake_post(method, payload):
        calls.append((method, payload.get("chat_id")))
        return {"ok": True, "result": {"title": "Predict Market Calibration",
                                       "type": "supergroup"}}

    monkeypatch.setattr(telegram, "_post", fake_post)
    info = telegram.get_chat_info("-5584058813")
    assert info == {"chat_id": "-5584058813",
                    "title": "Predict Market Calibration", "type": "supergroup"}
    telegram.get_chat_info("-5584058813")  # served from cache — no 2nd call
    assert calls == [("getChat", "-5584058813")]
    # unresolvable id -> None, never raises
    monkeypatch.setattr(telegram, "_post", lambda m, p: None)
    assert telegram.get_chat_info("-1", refresh=True) is None


# ---------------------------------------------------------------- routes

def test_settings_routes_registered():
    from predict.app import app
    paths = {r.path for r in app.routes}
    for p in ("/api/settings", "/api/settings/telegram/test",
              "/api/settings/telegram/chats", "/api/settings/telegram/resolve",
              "/api/settings/calibration/reset", "/api/system",
              "/api/selfhealing/all", "/api/watchlist/{symbol}",
              "/api/options", "/api/options/reset"):
        assert p in paths, p