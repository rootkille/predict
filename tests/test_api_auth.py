"""The API token gate.

The port is bound to 0.0.0.0 on purpose so the UI is reachable from the LAN,
which means the destructive routes — calibration reset, settings patch, options
reset — were reachable from the LAN with no credentials at all. These tests
pin the gate: unlocked by default (with a loud boot warning), enforced for
non-loopback callers once a token exists, never enforced on the HTML shell.

The middleware is called directly rather than through TestClient: starlette's
test client needs httpx, which this project does not depend on, and adding a
test-only HTTP stack to check a header comparison would be the expensive half
of the exercise.
"""
import asyncio

import pytest
from starlette.requests import Request

from predict import app as app_mod
from predict import settings as settings_mod

TOKEN = "s3cret-token"
PASSTHROUGH = object()          # what call_next returns when the gate lets you through


def _request(path="/api/settings", headers=None, client_host="10.0.0.9"):
    hdrs = [(k.lower().encode(), str(v).encode("utf-8", "surrogateescape"))
            for k, v in (headers or {}).items()]
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "GET", "scheme": "http", "path": path, "raw_path": path.encode(),
        "root_path": "", "query_string": b"", "headers": hdrs,
        "client": (client_host, 51234), "server": ("predict", 8777),
    }
    return Request(scope)


def _call(path="/api/settings", headers=None, client_host="10.0.0.9"):
    async def call_next(_req):
        return PASSTHROUGH
    return asyncio.run(app_mod._require_token(_request(path, headers, client_host),
                                              call_next))


@pytest.fixture
def settings_file(monkeypatch, tmp_path):
    """A settings file of our own, so these tests never touch the real one."""
    p = tmp_path / "settings.json"
    monkeypatch.setattr(settings_mod, "SETTINGS_FILE", p)
    monkeypatch.delenv("PREDICT_TOKEN", raising=False)
    return p


def _set_token(v):
    settings_mod.save({"server": {"api_token": v}})


# ------------------------------------------------------------- unlocked

def test_no_token_configured_everything_is_open(settings_file):
    """The default must not lock anyone out — the fix is a warning plus a
    switch, not a silent 401 on a working install."""
    assert _call() is PASSTHROUGH


def test_public_view_never_echoes_the_api_token(settings_file):
    """An endpoint that returns the key hands it to whoever asked, which is
    the one thing the endpoint is guarding."""
    _set_token(TOKEN)
    view = settings_mod.public_view()
    assert view["server"]["api_token"] == ""
    assert view["server"]["api_token_set"] is True
    assert view["server"]["api_token_mask"] == "…oken"
    assert TOKEN not in repr(view)


# --------------------------------------------------------------- locked

def test_remote_without_token_is_refused(settings_file):
    _set_token(TOKEN)
    r = _call(headers={"X-Predict-Token": "nope"})
    assert r.status_code == 401


def test_remote_with_the_wrong_token_is_refused(settings_file):
    _set_token(TOKEN)
    assert _call(headers={"X-Predict-Token": "nopenopenope"}).status_code == 401


def test_remote_with_an_empty_header_is_refused(settings_file):
    _set_token(TOKEN)
    assert _call(headers={"X-Predict-Token": ""}).status_code == 401


@pytest.mark.parametrize("hdrs", [
    {"X-Predict-Token": TOKEN},
    {"Authorization": f"Bearer {TOKEN}"},
    {"authorization": f"bearer {TOKEN}"},
])
def test_the_right_token_gets_through(settings_file, hdrs):
    _set_token(TOKEN)
    assert _call(headers=hdrs) is PASSTHROUGH


def test_loopback_never_needs_the_token(settings_file):
    """The docker healthcheck and a local curl must keep working."""
    _set_token(TOKEN)
    for host in ("127.0.0.1", "::1", "testclient"):
        assert _call(client_host=host) is PASSTHROUGH


def test_a_non_ascii_token_is_refused_not_crashed(settings_file):
    """compare_digest on str raises TypeError on non-ASCII, and a client can
    send that deliberately — a 500 off the auth path tells an attacker more
    than a 401 does."""
    _set_token(TOKEN)
    assert _call(headers={"X-Predict-Token": "héllo→💥"}).status_code == 401


def test_the_html_shell_is_never_gated(settings_file):
    """A browser that cannot load the page cannot be given the token."""
    _set_token(TOKEN)
    assert _call(path="/") is PASSTHROUGH


def test_static_and_other_paths_are_never_gated(settings_file):
    _set_token(TOKEN)
    assert _call(path="/favicon.ico") is PASSTHROUGH


# ------------------------------------------------------------- resolver

def test_api_token_prefers_settings_over_env(settings_file, monkeypatch):
    monkeypatch.setenv("PREDICT_TOKEN", "from-env")
    assert settings_mod.api_token() == "from-env"
    _set_token("from-settings")
    assert settings_mod.api_token() == "from-settings"


def test_boot_warns_when_bound_open_with_no_token(monkeypatch, capsys, settings_file):
    monkeypatch.setenv("PREDICT_HOST", "0.0.0.0")
    app_mod._warn_on_open_bind()
    out = capsys.readouterr().out
    assert "WARNING" in out and "PREDICT_TOKEN" in out


def test_boot_is_quiet_on_loopback(monkeypatch, capsys, settings_file):
    monkeypatch.setenv("PREDICT_HOST", "127.0.0.1")
    app_mod._warn_on_open_bind()
    assert capsys.readouterr().out == ""


def test_boot_says_so_when_locked(monkeypatch, capsys, settings_file):
    monkeypatch.setenv("PREDICT_HOST", "0.0.0.0")
    _set_token(TOKEN)
    app_mod._warn_on_open_bind()
    out = capsys.readouterr().out
    assert "WARNING" not in out and "X-Predict-Token" in out