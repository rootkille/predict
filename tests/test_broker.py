"""Alpaca PAPER broker client tests.

The transport is stubbed at broker._http, so nothing here touches the network
and nothing here can place an order. What these pin down is the safety contract
rather than the wire format:

  * the host is a constant and no input, setting or env var moves it;
  * credentials never reach a return value, an error string or a settings file;
  * reads and writes are switched separately, and both default off;
  * every public function returns (value, error) and never raises.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from predict import broker, settings


# ------------------------------------------------------------------- fixtures

@pytest.fixture
def creds(monkeypatch):
    """Stub the credentials config would load from .env. broker reads config,
    not os.environ, so the monkeypatch is on config.ALPACA_KEY_ID."""
    from predict import config
    monkeypatch.setattr(config, "ALPACA_KEY_ID", "AKIDTEST1234")
    monkeypatch.setattr(config, "ALPACA_SECRET_KEY", "s3cr3t-secret-value-9876")
    return {"AKIDTEST1234": True}


@pytest.fixture
def settings_file(tmp_path, monkeypatch):
    p = tmp_path / "settings.json"
    monkeypatch.setattr(settings, "SETTINGS_FILE", p)
    return p


@pytest.fixture
def calls(monkeypatch):
    """Capture every request the module would have made."""
    seen: list[tuple] = []

    def _fake(method, path, payload=None, query=None):
        seen.append((method, path, payload, query))
        return ({}, None)

    monkeypatch.setattr(broker, "_http", _fake)
    return seen


def _arm(place=True):
    settings.save({"broker": {"enabled": True, "place_orders": place}})


# ------------------------------------------------------------------ the host

def test_host_is_a_constant_and_not_overridable(creds):
    """The whole safety story rests on this. A live key reaching the live host
    places a REAL order, so 'I meant paper' must not be reachable by
    configuration — not by env, not by settings, not by an argument."""
    assert broker.PAPER_BASE == "https://paper-api.alpaca.markets"
    src = open(broker.__file__).read()
    # no env lookup may choose the host
    assert "ALPACA_BASE_URL" not in src and "getenv" not in src
    assert "def _http(" in src
    sig = src.split("def _http(")[1].split(")")[0]
    assert "base" not in sig and "host" not in sig and "url" not in sig


def test_request_targets_the_paper_host(monkeypatch, creds, settings_file):
    """And the URL actually built is the paper one, with the keys as headers."""
    made: list = []

    class _Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b'{"status":"ACTIVE"}'

    def _urlopen(req, timeout=None):
        made.append((req.full_url, dict(req.header_items()), req.method))
        return _Resp()

    monkeypatch.setattr(broker.urllib.request, "urlopen", _urlopen)
    body, err = broker.account()          # not enabled yet -> refused
    assert body is None and "disabled" in err
    assert made == []

    _arm(place=False)
    body, err = broker.account()
    assert err is None and body["status"] == "ACTIVE"
    url, headers, method = made[-1]
    assert url.startswith("https://paper-api.alpaca.markets/v2/account")
    assert any(k.lower() == "apca-api-key-id" for k in headers)
    assert any(k.lower() == "apca-api-secret-key" for k in headers)
    assert method == "GET"


# ------------------------------------------------------------------ switches

def test_both_switches_default_off(settings_file, creds, calls):
    assert broker.credentials_present() is True
    assert broker.enabled() is False
    assert broker.place_orders_allowed() is False
    # and a read is refused without them
    assert broker.account()[0] is None
    assert calls == []


def test_enable_admits_reads_but_not_writes(settings_file, creds, calls):
    """`enabled` alone is the READ gate. Submitting needs place_orders as
    well, so a half-configured install can look at the account and nothing
    else."""
    _arm(place=False)
    assert broker.enabled() is True
    assert broker.place_orders_allowed() is False
    broker.account()
    assert [c[1] for c in calls] == ["/v2/account"]     # the read went out
    assert broker.submit_limit("CALL", "XSP", 743, "2026-12-26", 1, 1.65) == (
        None, "order placement is off (settings: broker.place_orders)")
    assert broker.close_position("XSP26126C00743000") == (
        None, "order placement is off (settings: broker.place_orders)")


def test_place_orders_needs_enabled_too(settings_file, creds, calls):
    """place_orders alone must not arm anything: the read switch is the outer
    gate, so a half-configured install cannot submit."""
    settings.save({"broker": {"enabled": False, "place_orders": True}})
    assert broker.place_orders_allowed() is False


# ------------------------------------------------------------------ redaction

def test_a_4xx_body_has_the_secret_scrubbed(creds, settings_file, monkeypatch):
    """The real transport, with a 401 whose body echoes the request — which
    Alpaca does. Redaction lives inside _http, so stubbing _http would test
    nothing; this drives the actual error path."""
    import io
    import urllib.error

    leak = ("authentication failed for AKIDTEST1234 / "
            "s3cr3t-secret-value-9876")

    def _raise(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {},
                                     io.BytesIO(leak.encode()))

    monkeypatch.setattr(broker.urllib.request, "urlopen", _raise)
    _arm(place=False)
    body, err = broker.account()
    assert body is None and "401" in err
    assert "s3cr3t-secret-value-9876" not in err
    assert "AKIDTEST1234" not in err
    assert "redacted" in err


def test_status_shows_a_mask_and_no_more(creds, settings_file):
    st = broker.status()
    assert st["key_mask"] == "…1234"
    assert "s3cr3t-secret-value-9876" not in json.dumps(st)
    assert "AKIDTEST1234" not in json.dumps(st).replace("…1234", "")


def test_no_secret_is_stored_in_settings(settings_file, creds):
    settings.save({"broker": {"enabled": True, "place_orders": True,
                              "key_id": "AKIDTEST1234",
                              "secret_key": "s3cr3t-secret-value-9876"}})
    st = settings.load()
    assert "key_id" not in st["broker"]
    assert "secret_key" not in st["broker"]
    assert set(st["broker"]) == {"enabled", "place_orders"}


# ------------------------------------------------------------------- contracts

def test_underlying_strips_the_yahoo_caret():
    assert broker.underlying_of("^XSP") == "XSP"
    assert broker.underlying_of("^xsp") == "XSP"


def test_osymbol_layout():
    """OCC: root + YYMMDD + C/P + strike*1000 in 8 digits."""
    assert broker.osymbol("^XSP", "2026-12-26", "C", 743) == "XSP261226C00743000"
    assert broker.osymbol("XSP", "20261226", "P", 743.5) == "XSP261226P00743500"
    with pytest.raises(ValueError):
        broker.osymbol("XSP", "2026", "C", 743)


def test_find_contract_falls_back_to_a_listing_scan(creds, settings_file,
                                                    monkeypatch):
    """Our symbol construction can be wrong — root, expiry convention, strike
    rounding — and the fallback has to find what the broker actually lists."""
    seq = [({"error": "not found"}, "HTTP 404: no such contract"),
           ([{"symbol": "XSP261224C00743000", "right": "C",
              "strike_price": 743.0, "expiration_date": "2026-12-24",
              "tradable": True}], None)]
    monkeypatch.setattr(broker, "_http",
                        lambda m, p, payload=None, query=None: seq.pop(0))
    _arm(place=False)
    c, err = broker.find_contract("XSP", "CALL", 743, "2026-12-24")
    assert err is None and c["tradable"] is True
    assert c["symbol"] == "XSP261224C00743000"


def test_find_contract_reports_when_nothing_matches(creds, settings_file,
                                                   monkeypatch):
    seq = [({}, None), ([{"symbol": "XSP261224P007000000", "right": "P",
                          "strike_price": 700.0,
                          "expiration_date": "2026-12-24"}], None)]
    monkeypatch.setattr(broker, "_http",
                        lambda m, p, payload=None, query=None: seq.pop(0))
    _arm(place=False)
    c, err = broker.find_contract("XSP", "CALL", 743, "2026-12-24")
    assert c is None and "no C 743" in err


def test_settlement_is_reported_as_unresolved(creds):
    """The app forecasts the 16:00 close; Cboe also lists AM-settled index
    expirations. The contracts API carries no settlement field, so the honest
    output is 'unverified' — not a guess built out of the root name."""
    note = broker.settle_warning({"symbol": "XSP261226C00743000"})
    assert "unverified" in note and "16:00 close" in note
    assert broker.settle_warning(None) == ""


# --------------------------------------------------------------------- orders

def test_submit_limit_payload_matches_alpacas_constraints(creds, settings_file,
                                                          monkeypatch):
    """Alpaca 422s on any of these: a fractional qty, an tif outside day/gtc,
    extended_hours true on an index option, or notional populated."""
    seen: list = []
    monkeypatch.setattr(broker, "_http",
                        lambda m, p, payload=None, query=None:
                        (seen.append((m, p, payload)) or ({"id": "o1"}, None)))
    _arm(place=True)
    body, err = broker.submit_limit("CALL", "^XSP", 743, "2026-12-26", 2, 1.65)
    assert err is None and body["id"] == "o1"
    m, p, payload = seen[-1]
    assert (m, p) == ("POST", "/v2/orders")
    assert payload["symbol"] == "XSP261226C00743000"
    assert payload["side"] == "buy" and payload["qty"] == "2"
    assert payload["type"] == "limit" and payload["limit_price"] == "1.65"
    assert payload["time_in_force"] == "day"
    assert "notional" not in payload
    assert payload.get("extended_hours") is None

    body, err = broker.submit_limit("PUT", "XSP", 743, "2026-12-26", 1, 2.10)
    assert seen[-1][2]["side"] == "sell"


def test_submit_limit_rejects_nonsense(creds, settings_file, monkeypatch):
    monkeypatch.setattr(broker, "_http",
                        lambda *a, **k: pytest.fail("must not reach the wire"))
    _arm(place=True)
    assert "at least 1" in broker.submit_limit("CALL", "XSP", 743, "2026-12-26", 0, 1.0)[1]
    assert "positive" in broker.submit_limit("CALL", "XSP", 743, "2026-12-26", 1, 0)[1]
    assert "numbers" in broker.submit_limit("CALL", "XSP", 743, "2026-12-26", "x", 1)[1]
    assert "YYMMDD" in broker.submit_limit("CALL", "XSP", 743, "tomorrow", 1, 1.0)[1]


def test_close_position_needs_the_write_switch(creds, settings_file, monkeypatch):
    monkeypatch.setattr(broker, "_http",
                        lambda *a, **k: pytest.fail("must not reach the wire"))
    _arm(place=False)
    assert broker.close_position("XSP261226C00743000")[0] is None
    _arm(place=True)
    # with the switch on it does reach the wire, as a DELETE on the position
    seen: list = []
    monkeypatch.setattr(broker, "_http",
                        lambda m, p, payload=None, query=None:
                        (seen.append((m, p)) or ({}, None)))
    broker.close_position("XSP261226C00743000")
    assert seen[-1] == ("DELETE", "/v2/positions/XSP261226C00743000")


# --------------------------------------------------------------------- errors

def test_http_error_is_returned_not_raised(creds, monkeypatch):
    """A 422 from Alpaca is data, not an exception: the caller shows the
    message and moves on. Same for a timeout."""
    import io
    import urllib.error

    def _raise(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 422, "Unprocessable",
                                     {}, io.BytesIO(b'{"message":"qty must be > 0"}'))

    monkeypatch.setattr(broker.urllib.request, "urlopen", _raise)
    body, err = broker._http("POST", "/v2/orders", {"qty": "0"})
    assert body is None and "422" in err and "qty must be > 0" in err


def test_status_when_unconfigured(settings_file, monkeypatch):
    from predict import config
    monkeypatch.setattr(config, "ALPACA_KEY_ID", "")
    monkeypatch.setattr(config, "ALPACA_SECRET_KEY", "")
    st = broker.status()
    assert st["paper_only"] is True
    assert st["base"] == "https://paper-api.alpaca.markets"
    assert st["credentials"] is False and st["armed"] is False
    assert st["key_mask"] == ""

# ------------------------------------------------------- the ledger <-> broker mirror

from predict import atomicio, options  # noqa: E402


def _pos(**kw):
    base = {"symbol": "^XSP", "side": "CALL", "action": "CALL", "strike": 743,
            "spot": 742.0, "premium": 1.65, "cost_pct": 20.0,
            "target_et": "2026-12-26T16:00:00-05:00",
            "created_at": "2026-12-25T10:00:00", "status": "open",
            "chain": {"expiry": "2026-12-26", "mid_x100": 165}}
    base.update(kw)
    return base


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    p = tmp_path / "paper_positions.json"
    monkeypatch.setattr(options, "PAPER_FILE", p)
    return p


def _contract(monkeypatch, order_id="ord-1"):
    """Stub the whole broker transport: every contract resolves, every order
    is accepted."""
    seen: list = []

    def _http(method, path, payload=None, query=None):
        seen.append((method, path, payload))
        if path.startswith("/v2/options/contracts/"):
            return ({"symbol": path.rsplit("/", 1)[-1], "tradable": True}, None)
        if path == "/v2/orders":
            return ({"id": order_id, "status": "accepted"}, None)
        return ({}, None)

    monkeypatch.setattr(broker, "_http", _http)
    return seen


def test_sync_refuses_without_the_write_switch(ledger, creds, settings_file,
                                               monkeypatch):
    monkeypatch.setattr(broker, "_http",
                        lambda *a, **k: pytest.fail("must not reach the wire"))
    atomicio.write_json(ledger, {"positions": [_pos()]})
    settings.save({"broker": {"enabled": True, "place_orders": False}})
    out = options.broker_sync()
    assert out["ran"] is False and "off" in out["reason"]
    assert options._paper_load()["positions"][0].get("broker_order") is None


def test_sync_works_an_order_for_an_open_position(ledger, creds, settings_file,
                                                  monkeypatch):
    seen = _contract(monkeypatch)
    atomicio.write_json(ledger, {"positions": [_pos()]})
    _arm(place=True)
    out = options.broker_sync()
    assert out["ran"] is True and len(out["opened"]) == 1
    o = out["opened"][0]
    assert o["symbol"] == "XSP261226C00743000" and o["limit_price"] == 1.65
    assert o["side"] == "CALL" and o["qty"] == 1
    post = [c for c in seen if c[1] == "/v2/orders"]
    assert len(post) == 1 and post[0][2]["symbol"] == "XSP261226C00743000"
    # and the stamp lands on the ledger, which is what makes the next run a
    # no-op rather than a second order for the same prediction
    stored = options._paper_load()["positions"][0]
    assert stored["broker_order"]["id"] == "ord-1"


def test_sync_is_idempotent(ledger, creds, settings_file, monkeypatch):
    """A button that can be pressed twice must not double the exposure."""
    _contract(monkeypatch)
    atomicio.write_json(ledger, {"positions": [_pos()]})
    _arm(place=True)
    options.broker_sync()
    options.broker_sync()
    stored = options._paper_load()["positions"][0]
    assert stored["broker_order"]["id"] == "ord-1"
    out = options.broker_sync()
    assert out["opened"] == [] and "nothing to do" in out["reason"]


def test_sync_flattens_a_closed_position(ledger, creds, settings_file,
                                         monkeypatch):
    seen = _contract(monkeypatch)
    atomicio.write_json(ledger, {"positions": [
        _pos(status="closed",
             broker_order={"id": "ord-1", "symbol": "XSP261226C00743000"})]})
    _arm(place=True)
    out = options.broker_sync()
    assert len(out["closed"]) == 1
    assert any(m == "DELETE" and "XSP261226C00743000" in p for m, p, _ in seen)
    assert options._paper_load()["positions"][0]["broker_closed"]["symbol"]


def test_sync_reports_a_contract_it_cannot_resolve(ledger, creds,
                                                  settings_file, monkeypatch):
    """A rejected entry is a result, not a crash — and it must be visible, or
    the ledger quietly claims a broker position that was never placed."""
    monkeypatch.setattr(broker, "_http",
                        lambda m, p, payload=None, query=None:
                        (None, "HTTP 404: not found") if p.startswith("/v2/options")
                        else ({}, None))
    atomicio.write_json(ledger, {"positions": [_pos()]})
    _arm(place=True)
    out = options.broker_sync()
    assert out["ran"] is True and out["opened"] == []
    assert out["errors"] and "404" in out["errors"][0]
    assert options._paper_load()["positions"][0].get("broker_order") is None


# ------------------------------------------------- the scheduled mirror job
# scripts/broker_sync.py is the scheduler's only write path to Alpaca, so it
# gets the same scrutiny as the endpoint: it must refuse when unarmed, report
# what it did, and never raise into the scheduler.

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def broker_sync_job():
    """Import scripts/broker_sync.py fresh — it is not a package module."""
    path = ROOT / "scripts" / "broker_sync.py"
    spec = importlib.util.spec_from_file_location("broker_sync_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_the_job_is_registered_as_a_batch_job():
    """A script nothing schedules is dead code. The scheduler spawns by key, so
    the key and the path have to agree."""
    from predict.app import _BATCH_JOBS
    assert _BATCH_JOBS["sync"] == "scripts/broker_sync.py"
    assert (ROOT / _BATCH_JOBS["sync"]).exists()


def test_the_job_refuses_and_exits_clean_when_unarmed(broker_sync_job, ledger,
                                                      settings_file, creds,
                                                      monkeypatch, capsys):
    """The default state. Off-switch must be a quiet logged skip, not an error
    and not a nonzero exit — a nonzero exit makes the scheduler print a failure
    for a configuration the trader chose."""
    atomicio.write_json(ledger, {"positions": [_pos()]})
    _arm(place=False)
    assert broker_sync_job.main() == 0
    out = capsys.readouterr().out
    assert "skipped" in out and "order placement is off" in out


def test_the_job_reports_what_it_mirrored(broker_sync_job, ledger,
                                          settings_file, creds, monkeypatch,
                                          capsys):
    _contract(monkeypatch)
    atomicio.write_json(ledger, {"positions": [_pos()]})
    _arm(place=True)
    assert broker_sync_job.main() == 0
    out = capsys.readouterr().out
    assert "worked 1" in out


def test_the_job_is_quiet_when_there_is_nothing_to_mirror(broker_sync_job,
                                                          ledger,
                                                          settings_file, creds,
                                                          monkeypatch, capsys):
    """An empty ledger is the normal case most runs, so the line has to say
    that rather than print an empty result."""
    _contract(monkeypatch)
    atomicio.write_json(ledger, {"positions": []})
    _arm(place=True)
    assert broker_sync_job.main() == 0
    assert "nothing to do" in capsys.readouterr().out


def test_the_job_survives_a_crash_and_exits_zero(broker_sync_job, ledger,
                                                 settings_file, creds,
                                                 monkeypatch, capsys):
    """The scheduler treats a nonzero exit as a broken job and logs a failure.
    A broker-side exception must not look like that, and must not kill the
    thread either — it is reported and exits 0."""
    monkeypatch.setattr(options, "broker_sync",
                        lambda qty=1: (_ for _ in ()).throw(RuntimeError("boom")))
    _arm(place=True)
    assert broker_sync_job.main() == 0
    out = capsys.readouterr().out
    assert "FAILED" in out and "boom" in out


def test_the_status_endpoint_exposes_when_the_mirror_last_ran(tmp_path,
                                                              monkeypatch):
    """Without this the only way to know the scheduled mirror is alive is to
    open a log file, which is how a dead sync goes unnoticed."""
    from predict import config
    from predict.app import _last_scheduler_slot
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "predictions")
    state = tmp_path / "logs" / "scheduler_state.json"
    # the scheduler writes its markers lazily, so before the first fire the
    # file is absent and the answer is "never ran", not an error
    assert _last_scheduler_slot("sync") is None
    atomicio.write_json(state, {"score": "2026-12-28T10:00:00",
                                "sync": "2026-12-28T10:30:00"})
    # and once written, the marker is readable through the same path the app uses
    assert _last_scheduler_slot("sync") == "2026-12-28T10:30:00"


def test_a_malformed_state_file_reads_as_never_ran(tmp_path, monkeypatch):
    """A truncated state file must not make the status endpoint 500 — the
    scheduler writes it on every tick, so a kill mid-write is possible."""
    from predict import config
    from predict.app import _last_scheduler_slot
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "predictions")
    state = tmp_path / "logs" / "scheduler_state.json"
    state.parent.mkdir(parents=True)
    state.write_text('{"sync": 12345}')          # not the string form
    assert _last_scheduler_slot("sync") is None
