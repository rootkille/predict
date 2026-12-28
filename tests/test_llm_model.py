"""Which brain the app decides it has, and whether it says so.

detect_model() with OMLX_MODEL unset answers "whatever oMLX lists first". That
list reorders: the app re-picked a different model mid-session, analysed on a
brain the calibration was never computed on, and surfaced it only as a bare
KeyError hours later. Pinning is the fix; this file pins the fix's other half —
that the fallback is never silent, and that a pin is never quietly ignored.
"""
import json

import pytest

from predict import config, llm


class _Resp:
    def __init__(self, payload):
        self._payload = payload

    def read(self):
        return json.dumps(self._payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture
def fresh(monkeypatch):
    """A clean slate: no cached model, and the warning allowed to fire once."""
    monkeypatch.setattr(llm, "MODEL_CACHE", None)
    monkeypatch.setattr(llm, "_UNPINNED_WARNED", False)


@pytest.fixture
def serving(monkeypatch):
    """An oMLX listing two models, in an order that matters."""
    calls = []

    def fake(req, timeout=None):
        calls.append(getattr(req, "full_url", ""))
        return _Resp({"data": [{"id": "Brain-A"}, {"id": "Brain-B"}]})

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    return calls


def test_an_unset_pin_falls_back_but_says_so(fresh, serving, monkeypatch, capsys):
    """The fallback still has to work — a fresh install has no .env. What it
    must not do is work silently."""
    monkeypatch.setattr(config, "OMLX_MODEL", "")

    assert llm.detect_model() == "Brain-A"

    out = capsys.readouterr().out
    assert "OMLX_MODEL is not set" in out
    assert "Brain-A" in out            # which one it landed on
    assert "2 models" in out           # and that it was a choice, not a fact
    assert "Set OMLX_MODEL" in out     # and what to do about it


def test_the_warning_fires_once_per_process(fresh, serving, monkeypatch, capsys):
    """Called on every analysis, three times per run. A log line that repeats
    per call is a log line nobody reads."""
    monkeypatch.setattr(config, "OMLX_MODEL", "")

    llm.detect_model()
    llm.MODEL_CACHE = None
    llm.detect_model()

    assert capsys.readouterr().out.count("OMLX_MODEL is not set") == 1


def test_a_pin_is_used_without_asking_the_server(fresh, serving, monkeypatch):
    """The pin short-circuits the lookup entirely: no socket, no reorder risk.
    This is also why probe_model() exists — it must still check."""
    monkeypatch.setattr(config, "OMLX_MODEL", "Brain-B")

    assert llm.detect_model() == "Brain-B"
    assert serving == []               # never opened a connection


def test_a_pin_is_not_replaced_by_whatever_lists_first(fresh, serving,
                                                      monkeypatch, capsys):
    """The regression that started this: a reordered model list must not move
    the app off the model its calibration belongs to."""
    monkeypatch.setattr(config, "OMLX_MODEL", "Brain-B")

    assert llm.detect_model() == "Brain-B"
    assert "OMLX_MODEL is not set" not in capsys.readouterr().out


def test_probe_model_still_refuses_a_pin_the_server_does_not_have(
        fresh, monkeypatch):
    """With the pin set, probe_model()'s guard wakes up. It only ever fired
    when OMLX_MODEL was set — which is why the hazard slipped through."""
    monkeypatch.setattr(config, "OMLX_MODEL", "Brain-Gone")
    monkeypatch.setattr(llm.urllib.request, "urlopen",
                        lambda req, timeout=None: _Resp(
                            {"data": [{"id": "Brain-A"}]}))

    with pytest.raises(RuntimeError) as ei:
        llm.probe_model()
    assert "Brain-Gone" in str(ei.value)
    assert "Brain-A" in str(ei.value)   # what is actually running


def test_probe_reports_the_pin_and_not_whatever_lists_first(fresh, serving,
                                                           monkeypatch):
    """/api/health shows this string next to the app's other vitals. With a pin
    set the first listed model is a different one, so returning models[0] made
    the health page name a brain the app was not using — the same class of
    wrong as a log line that says the bot is idle while it trades."""
    monkeypatch.setattr(config, "OMLX_MODEL", "Brain-B")

    assert llm.probe_model() == "Brain-B"


def test_probe_model_does_not_cache_what_it_found(fresh, serving, monkeypatch):
    """A health check must not become the thing that decides what the app
    believes about itself."""
    monkeypatch.setattr(config, "OMLX_MODEL", "")

    assert llm.probe_model() == "Brain-A"
    assert llm.MODEL_CACHE is None