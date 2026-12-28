"""What llm.chat does with a completion that carries no answer.

Every other test in the suite stubs llm.chat itself, so the response-parsing
line had no coverage: it indexed `["content"]` unguarded, and the day it met a
reasoning model that had spent its whole budget on `reasoning_content` the app
returned `KeyError: 'content'` to the user and stored no prediction. These tests
pin the replacement — a named error that says which model, which budget and
what to do — so the same shape cannot degrade back into an unexplained 500.
"""
import io
import json

import pytest

from predict import llm


class _Resp:
    """Minimal stand-in for the urlopen context manager."""

    def __init__(self, payload):
        self._payload = payload

    def read(self):
        return json.dumps(self._payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _reply(monkeypatch, payload, model="Reasoning-30B"):
    """Point llm.chat at a canned completion and return what it produced."""
    monkeypatch.setattr(llm, "detect_model", lambda: model)
    monkeypatch.setattr(llm.urllib.request, "urlopen",
                        lambda req, timeout=None: _Resp(payload))
    return llm.chat("sys", "usr")


def test_an_answer_still_comes_back(monkeypatch):
    """The guard must not disturb the path that works."""
    text = _reply(monkeypatch, {"choices": [
        {"message": {"role": "assistant", "content": "ok"},
         "finish_reason": "stop"}]})
    assert text == "ok"


def test_a_reasoning_model_that_ran_out_of_budget_is_named(monkeypatch):
    """The exact response that broke /api/analyze.

    finish_reason 'length' with reasoning and no content is the whole failure:
    the model was still thinking when the budget ended, so there is no answer
    to index. The error has to carry the model, the budget and the remedy —
    a bare KeyError told the operator none of that and they had to read the
    container log to find out anything.
    """
    with pytest.raises(llm.IncompleteResponse) as ei:
        _reply(monkeypatch, {"choices": [{
            "message": {"role": "assistant",
                        "reasoning_content": "The user just said ..."},
            "finish_reason": "length"}]},
            model="Muse-Glimmer-30B")

    msg = str(ei.value)
    assert "Muse-Glimmer-30B" in msg      # which brain
    assert "8192" in msg                  # what budget it ran out of
    assert "OMLX_MODEL" in msg            # what to do about it
    assert not isinstance(ei.value, KeyError)


def test_the_error_says_it_is_not_a_budget_problem_when_it_is_not(monkeypatch):
    """A refusal or a content filter also arrives with no content. Calling that
    a budget problem would send the operator to raise a number that cannot
    help, so the two cases are told apart by finish_reason."""
    with pytest.raises(llm.IncompleteResponse) as ei:
        _reply(monkeypatch, {"choices": [{
            "message": {"role": "assistant", "content": "",
                        "reasoning_content": "x" * 412},
            "finish_reason": "content_filter"}]})
    assert "content_filter" in str(ei.value)
    assert "8192" not in str(ei.value)
    # how much it thought is the difference between "the model refused" and
    # "the model never got going" — both arrive looking identical otherwise
    assert "412 chars" in str(ei.value)


def test_an_empty_server_reply_is_explained_not_indexed(monkeypatch):
    """No choices at all — the shape a misrouted or proxied endpoint returns.
    Indexing would raise IndexError here; the old line raised it too."""
    with pytest.raises(llm.IncompleteResponse) as ei:
        _reply(monkeypatch, {"error": {"message": "unknown model"}})
    assert "no choices" in str(ei.value)


def test_an_error_body_from_the_server_is_reported_as_such(monkeypatch):
    """oMLX answers a bad request with 200-and-an-error-body on some paths;
    the sorted keys make that visible instead of a mystery."""
    with pytest.raises(llm.IncompleteResponse) as ei:
        _reply(monkeypatch, {"error": "cuda oom"})
    assert "error" in str(ei.value)