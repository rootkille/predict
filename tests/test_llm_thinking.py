"""OMLX_THINKING=false must reach the server; unset must change nothing."""
import io
import json

import pytest

from predict import config, llm


@pytest.mark.parametrize("value,expected", [
    ("false", {"enable_thinking": False}),
    ("", None),
    ("true", None),
])
def test_thinking_switch(monkeypatch, value, expected):
    sent = {}

    def fake_urlopen(req, timeout=None):
        sent.update(json.loads(req.data))
        return io.BytesIO(b'{"choices": [{"message": {"content": "ok"}}]}')

    monkeypatch.setattr(config, "OMLX_THINKING", value)
    monkeypatch.setattr(llm, "detect_model", lambda: "m")
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(llm, "LAST_CHAT", dict(llm.LAST_CHAT))
    assert llm.chat("s", "u") == "ok"
    assert sent.get("chat_template_kwargs") == expected
