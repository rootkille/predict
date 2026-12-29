"""Stage 4: local LLM client (oMLX, OpenAI-compatible API)."""
from __future__ import annotations

import json
import urllib.error
import urllib.request

from . import config

MODEL_CACHE: str | None = None
_UNPINNED_WARNED = False


def _warn_unpinned(models: list[str]) -> None:
    """Say out loud that the app is guessing at which brain it has.

    An empty OMLX_MODEL means "whatever the server lists first", and that list
    reorders — the app once re-picked a different model mid-session, ran the
    analysis on a brain the calibration was never computed on, and the only
    symptom was a bare KeyError deep in the response. Once per process is
    enough to be seen in a container log.
    """
    global _UNPINNED_WARNED
    if _UNPINNED_WARNED:
        return
    _UNPINNED_WARNED = True
    print(f"[llm] OMLX_MODEL is not set — using {models[0]!r}, the first of "
          f"{len(models)} models oMLX lists. Set OMLX_MODEL to pin the model "
          f"the calibration assumes.", flush=True)


class IncompleteResponse(RuntimeError):
    """The model answered, but there was no answer in it.

    Raised in place of letting a bare KeyError escape. A reasoning model that
    runs out of budget mid-thought returns a message carrying
    `reasoning_content` and no `content` key at all, so the obvious
    `resp["choices"][0]["message"]["content"]` turns a diagnosable model
    problem into `KeyError: 'content'` — which names neither the model, nor the
    budget, nor what to do about it.
    """


class ModelError(RuntimeError):
    """The model could not answer. The text is written for the page."""


# What the last real chat did. Being LISTED is not being able to answer: a
# model too big for memory is listed by /v1/models and fails every chat.
LAST_CHAT: dict = {"ok": None, "error": None, "at": None}
MODEL_ERRORS = {
    401: "The model server refused the API key",
    403: "The model server refused the API key",
    404: "The model is not available in oMLX",
    507: "The model does not fit in this Mac's available memory",
}


def detect_model() -> str:
    global MODEL_CACHE
    if MODEL_CACHE:
        return MODEL_CACHE
    if config.OMLX_MODEL:
        MODEL_CACHE = config.OMLX_MODEL
        return MODEL_CACHE
    req = urllib.request.Request(
        config.OMLX_BASE_URL.rstrip("/") + "/models",
        headers={"Authorization": f"Bearer {config.OMLX_API_KEY}"},
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        data = json.loads(r.read())
    models = [m["id"] for m in data.get("data", [])]
    if not models:
        raise RuntimeError("oMLX returned no models")
    _warn_unpinned(models)
    MODEL_CACHE = models[0]
    return MODEL_CACHE


def probe_model(timeout: float = 8) -> str:
    """Ask the server what it is serving, and fail if it will not answer.

    detect_model() cannot do this job: with OMLX_MODEL set it returns the
    configured name from cache without opening a socket, so it reports the
    model that SHOULD be running whether or not anything is. This one always
    hits the network and never writes the cache — a health check must not be
    the thing that decides what the app believes about itself.
    """
    req = urllib.request.Request(
        config.OMLX_BASE_URL.rstrip("/") + "/models",
        headers={"Authorization": f"Bearer {config.OMLX_API_KEY}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    models = [m["id"] for m in data.get("data", [])]
    if not models:
        raise RuntimeError("oMLX is up but serving no models")
    wanted = config.OMLX_MODEL
    if wanted:
        if wanted not in models:
            # Up, but not the model the prompts and the calibration assume.
            # Worth saying out loud rather than silently analysing on a
            # different brain.
            raise RuntimeError(
                f"oMLX is up but does not serve {wanted!r} (serving {models[0]!r})")
        # Answer with what the app will actually run. With a pin set the first
        # listed model is routinely a different one, and a health page naming
        # the model nobody is using is worse than one naming none.
        return wanted
    return models[0]


def chat(system: str, user: str, temperature: float = 0.3, max_tokens: int = 8192,
         seed: int | None = None) -> str:
    model = detect_model()
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    # seed is advisory: it makes a re-run reproducible WHEN the server honors
    # it (greedy decoding at temperature 0 + a fixed seed is the audit-mode
    # contract). Records store the seed they were drawn with for provenance.
    if seed is not None:
        body["seed"] = seed
    if config.OMLX_THINKING in ("0", "false", "no", "off"):
        body["chat_template_kwargs"] = {"enable_thinking": False}
    payload = json.dumps(body).encode()
    req = urllib.request.Request(
        config.OMLX_BASE_URL.rstrip("/") + "/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {config.OMLX_API_KEY}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    from datetime import datetime
    from zoneinfo import ZoneInfo

    def note(ok: bool, why: str | None = None):
        LAST_CHAT.update(ok=ok, error=why,
                         at=datetime.now(ZoneInfo("America/New_York")).strftime("%H:%M"))

    try:
        with urllib.request.urlopen(req, timeout=config.OMLX_TIMEOUT) as r:
            resp = json.loads(r.read())
        text = _answer(resp, model, max_tokens)
    except urllib.error.HTTPError as e:
        why = MODEL_ERRORS.get(e.code, f"The model server answered with error {e.code}")
        note(False, why)
        try:                                  # the server's own words, for the log
            print(f"[llm] {model}: HTTP {e.code} {e.read()[:300]!r}", flush=True)
        except Exception:
            pass
        raise ModelError(why) from None
    except IncompleteResponse:
        note(False, "The model answered, but its answer was empty")
        raise
    except OSError:
        note(False, "The model server did not answer")
        raise ModelError(LAST_CHAT["error"]) from None
    note(True)
    return text


def _answer(resp: dict, model: str, max_tokens: int) -> str:
    """Pull the text out of a chat completion, or say why there is none.

    Note what this deliberately does NOT do: raise max_tokens. The budget is
    not spare headroom on this server. Measured on the model this app runs,
    generation is ~16 tokens/sec, so 8192 tokens is already ~510 seconds of
    generation against a 600s OMLX_TIMEOUT — a bigger budget converts a fast
    failure into a slow one. The fix for an exhausted budget is a different
    model, which is what OMLX_MODEL is for.
    """
    choices = resp.get("choices") or []
    if not choices:
        raise IncompleteResponse(
            f"{model} returned no choices (keys: {sorted(resp) or 'none'})")
    choice = choices[0]
    msg = choice.get("message") or {}
    content = msg.get("content")
    if content:
        return content
    finish = choice.get("finish_reason")
    thinking = len(msg.get("reasoning_content") or "")
    if finish == "length":
        raise IncompleteResponse(
            f"{model} spent all {max_tokens} tokens thinking ({thinking} chars "
            f"of reasoning) and never wrote an answer — pin a non-reasoning "
            f"model with OMLX_MODEL rather than raising the budget")
    raise IncompleteResponse(
        f"{model} returned no content (finish_reason={finish!r}, "
        f"{thinking} chars of reasoning)")
