"""Stage 4: local LLM client (oMLX, OpenAI-compatible API)."""
from __future__ import annotations

import json
import urllib.request

from . import config

MODEL_CACHE: str | None = None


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
    if wanted and wanted not in models:
        # Up, but not the model the prompts and the calibration assume. Worth
        # saying out loud rather than silently analysing on a different brain.
        raise RuntimeError(
            f"oMLX is up but does not serve {wanted!r} (serving {models[0]!r})")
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
    with urllib.request.urlopen(req, timeout=config.OMLX_TIMEOUT) as r:
        resp = json.loads(r.read())
    return resp["choices"][0]["message"]["content"]
