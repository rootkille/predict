# predict — container runtime (OrbStack or any docker host).
#
# Division of labour: the IMAGE is the environment (Python 3.12 + locked deps
# + tzdata); the project directory is bind-mounted at /app, so code and state
# (predictions/, scorecard, settings, .env) stay on the host filesystem where
# the OpenCode automations, backups, and the dev agent all reach them.
# Code changes need `docker compose restart predict` — no rebuild;
# dependency changes (pyproject.toml / uv.lock) need `docker compose build`.
#
# tzdata is NOT optional: every schedule in the system is America/New_York
# wall-clock logic (session guards, the 30-min slot grid, the half-day
# calendar) and the slim base ships without the zone database.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PYTHONPATH=/app/src \
    PATH="/opt/venv/bin:$PATH"

RUN apt-get update \
 && apt-get install -y --no-install-recommends tzdata curl \
 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir uv

WORKDIR /app

# deps first (cached layer): locked, no dev tools, no project install — the
# live source comes from the bind mount via PYTHONPATH, so the container and
# any host-side runner always execute the same code on disk
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src/ src/
COPY scripts/ scripts/

EXPOSE 8777
CMD ["python", "-m", "predict.app"]
