#!/bin/zsh
# Launch the predict web UI without Docker
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")"
# same setting Docker uses, so one .env covers both
PORT="$(sed -n 's/^PREDICT_PORT=//p' .env 2>/dev/null | tail -1)"
export PREDICT_LISTEN_PORT="${PREDICT_LISTEN_PORT:-${PORT:-8777}}"
echo "Starting predict at http://127.0.0.1:${PREDICT_LISTEN_PORT}  (oMLX: ${OMLX_BASE_URL:-http://localhost:18000/v1})"
exec uv run python -m predict.app
