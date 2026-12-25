#!/bin/zsh
# Launch the predict web UI
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")"
echo "Starting predict at http://127.0.0.1:8777  (oMLX: ${OMLX_BASE_URL:-http://localhost:18000/v1})"
exec uv run python -m predict.app
