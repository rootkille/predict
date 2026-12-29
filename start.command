#!/bin/bash
# Double-click to check this Mac and start predict without Docker.
# Everything shown here is also saved in logs/start.log.
cd "$(dirname "$0")" || exit 1
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
mkdir -p logs
exec > >(tee logs/start.log) 2>&1
PORT="$(sed -n 's/^PREDICT_PORT=//p' .env 2>/dev/null | tail -1)"; PORT="${PORT:-8777}"
if ! command -v uv >/dev/null; then
  echo "FAIL uv is not installed. Install it with: brew install uv"; exit 1
fi
if curl -s -m 3 -o /dev/null "http://127.0.0.1:$PORT/"; then
  echo "Something is already running on port $PORT. Open http://localhost:$PORT"; exit 1
fi
# Python does not read the Mac's own certificate list, so sites checked by
# company security software fail. Add the certificates this Mac already has to
# the normal list, for this app only. Verification stays ON.
# To turn this off, put USE_MAC_CERTS=false in .env
if command -v security >/dev/null && ! grep -q '^USE_MAC_CERTS=false' .env 2>/dev/null; then
  CA="$PWD/logs/mac-certs.pem"
  { cat "$(uv run python -m certifi)"; security find-certificate -a -p /Library/Keychains/System.keychain; } > "$CA" 2>/dev/null
  if [ -s "$CA" ]; then export CURL_CA_BUNDLE="$CA" SSL_CERT_FILE="$CA" REQUESTS_CA_BUNDLE="$CA"; echo "Using this Mac's certificates as well"; fi
fi

# Ask for the model server's key if the current one is refused. It is typed
# hidden, saved only in .env, and never written to the log.
MODEL_URL="$(sed -n 's/^OMLX_BASE_URL=//p' .env 2>/dev/null | tail -1)"; MODEL_URL="${MODEL_URL:-http://localhost:18000/v1}"
key_status() { printf 'Authorization: Bearer %s\n' "$1" | curl -s -m 8 -o /dev/null -w '%{http_code}' -H @- "$MODEL_URL/models"; }
KEY="$(sed -n 's/^OMLX_API_KEY=//p' .env 2>/dev/null | tail -1)"; KEY="${KEY:-omlx}"
for _ in 1 2 3; do
  CODE="$(key_status "$KEY")"
  [ "$CODE" = "401" ] || [ "$CODE" = "403" ] || break
  echo "The model server refused the key."
  echo "Paste its API key and press Return (nothing will show):"
  IFS= read -rs KEY || break
  if [ "$(key_status "$KEY")" = "200" ]; then
    REST="$(grep -v '^OMLX_API_KEY=' .env 2>/dev/null)"
    printf '%s\nOMLX_API_KEY=%s\n' "$REST" "$KEY" > .env
    echo "Key accepted and saved in .env"
  fi
done
unset KEY

echo "Checking (the model test can take a few minutes)..."
PYTHONPATH=src uv run python scripts/check_local.py
echo "Starting. Keep this window open. Close it to stop the app."
( for _ in $(seq 60); do sleep 1
    curl -s -m 3 -o /dev/null "http://127.0.0.1:$PORT/" && { echo "RUNNING: http://localhost:$PORT"; open "http://localhost:$PORT" 2>/dev/null; break; }
  done ) &
export PREDICT_LISTEN_PORT="$PORT"
# Restart on request: when logs/restart.request appears, the app is stopped and
# started again with the current files. Nothing else can be asked for this way.
# Claude uses it to restart the app after a fix. Closing this window ends it.
rm -f logs/restart.request
APP=""
trap '[ -n "$APP" ] && kill "$APP" 2>/dev/null; exit 0' INT TERM HUP
trap '[ -n "$APP" ] && kill "$APP" 2>/dev/null' EXIT
while true; do
  .venv/bin/python -m predict.app &
  APP=$!
  while kill -0 "$APP" 2>/dev/null && [ ! -e logs/restart.request ]; do sleep 2; done
  if [ -e logs/restart.request ]; then
    rm -f logs/restart.request
    echo "RESTARTING on request, $(date '+%Y-%m-%d %H:%M:%S')"
    kill "$APP" 2>/dev/null
    for _ in 1 2 3 4 5; do kill -0 "$APP" 2>/dev/null || break; sleep 1; done
    kill -9 "$APP" 2>/dev/null
    wait "$APP" 2>/dev/null
    PYTHONPATH=src .venv/bin/python scripts/check_local.py
  else
    wait "$APP"; echo "The app stopped (code $?). Starting it again in 10 seconds."; sleep 10
  fi
done
