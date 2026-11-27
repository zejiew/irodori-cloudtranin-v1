#!/usr/bin/env bash
# Start the Irodori-TTS cloud backend inside a CloudStudio workspace.
#
# CloudStudio runs this from .vscode/preview.yml when the app starts, and exposes the port
# as https://<space-key>--<port>.<region>.cloudstudio.club. Everything it writes lives under
# the workspace, so a restarted workspace resumes with the same token and models.
#
#   bash scripts/cloudstudio_start.sh          # or via preview.yml
#
# Environment (all optional):
#   IRODORI_PORT   port to listen on          (default 7863)
#   IRODORI_ROOT   job folders                (default ~/irodori-cloud-jobs)
#   IRODORI_TOKEN  override the saved token
set -euo pipefail

cd "$(dirname "$0")/.."
REPO="$(pwd)"
WORKSPACE="${CLOUDSTUDIO_WORKSPACE:-$HOME}"
PORT="${IRODORI_PORT:-7863}"
ROOT="${IRODORI_ROOT:-$WORKSPACE/irodori-cloud-jobs}"
TOKEN_FILE="$WORKSPACE/.irodori-cloud-token"
PYTHON="${PYTHON:-python3}"

# Models and Hugging Face downloads are the slowest thing to fetch again: keep them where the
# workspace keeps its files rather than in a home directory a reset could clear.
export HF_HOME="${HF_HOME:-$WORKSPACE/.cache/huggingface}"
export IRODORI_CACHE="${IRODORI_CACHE:-$WORKSPACE/.cache/irodori}"
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
mkdir -p "$HF_HOME" "$ROOT" "$IRODORI_CACHE"

# One token for the life of the workspace: the desktop saves it once and keeps working after
# a restart. A token on the command line would change every time and break that.
if [[ -n "${IRODORI_TOKEN:-}" ]]; then
  TOKEN="$IRODORI_TOKEN"
elif [[ -s "$TOKEN_FILE" ]]; then
  TOKEN="$(cat "$TOKEN_FILE")"
else
  TOKEN="$("$PYTHON" -c 'import secrets; print(secrets.token_urlsafe(24))')"
  printf '%s' "$TOKEN" > "$TOKEN_FILE"
  chmod 600 "$TOKEN_FILE"
fi

# The web layer is the only extra: torch and the upstream code come with the project.
if ! "$PYTHON" - <<'PY' >/dev/null 2>&1
import fastapi, multipart, uvicorn  # noqa: F401
PY
then
  echo "installing the cloud extra (fastapi, python-multipart, uvicorn)…"
  "$PYTHON" -m pip install --quiet --upgrade "fastapi>=0.110" \
    "python-multipart>=0.0.9" "uvicorn>=0.29"
fi

echo "──────────────────────────────────────────────────────────────"
echo " Irodori TTS cloud backend"
echo "   workspace : $WORKSPACE"
echo "   jobs      : $ROOT"
echo "   port      : $PORT"
echo "   token     : $TOKEN"
if [[ -n "${X_IDE_SPACE_KEY:-}" && -n "${X_IDE_SPACE_REGION:-}" && -n "${X_IDE_SPACE_HOST:-}" ]]; then
  echo "   desktop   : https://${X_IDE_SPACE_KEY}--${PORT}.${X_IDE_SPACE_REGION}.${X_IDE_SPACE_HOST}"
  echo " (paste that address and the token into Settings → Cloud backend)"
else
  echo "   desktop   : http://127.0.0.1:${PORT}  (this shell's own loopback)"
fi
echo "──────────────────────────────────────────────────────────────"
echo "Keep this workspace running while a job trains: the compute is"
echo "released about ten minutes after the last IDE tab is closed."
echo

exec "$PYTHON" -m irodori_tts.cloud.server \
  --host 0.0.0.0 \
  --port "$PORT" \
  --root "$ROOT" \
  --token "$TOKEN" \
  "$@"
