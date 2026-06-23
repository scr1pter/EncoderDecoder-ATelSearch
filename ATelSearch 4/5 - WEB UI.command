#!/bin/bash
# Double-click to launch the WEB UI in your browser.
# Make sure you've trained the encoder ('1 - TRAIN.command'); the decoder
# ('3 - TRAIN CHAT.command') is optional and only powers the "Ask" tab.
# This starts a local web server and opens http://localhost:8000

cd "$(dirname "$0")" || exit 1
echo "============================================"
echo "  ATelSearch - WEB UI"
echo "============================================"

PY="$(command -v python3 || command -v python)"
if [ -z "$PY" ]; then
  echo "Python 3 not found. Install from https://www.python.org/downloads/"
  read -r -p "Press Return to close."; exit 1
fi

if [ ! -d ".venv" ]; then
  echo "[setup] creating virtual environment (.venv) ..."
  "$PY" -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
  pip install --quiet --upgrade pip
  pip install --quiet -r requirements.txt
else
  # shellcheck disable=SC1091
  source .venv/bin/activate
  # make sure the web deps are present
  pip install --quiet fastapi "uvicorn[standard]" >/dev/null 2>&1
fi

echo "[ui] starting server at http://localhost:8000  (Ctrl-C to stop)"
( sleep 2 && open http://localhost:8000 ) &
python -m uvicorn app:app --host 0.0.0.0 --port 8000
