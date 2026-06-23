#!/bin/bash
# Double-click this on a Mac to SEARCH.
# If you haven't trained yet, it will train a small model first, then open the
# interactive search prompt. Wait for the ">" prompt before typing -- if it
# looks "stuck" it is usually just embedding the corpus.

cd "$(dirname "$0")" || exit 1
echo "============================================"
echo "  ATelSearch - SEARCH"
echo "============================================"

PY="$(command -v python3 || command -v python)"
if [ -z "$PY" ]; then
  echo "Python 3 was not found. Install it from https://www.python.org/downloads/ and try again."
  read -r -p "Press Return to close."
  exit 1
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
fi

# run.py trains a small model if none exists, then opens interactive search.
python run.py
