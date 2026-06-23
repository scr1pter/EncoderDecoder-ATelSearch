#!/bin/bash
# Double-click to CHAT. Ask a question; the encoder finds the most relevant real
# telegrams and the decoder writes a response. Wait for the "you>" prompt before
# typing -- loading the models takes a moment. Type :quit to exit.
#
# For best results, train BOTH models first:
#   1 - TRAIN.command        (search encoder, used for grounding)
#   3 - TRAIN CHAT.command   (the decoder / generator)

cd "$(dirname "$0")" || exit 1
echo "============================================"
echo "  ATelSearch - CHAT"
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
fi

if [ ! -f "artifacts/decoder.pt" ]; then
  echo "[chat] no decoder found yet -- training a quick one first ..."
  python train_decoder.py --limit 400 --epochs 5
fi

python chat.py
