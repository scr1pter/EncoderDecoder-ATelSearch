#!/bin/bash
# Double-click to TRAIN the GPT-style decoder (the "chat"/generation model).
# This is separate from the search encoder. It learns to WRITE telegram-style
# text. On a laptop CPU this takes a while -- a GPU/cloud is ideal for the
# decoder. For a quicker first try, change the flags as noted below.

cd "$(dirname "$0")" || exit 1
echo "============================================"
echo "  ATelSearch - TRAIN CHAT (decoder)"
echo "============================================"

PY="$(command -v python3 || command -v python)"
if [ -z "$PY" ]; then
  echo "Python 3 not found. Install from https://www.python.org/downloads/"
  read -r -p "Press Return to close."; exit 1
fi

if [ ! -d ".venv" ]; then
  echo "[setup] creating virtual environment (.venv) ..."
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
echo "[setup] installing requirements ..."
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt

echo ""
echo "[chat] training the decoder on the full corpus ..."
echo "       (12 epochs. For a quick test: change to --limit 400 --epochs 5)"
python train_decoder.py --epochs 12

echo ""
echo "Done! Now double-click '4 - CHAT.command' to chat."
read -r -p "Press Return to close this window."
