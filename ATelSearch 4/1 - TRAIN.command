#!/bin/bash
# Double-click this on a Mac to TRAIN the model.
# It sets up a local Python environment the first time, then trains a small,
# CPU-friendly model so your first run finishes quickly.

cd "$(dirname "$0")" || exit 1
echo "============================================"
echo "  ATelSearch - TRAIN"
echo "============================================"

# Pick python3 if available.
PY="$(command -v python3 || command -v python)"
if [ -z "$PY" ]; then
  echo "Python 3 was not found. Install it from https://www.python.org/downloads/ and try again."
  read -r -p "Press Return to close."
  exit 1
fi

# Create a virtual environment on first run.
if [ ! -d ".venv" ]; then
  echo "[setup] creating virtual environment (.venv) ..."
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

echo "[setup] installing requirements (first time can take a few minutes) ..."
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt

echo ""
echo "[train] starting a full-corpus, LARGER-model training run ..."
echo "        (1200 telegrams; 6 layers, 384-dim, 8 epochs, batch 64 -> ~11M params.)"
echo "        (Better results, but slower on a laptop. A GPU/cloud is ideal here.)"
echo "        (For a quick test instead, change to: --limit 300 --epochs 3 --d-model 256 --n-layers 4 --batch-size 32)"
python train.py --limit 1200 --epochs 8 --batch-size 64 \
  --d-model 384 --n-heads 6 --n-layers 6 --d-ff 1024 --max-len 256 --num-merges 8000

echo ""
echo "[train] training the subject classifier head ..."
python classify.py --train

echo ""
echo "Done! Now double-click '2 - SEARCH.command' to search."
read -r -p "Press Return to close this window."
