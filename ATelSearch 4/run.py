"""
run.py - One command to rule them all.

If no trained model exists yet, it trains a small CPU-friendly model first
(so the very first run just works), then drops you into the interactive
semantic-search prompt.

Usage
-----
    python run.py                     # train-if-needed (small), then search
    python run.py --full              # train on the full corpus if not trained
    python run.py --retrain           # force a fresh train

Flags after --train-args are passed straight to train.py, e.g.:
    python run.py --retrain --train-args --limit 500 --epochs 5
"""

from __future__ import annotations

import os
import sys
import subprocess

import common

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def train(extra_args):
    cmd = [PY, os.path.join(HERE, "train.py")] + extra_args
    print("[run] training:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    argv = sys.argv[1:]
    retrain = "--retrain" in argv
    full = "--full" in argv
    train_args = []
    if "--train-args" in argv:
        train_args = argv[argv.index("--train-args") + 1:]

    if retrain or not common.artifacts_exist():
        if train_args:
            args = train_args
        elif full:
            args = ["--epochs", "6"]
        else:
            # Full corpus (~1200 telegrams), larger model for better results.
            args = ["--limit", "1200", "--epochs", "8", "--batch-size", "64",
                    "--d-model", "384", "--n-heads", "6", "--n-layers", "6",
                    "--d-ff", "1024", "--max-len", "256", "--num-merges", "8000"]
        train(args)
    else:
        print("[run] found a trained model in artifacts/ -- skipping training.")
        print("[run] (use --retrain to train again.)")

    # Hand off to interactive search.
    print("\n[run] launching interactive search ...\n")
    os.execv(PY, [PY, os.path.join(HERE, "search.py")])


if __name__ == "__main__":
    main()
