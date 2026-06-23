"""
sagemaker_train.py - Entry point that runs INSIDE the SageMaker training job.

SageMaker hands us:
  * the dataset on a local path given by env SM_CHANNEL_TRAINING
  * a place to save the model, env SM_MODEL_DIR (SageMaker tars this up to S3)

Our existing training scripts (train.py, train_decoder.py, classify.py) expect
the data in <repo>/data and write to <repo>/artifacts. So this entry point just
bridges those locations, runs the training, and copies the results into
SM_MODEL_DIR so they land in S3.

You never run this yourself -- launch_sagemaker.py starts it for you.
"""

import os
import sys
import shutil
import subprocess
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--train-classifier", type=int, default=1)
    ap.add_argument("--train-decoder", type=int, default=1)
    ap.add_argument("--decoder-epochs", type=int, default=12)
    ap.add_argument("--decoder-limit", type=int, default=0)
    args, _ = ap.parse_known_args()

    # repo root = parent of this deploy/ folder (== SageMaker source_dir /opt/ml/code)
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_channel = os.environ.get("SM_CHANNEL_TRAINING", "/opt/ml/input/data/training")
    model_dir = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")
    py = sys.executable

    # 1) place the dataset where data.py expects it
    os.makedirs(os.path.join(repo, "data"), exist_ok=True)
    for fn in ("Atels_text.txt", "Processed_Atels.csv"):
        src = os.path.join(data_channel, fn)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(repo, "data", fn))
            print(f"[sm] staged data: {fn}")

    def run(cmd):
        print("[sm] $", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=repo, check=True)

    # 2) train the encoder (and corpus embeddings)
    run([py, "train.py", "--epochs", str(args.epochs), "--limit", str(args.limit)])

    # 3) train the classifier head
    if args.train_classifier:
        run([py, "classify.py", "--train"])

    # 4) train the decoder
    if args.train_decoder:
        run([py, "train_decoder.py",
             "--epochs", str(args.decoder_epochs),
             "--limit", str(args.decoder_limit)])

    # 5) copy all artifacts into SM_MODEL_DIR -> SageMaker uploads to S3
    art = os.path.join(repo, "artifacts")
    os.makedirs(model_dir, exist_ok=True)
    for fn in os.listdir(art):
        s = os.path.join(art, fn)
        if os.path.isfile(s):
            shutil.copy(s, os.path.join(model_dir, fn))
            print(f"[sm] saved artifact: {fn}")
    print("[sm] training complete; artifacts handed to SageMaker.")


if __name__ == "__main__":
    main()
