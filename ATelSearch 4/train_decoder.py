"""
train_decoder.py - Train the from-scratch GPT decoder on the ATel corpus.

Plain-English summary
---------------------
A decoder learns by playing "predict the next word" billions of times. We give
it real telegram text and, at every position, ask it to predict the following
token; the gap between its guess and the truth (cross-entropy loss) is what it
minimizes. After training it can continue any prompt in the telegram's style.

We format each telegram as a structured example so the model learns the shape of
a telegram and can be steered at generation time:

    Subjects: optical, supernovae
    Title: <title>
    Body: <body>

so later you can prompt with "Subjects: x-ray, black hole\nTitle:" and it will
invent a plausible title + body.

Honest expectation
------------------
~1,200 short telegrams is a TINY dataset for text generation. Expect
astronomy-flavoured, telegram-shaped text that is often locally sensible but not
factually reliable -- this is a from-scratch learning model, not ChatGPT. More
data + a GPU is what closes that gap (see the README roadmap).

Usage
-----
    python train_decoder.py                      # full corpus, sensible defaults
    python train_decoder.py --limit 400 --epochs 4   # quicker first run
"""

from __future__ import annotations

import os
import sys
import json
import time
import math
import random
import argparse

import numpy as np
import torch

import data as datamod
from tokenizer import BPETokenizer, save_tokenizer
from decoder_model import GPTDecoder, DecoderConfig

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")
os.makedirs(ART, exist_ok=True)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def format_record(r):
    subj = ", ".join(r.subjects) if r.subjects else "general"
    return f"Subjects: {subj}\nTitle: {r.title}\nBody: {r.body}"


def make_examples(records, tok, block_size):
    """Tokenize each telegram into a (<=block_size+1) id sequence with bos/eos."""
    examples = []
    for r in records:
        ids = tok.encode(format_record(r), add_special=True)
        ids = ids[: block_size + 1]
        if len(ids) >= 8:
            examples.append(ids)
    return examples


def make_batch(examples, idxs, block_size, pad_id, device):
    """Build (x, y) where y is x shifted by one. Pad to the batch max length."""
    seqs = [examples[i] for i in idxs]
    maxlen = max(len(s) for s in seqs)
    maxlen = min(maxlen, block_size + 1)
    B = len(seqs)
    x = torch.full((B, maxlen - 1), pad_id, dtype=torch.long)
    y = torch.full((B, maxlen - 1), pad_id, dtype=torch.long)
    for b, s in enumerate(seqs):
        s = s[:maxlen]
        inp, tgt = s[:-1], s[1:]
        x[b, : len(inp)] = torch.tensor(inp, dtype=torch.long)
        y[b, : len(tgt)] = torch.tensor(tgt, dtype=torch.long)
    return x.to(device), y.to(device)


def main():
    ap = argparse.ArgumentParser(description="Train the ATel GPT decoder")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--num-merges", type=int, default=8000)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--d-ff", type=int, default=1536)
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[decoder] device = {device}")

    records = datamod.parse_atels(verbose=True)
    if args.limit and args.limit < len(records):
        records = records[: args.limit]
        print(f"[decoder] limited to {len(records)} telegrams")

    print(f"[decoder] training BPE tokenizer ({args.num_merges} merges) ...")
    tok = BPETokenizer(num_merges=args.num_merges).train(
        [format_record(r) for r in records], verbose=True)
    print(f"[decoder] vocab = {tok.vocab_size}")

    examples = make_examples(records, tok, args.block_size)
    total_tokens = sum(len(e) for e in examples)
    print(f"[decoder] {len(examples)} training examples, ~{total_tokens:,} tokens")

    cfg = DecoderConfig(vocab_size=tok.vocab_size, d_model=args.d_model,
                        n_heads=args.n_heads, n_layers=args.n_layers,
                        d_ff=args.d_ff, block_size=args.block_size,
                        dropout=args.dropout, pad_id=0)
    model = GPTDecoder(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[decoder] model params = {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    print(f"[decoder] training: {args.epochs} epochs, batch={args.batch_size}")
    order = list(range(len(examples)))
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(order)
        n_batches = (len(order) + args.batch_size - 1) // args.batch_size
        running = 0.0
        for bi in range(n_batches):
            idxs = order[bi * args.batch_size:(bi + 1) * args.batch_size]
            x, y = make_batch(examples, idxs, args.block_size, 0, device)
            _, loss = model(x, targets=y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += loss.item()
            if (bi + 1) % 5 == 0 or bi + 1 == n_batches:
                avg = running / (bi + 1)
                ppl = math.exp(min(20, avg))
                print(f"  epoch {epoch}/{args.epochs}  batch {bi+1}/{n_batches}"
                      f"  loss {loss.item():.3f}  avg {avg:.3f}  ppl {ppl:.1f}"
                      f"  [{time.time()-t0:4.0f}s]", flush=True)
        print(f"[decoder] epoch {epoch} done. avg loss {running/n_batches:.3f}")

    torch.save(model.state_dict(), os.path.join(ART, "decoder.pt"))
    save_tokenizer(tok, os.path.join(ART, "decoder_tokenizer.json"))
    with open(os.path.join(ART, "decoder_config.json"), "w") as f:
        json.dump({"model": cfg.to_dict(), "train": vars(args)}, f, indent=2)
    print(f"[decoder] saved decoder + tokenizer to {ART}")

    # quick sample so the run ends with something to look at
    model.eval()
    prompt = "Subjects: optical, supernovae\nTitle:"
    ids = torch.tensor([tok.encode(prompt, add_special=True)[:-1]], device=device)
    out = model.generate(ids, max_new_tokens=80, temperature=0.9, top_k=40,
                         eos_id=3)
    print("\n[decoder] sample generation:\n" + "-" * 60)
    print(tok.decode(out[0].tolist()))
    print("-" * 60)
    print(f"[decoder] ALL DONE in {time.time()-t0:.0f}s. Now run chat.py.")


if __name__ == "__main__":
    main()
