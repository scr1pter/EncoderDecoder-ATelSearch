"""
train.py - Train the dual-encoder with contrastive InfoNCE loss.

Plain-English summary
---------------------
We want a model where a short QUERY and the matching telegram BODY end up with
similar embeddings, while non-matching pairs end up dissimilar.

We build positive pairs for free from the data (see data.py): title<->body,
subjects<->body, first-sentence<->rest. For each batch of N pairs we encode all
the queries and all the docs, then build an N x N similarity matrix. The CORRECT
match for query i is doc i (the diagonal). Everything else in the batch is a
"negative" example -- these are the "in-batch negatives". InfoNCE loss is just
cross-entropy that pushes the diagonal up and the rest down.

We share ONE encoder for both queries and docs (a "bi-encoder"); this is simple,
memory-light, and works well for semantic search.

Usage
-----
    python train.py                       # full corpus, sensible defaults
    python train.py --limit 300 --epochs 3   # quick CPU run for a first try
    python train.py --tokenizer word         # use the word-level tokenizer
    python train.py --epochs 8 --batch-size 32 --d-model 256

Outputs (in ./artifacts):
    encoder.pt        trained weights
    tokenizer.json    the trained tokenizer
    config.json       model + training config
    corpus_emb.npy    pre-computed embedding for every telegram (fast search)
    corpus_meta.json  metadata aligned with corpus_emb rows
"""

from __future__ import annotations

import os
import sys
import json
import time
import argparse
import random

import numpy as np
import torch
import torch.nn.functional as F

import data as datamod
from tokenizer import build_tokenizer, save_tokenizer, BPETokenizer
from model import EncoderModel, ModelConfig, collate

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")
os.makedirs(ART, exist_ok=True)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def info_nce_loss(q_emb, d_emb, temperature: float):
    """q_emb, d_emb: (B, dim) L2-normalized. Returns scalar InfoNCE loss.

    Symmetric: query->doc and doc->query. Diagonal = correct matches.
    """
    logits = q_emb @ d_emb.t() / temperature        # (B, B)
    targets = torch.arange(q_emb.size(0), device=q_emb.device)
    loss_q = F.cross_entropy(logits, targets)
    loss_d = F.cross_entropy(logits.t(), targets)
    return 0.5 * (loss_q + loss_d)


def batched(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def embed_texts(model, tok, texts, max_len, batch_size, device, pad_id):
    """Encode a list of texts into an (N, dim) numpy array. Eval mode."""
    model.eval()
    out = []
    with torch.no_grad():
        for chunk in batched(texts, batch_size):
            ids = [tok.encode(t) for t in chunk]
            batch = collate(ids, max_len=max_len, pad_id=pad_id, device=device)
            emb = model(batch).cpu().numpy()
            out.append(emb)
    return np.concatenate(out, axis=0) if out else np.zeros((0, model.cfg.d_model))


def main():
    ap = argparse.ArgumentParser(description="Train ATelSearch dual-encoder")
    ap.add_argument("--limit", type=int, default=0,
                    help="use only the first N telegrams (0 = all)")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--temperature", type=float, default=0.05)
    ap.add_argument("--tokenizer", choices=["bpe", "word"], default="bpe")
    ap.add_argument("--num-merges", type=int, default=8000)
    ap.add_argument("--max-vocab", type=int, default=30000)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--d-ff", type=int, default=1024)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-frac", type=float, default=0.1)
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train] device = {device}")

    # --- 1) Load + parse data ----------------------------------------------
    records = datamod.parse_atels(verbose=True)
    if args.limit and args.limit < len(records):
        records = records[: args.limit]
        print(f"[train] limited to {len(records)} telegrams (--limit)")

    train_recs, test_recs = datamod.train_test_split(
        records, test_frac=args.test_frac, seed=args.seed)
    print(f"[train] {len(train_recs)} train / {len(test_recs)} test telegrams")

    pairs = datamod.build_pairs(train_recs)
    print(f"[train] {len(pairs)} positive pairs")
    if not pairs:
        print("[train] no pairs to train on; aborting.")
        sys.exit(1)

    # --- 2) Train tokenizer on the training bodies + titles ----------------
    print(f"[train] training {args.tokenizer} tokenizer ...")
    tok_corpus = [r.body for r in train_recs] + [r.title for r in train_recs]
    tok = build_tokenizer(args.tokenizer, num_merges=args.num_merges,
                          max_vocab=args.max_vocab)
    if isinstance(tok, BPETokenizer):
        tok.train(tok_corpus, verbose=True)
    else:
        tok.train(tok_corpus)
    print(f"[train] tokenizer vocab size = {tok.vocab_size}")

    # --- 3) Build the model -------------------------------------------------
    cfg = ModelConfig(
        vocab_size=tok.vocab_size, d_model=args.d_model, n_heads=args.n_heads,
        n_layers=args.n_layers, d_ff=args.d_ff, max_len=args.max_len,
        dropout=args.dropout, pad_id=0)
    model = EncoderModel(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] model params = {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    # --- 4) Training loop ---------------------------------------------------
    print(f"[train] starting training: {args.epochs} epochs, "
          f"batch={args.batch_size}, lr={args.lr}, temp={args.temperature}")
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(pairs)
        n_batches = (len(pairs) + args.batch_size - 1) // args.batch_size
        running = 0.0
        for bi, batch in enumerate(batched(pairs, args.batch_size), start=1):
            q_ids = [tok.encode(p["query"]) for p in batch]
            d_ids = [tok.encode(p["doc"]) for p in batch]
            q = collate(q_ids, max_len=args.max_len, pad_id=0, device=device)
            d = collate(d_ids, max_len=args.max_len, pad_id=0, device=device)

            q_emb = model(q)
            d_emb = model(d)
            loss = info_nce_loss(q_emb, d_emb, args.temperature)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            running += loss.item()
            # Intra-epoch progress so it never looks frozen.
            if bi % 5 == 0 or bi == n_batches:
                avg = running / bi
                pct = 100.0 * bi / n_batches
                elapsed = time.time() - t0
                print(f"  epoch {epoch}/{args.epochs}  "
                      f"batch {bi}/{n_batches} ({pct:4.0f}%)  "
                      f"loss {loss.item():.4f}  avg {avg:.4f}  "
                      f"[{elapsed:5.0f}s]", flush=True)
        print(f"[train] epoch {epoch} done. avg loss = {running / n_batches:.4f}")

    # --- 5) Save model + tokenizer + config --------------------------------
    torch.save(model.state_dict(), os.path.join(ART, "encoder.pt"))
    save_tokenizer(tok, os.path.join(ART, "tokenizer.json"))
    with open(os.path.join(ART, "config.json"), "w") as f:
        json.dump({"model": cfg.to_dict(),
                   "train": vars(args),
                   "tokenizer_kind": tok.kind}, f, indent=2)
    print(f"[train] saved model + tokenizer to {ART}")

    # --- 6) Pre-compute corpus embeddings (search starts instantly) --------
    print("[train] embedding the full corpus for fast search ...")
    all_records = records  # the (possibly limited) corpus we trained against
    bodies = [r.body for r in all_records]
    emb = embed_texts(model, tok, bodies, args.max_len, args.batch_size,
                      device, pad_id=0)
    np.save(os.path.join(ART, "corpus_emb.npy"), emb.astype(np.float32))
    meta = [{
        "number": r.number, "num_int": r.num_int, "title": r.title,
        "authors": r.authors, "date": r.date, "date_iso": r.date_iso,
        "subjects": r.subjects, "url": r.url,
        "body": r.body[:600],  # store a snippet for display
        "is_test": r in test_recs,
    } for r in all_records]
    with open(os.path.join(ART, "corpus_meta.json"), "w") as f:
        json.dump(meta, f)
    print(f"[train] saved {emb.shape[0]} corpus embeddings "
          f"(dim={emb.shape[1]}) to artifacts/corpus_emb.npy")
    print(f"[train] ALL DONE in {time.time() - t0:.0f}s. "
          f"Now run search.py / classify.py / similar.py / eval.py.")


if __name__ == "__main__":
    main()
