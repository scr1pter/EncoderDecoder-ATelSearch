"""
classify.py - Predict a telegram's Subject tags from its text.

How it works
------------
The trained encoder already turns any telegram into a meaningful embedding. We
FREEZE that encoder and train only a tiny linear "head" on top:

    body text --(frozen encoder)--> embedding --(small nn.Linear)--> tag scores

This is a multi-label problem (a telegram can be Optical AND Supernovae AND
Transient at once), so we use a sigmoid per tag and BCE loss. We keep the most
common tags (so each has enough examples to learn from).

Two modes
---------
    python classify.py --train            # train the head + report accuracy
    python classify.py --text "We detect a bright X-ray outburst ..."
    python classify.py --number 12340     # predict tags for an existing telegram

The held-out evaluation reports micro-F1, macro-F1, and subset (exact-match)
accuracy so you can prove it works, not just eyeball it.
"""

from __future__ import annotations

import os
import sys
import json
import argparse
import collections

import numpy as np

import common

ART = common.ART
HEAD_PATH = os.path.join(ART, "classifier_head.pt")
TAGS_PATH = os.path.join(ART, "classifier_tags.json")


def _embed_all(bundle, texts, batch_size=32):
    """Embed a list of texts with the frozen encoder -> (N, dim) numpy."""
    import torch
    from model import collate
    model, tok, cfg = bundle["model"], bundle["tok"], bundle["cfg"]
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            chunk = texts[i:i + batch_size]
            ids = [tok.encode(t) for t in chunk]
            batch = collate(ids, max_len=cfg.max_len, pad_id=cfg.pad_id,
                            device=bundle["device"])
            out.append(model(batch).cpu().numpy())
    return np.concatenate(out, axis=0)


def _select_tags(meta, min_count=15):
    counter = collections.Counter()
    for m in meta:
        counter.update(m.get("subjects", []))
    tags = [t for t, c in counter.most_common() if c >= min_count]
    return tags


def train_head(bundle, epochs=120, lr=0.05, min_count=15):
    import torch
    import torch.nn as nn

    meta = bundle["meta"]
    tags = _select_tags(meta, min_count=min_count)
    if not tags:
        print("Not enough labeled data to train a classifier.")
        return
    tag_to_i = {t: i for i, t in enumerate(tags)}
    print(f"[classify] {len(tags)} target tags (min_count={min_count}): "
          f"{', '.join(tags)}")

    # We already have body embeddings in the corpus matrix (same order as meta).
    X = bundle["emb"].astype(np.float32)
    Y = np.zeros((len(meta), len(tags)), dtype=np.float32)
    for i, m in enumerate(meta):
        for t in m.get("subjects", []):
            if t in tag_to_i:
                Y[i, tag_to_i[t]] = 1.0

    train_idx = [i for i, m in enumerate(meta) if not m.get("is_test")]
    test_idx = [i for i, m in enumerate(meta) if m.get("is_test")]
    if not test_idx:  # fallback if no split flagged
        split = int(0.9 * len(meta))
        train_idx, test_idx = list(range(split)), list(range(split, len(meta)))
    print(f"[classify] train={len(train_idx)}  test={len(test_idx)}")

    Xtr = torch.tensor(X[train_idx]); Ytr = torch.tensor(Y[train_idx])
    Xte = torch.tensor(X[test_idx]);  Yte = torch.tensor(Y[test_idx])

    dim = X.shape[1]
    head = nn.Linear(dim, len(tags))
    # pos_weight handles tag imbalance (rare tags get up-weighted).
    pos = Ytr.sum(0).clamp(min=1.0)
    neg = (Ytr.shape[0] - pos).clamp(min=1.0)
    pos_weight = (neg / pos).clamp(max=20.0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=1e-4)

    for ep in range(1, epochs + 1):
        head.train()
        opt.zero_grad()
        logits = head(Xtr)
        loss = loss_fn(logits, Ytr)
        loss.backward()
        opt.step()
        if ep % 20 == 0 or ep == 1:
            print(f"  epoch {ep:3d}/{epochs}  loss {loss.item():.4f}", flush=True)

    # ---- evaluate ----
    head.eval()
    with torch.no_grad():
        pred = (torch.sigmoid(head(Xte)) >= 0.5).float().numpy()
    gold = Yte.numpy()

    tp = (pred * gold).sum()
    fp = (pred * (1 - gold)).sum()
    fn = ((1 - pred) * gold).sum()
    micro_p = tp / (tp + fp + 1e-9)
    micro_r = tp / (tp + fn + 1e-9)
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r + 1e-9)

    f1s = []
    for j in range(len(tags)):
        p, g = pred[:, j], gold[:, j]
        tpj = (p * g).sum(); fpj = (p * (1 - g)).sum(); fnj = ((1 - p) * g).sum()
        pr = tpj / (tpj + fpj + 1e-9); rc = tpj / (tpj + fnj + 1e-9)
        f1s.append(2 * pr * rc / (pr + rc + 1e-9))
    macro_f1 = float(np.mean(f1s))
    subset_acc = float((pred == gold).all(axis=1).mean())
    hamming = float((pred == gold).mean())

    print("\n[classify] === held-out results ===")
    print(f"  micro-F1        : {micro_f1:.3f}")
    print(f"  macro-F1        : {macro_f1:.3f}")
    print(f"  subset accuracy : {subset_acc:.3f}  (all tags exactly right)")
    print(f"  hamming accuracy: {hamming:.3f}  (per-tag correct)")
    print("  per-tag F1:")
    for t, f1 in sorted(zip(tags, f1s), key=lambda x: -x[1]):
        print(f"    {t:24s} {f1:.3f}")

    # ---- save ----
    import torch as _t
    _t.save(head.state_dict(), HEAD_PATH)
    with open(TAGS_PATH, "w") as f:
        json.dump({"tags": tags, "dim": dim}, f)
    print(f"\n[classify] saved head to {HEAD_PATH}")


def _load_head():
    import torch
    import torch.nn as nn
    if not (os.path.exists(HEAD_PATH) and os.path.exists(TAGS_PATH)):
        return None, None
    with open(TAGS_PATH) as f:
        info = json.load(f)
    head = nn.Linear(info["dim"], len(info["tags"]))
    head.load_state_dict(torch.load(HEAD_PATH, map_location="cpu"))
    head.eval()
    return head, info["tags"]


def predict_text(bundle, text, threshold=0.5, top=6):
    import torch
    head, tags = _load_head()
    if head is None:
        print("No classifier head found. Train it first: python classify.py --train")
        return
    emb = _embed_all(bundle, [text])
    with torch.no_grad():
        probs = torch.sigmoid(head(torch.tensor(emb)))[0].numpy()
    ranked = sorted(zip(tags, probs), key=lambda x: -x[1])
    print("\nPredicted subjects:")
    chosen = [t for t, p in ranked if p >= threshold]
    if not chosen:
        chosen = [ranked[0][0]]
    print("  ->", ", ".join(chosen))
    print("  scores:")
    for t, p in ranked[:top]:
        mark = "*" if p >= threshold else " "
        print(f"    {mark} {t:24s} {p:.3f}")


def main():
    ap = argparse.ArgumentParser(description="Subject-tag classification")
    ap.add_argument("--train", action="store_true", help="train the head")
    ap.add_argument("--text", type=str, default=None, help="predict tags for text")
    ap.add_argument("--number", type=str, default=None, help="predict for an ATel #")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--min-count", type=int, default=15)
    args = ap.parse_args()

    if not common.artifacts_exist():
        print("No trained model found. Train first:  python train.py --limit 300 --epochs 3")
        sys.exit(1)

    bundle = common.load_bundle()

    if args.train:
        train_head(bundle, epochs=args.epochs, min_count=args.min_count)
        return
    if args.text:
        predict_text(bundle, args.text)
        return
    if args.number:
        import re
        num = int(re.sub(r"\D", "", args.number))
        rec = next((m for m in bundle["meta"] if m["num_int"] == num), None)
        if not rec:
            print(f"ATEL #{num} not in corpus.")
            return
        print(f"{rec['number']}: {rec['title']}")
        print(f"actual subjects: {', '.join(rec.get('subjects', []))}")
        predict_text(bundle, rec["body"])
        return

    # default: train then show a demo prediction
    train_head(bundle, epochs=args.epochs, min_count=args.min_count)


if __name__ == "__main__":
    main()
