"""
eval.py - Prove the search works with real numbers (not just eyeballing).

Search metric
-------------
We use the HELD-OUT telegrams (flagged is_test, never seen during training).
For each one we use its TITLE as a query and check where its own BODY lands in
the ranked corpus:

  * Recall@k : fraction of queries whose correct telegram is in the top k.
  * MRR      : Mean Reciprocal Rank -- average of 1/(rank of correct answer).
               1.0 is perfect (always rank 1); higher is better.

We also report the same using the Subjects tags as the query, which is a harder,
more "semantic" test (the query shares almost no literal words with the body).

Classification metric
----------------------
Re-runs the held-out classification report from classify.py (micro/macro-F1,
subset accuracy) if a classifier head has been trained.

Usage
-----
    python eval.py
    python eval.py --k 1 5 10 20
"""

from __future__ import annotations

import argparse
import sys
import numpy as np

import common


def eval_search(bundle, query_kind="title", ks=(1, 5, 10)):
    meta, emb = bundle["meta"], bundle["emb"]
    test_rows = [i for i, m in enumerate(meta) if m.get("is_test")]
    if not test_rows:
        print("  (no held-out telegrams flagged; retrain to enable search eval)")
        return None

    ranks = []
    for i in test_rows:
        m = meta[i]
        if query_kind == "title":
            q = m["title"]
        else:
            q = " ".join(m.get("subjects", []))
        if not q.strip():
            continue
        qv = common.encode_query(bundle, q)
        scores = emb @ qv                       # (N,)
        # rank of the correct telegram (row i): 1 + number of higher scores.
        rank = int((scores > scores[i]).sum()) + 1
        ranks.append(rank)

    ranks = np.array(ranks)
    n = len(ranks)
    mrr = float((1.0 / ranks).mean())
    print(f"\n[eval] search by {query_kind}: {n} held-out queries")
    for k in ks:
        recall = float((ranks <= k).mean())
        print(f"   Recall@{k:<3d}: {recall:.3f}")
    print(f"   MRR      : {mrr:.3f}")
    print(f"   median rank: {int(np.median(ranks))}  (out of {emb.shape[0]})")
    return {"n": n, "mrr": mrr,
            "recall": {k: float((ranks <= k).mean()) for k in ks}}


def eval_classification(bundle):
    import classify
    head, tags = classify._load_head()
    if head is None:
        print("\n[eval] classification: no head trained "
              "(run: python classify.py --train)")
        return
    print("\n[eval] classification (held-out):")
    # Re-derive metrics directly here for a compact report.
    import torch
    meta = bundle["meta"]
    tag_to_i = {t: j for j, t in enumerate(tags)}
    test_idx = [i for i, m in enumerate(meta) if m.get("is_test")]
    X = bundle["emb"][test_idx]
    Y = np.zeros((len(test_idx), len(tags)), dtype=np.float32)
    for r, i in enumerate(test_idx):
        for t in meta[i].get("subjects", []):
            if t in tag_to_i:
                Y[r, tag_to_i[t]] = 1.0
    with torch.no_grad():
        pred = (torch.sigmoid(head(torch.tensor(X))) >= 0.5).float().numpy()
    tp = (pred * Y).sum(); fp = (pred * (1 - Y)).sum(); fn = ((1 - pred) * Y).sum()
    p = tp / (tp + fp + 1e-9); r = tp / (tp + fn + 1e-9)
    micro_f1 = 2 * p * r / (p + r + 1e-9)
    subset = float((pred == Y).all(axis=1).mean())
    print(f"   micro-F1        : {micro_f1:.3f}")
    print(f"   subset accuracy : {subset:.3f}")


def main():
    ap = argparse.ArgumentParser(description="Evaluate ATelSearch")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 5, 10])
    args = ap.parse_args()

    if not common.artifacts_exist():
        print("No trained model found. Train first:  python train.py --limit 300 --epochs 3")
        sys.exit(1)

    print("Loading model + corpus ...")
    bundle = common.load_bundle()
    print(f"{len(bundle['meta'])} telegrams indexed on {bundle['device']}.")

    eval_search(bundle, "title", ks=tuple(args.k))
    eval_search(bundle, "subjects", ks=tuple(args.k))
    eval_classification(bundle)


if __name__ == "__main__":
    main()
