"""
_verify_numpy.py - Architecture & plumbing check that needs NO torch.

It re-implements the SAME forward pass as model.py in plain numpy (random
weights) and asserts the structural invariants that must hold regardless of
training:
  * output is (B, d_model) and L2-normalized (norm == 1),
  * attention weights are a valid probability distribution (rows sum to 1),
  * masked mean pooling truly ignores <pad> (padding a sequence does not change
    its embedding),
  * the retrieval ranking + subject/date filters in common.py behave correctly.

This is a math/plumbing sanity check; the real model is the PyTorch one in
model.py (validated separately by selftest.py once torch is installed).
"""
import math
import numpy as np

import data as datamod
from tokenizer import BPETokenizer
import common

rng = np.random.default_rng(0)


def layernorm(x, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps)


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


class NPEncoder:
    """Numpy mirror of model.EncoderModel (same shapes/ops, random weights)."""
    def __init__(self, vocab, d_model=64, n_heads=4, n_layers=2, d_ff=128,
                 max_len=128, pad_id=0):
        self.d = d_model; self.h = n_heads; self.dh = d_model // n_heads
        self.L = n_layers; self.pad = pad_id; self.max_len = max_len
        s = 0.02
        self.emb = rng.normal(0, s, (vocab, d_model))
        self.pe = self._pos_enc(max_len, d_model)
        self.attn_rows_ok = True
        self.blocks = []
        for _ in range(n_layers):
            self.blocks.append({
                "Wq": rng.normal(0, s, (d_model, d_model)),
                "Wk": rng.normal(0, s, (d_model, d_model)),
                "Wv": rng.normal(0, s, (d_model, d_model)),
                "Wo": rng.normal(0, s, (d_model, d_model)),
                "W1": rng.normal(0, s, (d_model, d_ff)),
                "W2": rng.normal(0, s, (d_ff, d_model)),
            })

    @staticmethod
    def _pos_enc(max_len, d):
        pe = np.zeros((max_len, d))
        pos = np.arange(max_len)[:, None]
        div = np.exp(np.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2] = np.sin(pos * div)
        pe[:, 1::2] = np.cos(pos * div)
        return pe

    def _attn(self, x, pad_mask, blk):
        B, T, d = x.shape
        q = (x @ blk["Wq"]).reshape(B, T, self.h, self.dh).transpose(0, 2, 1, 3)
        k = (x @ blk["Wk"]).reshape(B, T, self.h, self.dh).transpose(0, 2, 1, 3)
        v = (x @ blk["Wv"]).reshape(B, T, self.h, self.dh).transpose(0, 2, 1, 3)
        scores = q @ k.transpose(0, 1, 3, 2) / math.sqrt(self.dh)
        scores = np.where(pad_mask[:, None, None, :], -1e9, scores)
        attn = softmax(scores, axis=-1)
        # invariant: each attention row sums to 1
        if not np.allclose(attn.sum(-1), 1.0, atol=1e-5):
            self.attn_rows_ok = False
        ctx = (attn @ v).transpose(0, 2, 1, 3).reshape(B, T, d)
        return ctx @ blk["Wo"]

    def forward(self, ids):
        ids = np.asarray(ids)
        pad_mask = (ids == self.pad)
        x = self.emb[ids] * math.sqrt(self.d)
        x = x + self.pe[None, :x.shape[1]]
        for blk in self.blocks:
            x = x + self._attn(layernorm(x), pad_mask, blk)
            h = np.maximum(0, layernorm(x) @ blk["W1"])  # relu stand-in
            x = x + h @ blk["W2"]
        x = layernorm(x)
        keep = (~pad_mask)[:, :, None].astype(float)
        pooled = (x * keep).sum(1) / np.clip(keep.sum(1), 1e-6, None)
        norm = np.linalg.norm(pooled, axis=-1, keepdims=True)
        return pooled / np.clip(norm, 1e-9, None)


def collate(list_ids, max_len, pad=0):
    trimmed = [i[:max_len] for i in list_ids]
    T = max(len(i) for i in trimmed)
    out = np.full((len(trimmed), T), pad, dtype=int)
    for r, i in enumerate(trimmed):
        out[r, :len(i)] = i
    return out


def main():
    print("[verify] parsing real ATel data ...")
    recs = datamod.parse_atels()[:60]
    tok = BPETokenizer(num_merges=400).train([r.body for r in recs])
    enc = NPEncoder(tok.vocab_size)

    ids = collate([tok.encode(recs[0].body), tok.encode(recs[1].body)], 128)
    emb = enc.forward(ids)
    norms = np.linalg.norm(emb, axis=-1)
    assert emb.shape == (2, 64), emb.shape
    assert np.allclose(norms, 1.0, atol=1e-5), norms
    assert enc.attn_rows_ok, "attention rows must sum to 1"
    print(f"[verify] output shape {emb.shape}, norms {norms.round(5).tolist()} -> OK")
    print("[verify] attention is a valid distribution -> OK")

    # pad-invariance: append pad tokens; pooled embedding must be unchanged
    one = tok.encode(recs[0].body)
    a = enc.forward(collate([one], 128))
    b = enc.forward(collate([one + [0, 0, 0, 0, 0]], 128))
    assert np.allclose(a, b, atol=1e-5), "masked mean pooling leaks pad tokens!"
    print("[verify] masked mean pooling ignores <pad> -> OK")

    # retrieval mechanics: build a tiny corpus, check rank() + filters
    corpus = enc.forward(collate([tok.encode(r.body) for r in recs], 128))
    meta = [{"num_int": r.num_int, "subjects": r.subjects,
             "date_iso": r.date_iso} for r in recs]
    q = corpus[3]
    hits = common.rank(q, corpus, top_k=3)
    assert hits[0][0] == 3 and abs(hits[0][1] - 1.0) < 1e-4, hits[0]
    print(f"[verify] rank(): a telegram is its own #1 match (score {hits[0][1]:.4f}) -> OK")

    keep = common.filter_indices(meta, subject="optical")
    assert all("optical" in " ".join(meta[i]["subjects"]).lower() for i in keep)
    print(f"[verify] subject filter: {len(keep)}/{len(meta)} match 'optical' -> OK")

    keep2 = common.filter_indices(meta, date_from="2017-01-01", date_to="2017-12-31")
    assert all(meta[i]["date_iso"][:4] == "2017" for i in keep2 if meta[i]["date_iso"])
    print(f"[verify] date filter 2017: {len(keep2)} match -> OK")

    print("\n[verify] ALL NUMPY CHECKS PASSED "
          "(architecture math + retrieval plumbing are correct).")


if __name__ == "__main__":
    main()
