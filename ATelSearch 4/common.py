"""
common.py - Shared helpers for loading the trained model and corpus, encoding
queries, and applying subject/date filters. Used by search.py, similar.py,
classify.py and eval.py so they all behave consistently.
"""

from __future__ import annotations

import os
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")


def artifacts_exist() -> bool:
    need = ["encoder.pt", "tokenizer.json", "config.json",
            "corpus_emb.npy", "corpus_meta.json"]
    return all(os.path.exists(os.path.join(ART, f)) for f in need)


def load_bundle(device: str = None):
    """Load model, tokenizer, config, corpus embeddings + metadata.

    Returns a dict with keys: model, tok, cfg, emb, meta, device.
    Imports torch lazily so non-search tools don't require it.
    """
    import torch
    from tokenizer import load_tokenizer
    from model import EncoderModel, ModelConfig

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    with open(os.path.join(ART, "config.json")) as f:
        conf = json.load(f)
    cfg = ModelConfig(**conf["model"])

    model = EncoderModel(cfg).to(device)
    state = torch.load(os.path.join(ART, "encoder.pt"), map_location=device)
    model.load_state_dict(state)
    model.eval()

    tok = load_tokenizer(os.path.join(ART, "tokenizer.json"))
    emb = np.load(os.path.join(ART, "corpus_emb.npy"))
    with open(os.path.join(ART, "corpus_meta.json")) as f:
        meta = json.load(f)
    return {"model": model, "tok": tok, "cfg": cfg,
            "emb": emb, "meta": meta, "device": device}


def encode_query(bundle, text: str) -> np.ndarray:
    """Encode one text into a (dim,) L2-normalized numpy vector."""
    import torch
    from model import collate
    model, tok, cfg = bundle["model"], bundle["tok"], bundle["cfg"]
    ids = [tok.encode(text)]
    batch = collate(ids, max_len=cfg.max_len, pad_id=cfg.pad_id,
                    device=bundle["device"])
    with torch.no_grad():
        vec = model(batch).cpu().numpy()[0]
    return vec


def filter_indices(meta, subject: str = None, date_from: str = None,
                   date_to: str = None):
    """Return the set of corpus row indices that pass the given filters.

    subject   : case-insensitive substring match against a record's tags
    date_from : ISO 'YYYY-MM-DD' lower bound (inclusive)
    date_to   : ISO 'YYYY-MM-DD' upper bound (inclusive)
    """
    keep = []
    subj = subject.lower() if subject else None
    for i, m in enumerate(meta):
        if subj:
            tags = " ".join(m.get("subjects", [])).lower()
            if subj not in tags:
                continue
        diso = m.get("date_iso")
        if date_from and (not diso or diso < date_from):
            continue
        if date_to and (not diso or diso > date_to):
            continue
        keep.append(i)
    return keep


def rank(query_vec: np.ndarray, emb: np.ndarray, allowed=None, top_k: int = 10,
         exclude=None):
    """Cosine-similarity ranking. Embeddings are already L2-normalized, so a
    dot product equals cosine similarity. Returns list of (index, score).
    """
    scores = emb @ query_vec               # (N,)
    n = scores.shape[0]
    mask = np.full(n, -1e9, dtype=np.float32)
    idxs = range(n) if allowed is None else allowed
    for i in idxs:
        mask[i] = scores[i]
    if exclude is not None:
        for i in exclude:
            mask[i] = -1e9
    order = np.argsort(-mask)[:top_k]
    return [(int(i), float(scores[i])) for i in order if mask[i] > -1e8]


def format_hit(m, score, rank_i=None):
    prefix = f"{rank_i:2d}. " if rank_i is not None else ""
    tags = ", ".join(m.get("subjects", []))
    line1 = f"{prefix}[{score:.3f}] {m['number']}  ({m.get('date_iso') or '?'})"
    line2 = f"      {m['title']}"
    line3 = f"      subjects: {tags}"
    line4 = f"      {m['url']}"
    return "\n".join([line1, line2, line3, line4])
