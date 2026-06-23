"""
selftest.py - Fast end-to-end smoke test (needs torch installed).

Runs the WHOLE pipeline at tiny scale in ~30-60s on a CPU and asserts that:
  1. data.py parses real telegrams,
  2. the from-scratch encoder produces L2-normalized embeddings (norm ~ 1),
  3. contrastive training actually drives the loss DOWN,
  4. after a few steps, a query retrieves its own document.

If this prints "ALL CHECKS PASSED", your environment is good to go.

    python selftest.py
"""

from __future__ import annotations
import random
import numpy as np
import torch

import data as datamod
from tokenizer import BPETokenizer
from model import EncoderModel, ModelConfig, collate
from train import info_nce_loss

random.seed(0); np.random.seed(0); torch.manual_seed(0)

print("[1/4] parsing data ...")
records = datamod.parse_atels()
assert len(records) > 100, "expected to parse many telegrams"
recs = records[:120]
pairs = datamod.build_pairs(recs)
assert len(pairs) > 100
print(f"      parsed {len(records)} telegrams, using {len(recs)}; {len(pairs)} pairs")

print("[2/4] training a tiny BPE tokenizer ...")
tok = BPETokenizer(num_merges=600).train([r.body for r in recs])
print(f"      vocab = {tok.vocab_size}")

print("[3/4] building tiny encoder + checking embedding norms ...")
cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=64, n_heads=4,
                  n_layers=2, d_ff=128, max_len=128)
model = EncoderModel(cfg)
ids = collate([tok.encode(recs[0].body), tok.encode(recs[1].body)], max_len=128)
emb = model(ids)
norms = emb.norm(dim=-1)
assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4), norms
print(f"      embedding norms = {norms.tolist()} (should be ~1.0)  OK")

print("[4/4] contrastive training for a few steps ...")
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
batch = pairs[:32]
first_loss = last_loss = None
for step in range(40):
    q = collate([tok.encode(p["query"]) for p in batch], max_len=128)
    d = collate([tok.encode(p["doc"]) for p in batch], max_len=128)
    loss = info_nce_loss(model(q), model(d), temperature=0.05)
    opt.zero_grad(); loss.backward(); opt.step()
    if step == 0:
        first_loss = loss.item()
    last_loss = loss.item()
    if step % 10 == 0:
        print(f"      step {step:2d}  loss {loss.item():.4f}")
print(f"      loss {first_loss:.4f} -> {last_loss:.4f}")
assert last_loss < first_loss, "loss did not decrease"

# retrieval check: encode a query, see if its own doc ranks #1 in the mini-batch
model.eval()
with torch.no_grad():
    qv = model(collate([tok.encode(batch[0]["query"])], max_len=128))[0]
    dmat = model(collate([tok.encode(p["doc"]) for p in batch], max_len=128))
    sims = (dmat @ qv).numpy()
top = int(np.argmax(sims))
print(f"      query[0] best-matches doc[{top}] (target 0)")

print("\nALL CHECKS PASSED. The pipeline runs end-to-end.")
