"""
model.py - An encoder Transformer written FROM SCRATCH.

What's "from scratch" here?
---------------------------
We do NOT use torch.nn.Transformer, BERT, GPT, or any pretrained weights. We
hand-write every piece using only basic PyTorch building blocks:
    nn.Linear      (a matrix multiply + bias)
    nn.Embedding   (a lookup table: token id -> vector)
    nn.LayerNorm   (normalizes a vector so training is stable)
    nn.Dropout

Attention, multi-head attention, the sinusoidal positional encoding, and the
encoder blocks are all implemented by us below.

The big picture (what this model does)
--------------------------------------
1. Token embedding   : each word-piece id becomes a learned vector.
2. Positional encoding: we add a fixed "where am I in the sentence" signal so
   the model knows word order (attention itself is order-blind).
3. Encoder blocks    : each block lets every token "look at" every other token
   (self-attention), then passes the result through a small feed-forward net.
   Residual connections + LayerNorm keep training stable.
4. Masked mean pooling: average the token vectors (ignoring <pad>) into ONE
   vector that summarizes the whole text.
5. L2-normalize      : scale that vector to length 1, so comparing two texts is
   just a dot product (= cosine similarity).

Output: one embedding per input text. Two texts about the same thing should end
up with embeddings that point in nearly the same direction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 8000
    d_model: int = 384        # embedding size
    n_heads: int = 6          # number of attention heads
    n_layers: int = 6         # number of encoder blocks
    d_ff: int = 1024          # hidden size of the feed-forward net
    max_len: int = 256        # max tokens per text
    dropout: float = 0.1
    pad_id: int = 0

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------
# Sinusoidal positional encoding (fixed, not learned)
# ---------------------------------------------------------------------------
class PositionalEncoding(nn.Module):
    """Adds a fixed sine/cosine signal so the model knows token positions.

    pos_enc[pos, 2i]   = sin(pos / 10000^(2i/d))
    pos_enc[pos, 2i+1] = cos(pos / 10000^(2i/d))
    """

    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):                  # x: (B, T, d_model)
        return x + self.pe[:, : x.size(1)]


# ---------------------------------------------------------------------------
# Multi-head self-attention (hand-written)
# ---------------------------------------------------------------------------
class MultiHeadSelfAttention(nn.Module):
    """Each token builds a Query, Key, Value vector. It compares its Query to
    every token's Key (scaled dot-product) to decide how much to attend to each,
    then mixes their Values. We do this in several "heads" in parallel so the
    model can attend to different kinds of relationships at once.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        # One Linear each for Q, K, V, plus an output projection.
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None):
        # x: (B, T, d_model);  key_padding_mask: (B, T) with True where PAD.
        B, T, _ = x.shape

        def split_heads(t):
            # (B, T, d_model) -> (B, n_heads, T, d_head)
            return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        q = split_heads(self.w_q(x))
        k = split_heads(self.w_k(x))
        v = split_heads(self.w_v(x))

        # Scaled dot-product attention scores: (B, heads, T, T)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)

        if key_padding_mask is not None:
            # Block attention to PAD positions by setting their scores to -inf.
            mask = key_padding_mask.unsqueeze(1).unsqueeze(2)  # (B,1,1,T)
            scores = scores.masked_fill(mask, float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        context = torch.matmul(attn, v)                # (B, heads, T, d_head)

        # Recombine heads: (B, T, d_model)
        context = context.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.w_o(context)


# ---------------------------------------------------------------------------
# Position-wise feed-forward network
# ---------------------------------------------------------------------------
class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.dropout(F.gelu(self.fc1(x))))


# ---------------------------------------------------------------------------
# One encoder block: attention + FFN, each wrapped with residual + LayerNorm
# ---------------------------------------------------------------------------
class EncoderBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn = MultiHeadSelfAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.ff = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, key_padding_mask=None):
        # Pre-norm residual connections (stable + easy to train).
        x = x + self.dropout(self.attn(self.norm1(x), key_padding_mask))
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x


# ---------------------------------------------------------------------------
# The full encoder -> one L2-normalized embedding per text
# ---------------------------------------------------------------------------
class EncoderModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model,
                                      padding_idx=cfg.pad_id)
        self.pos_enc = PositionalEncoding(cfg.d_model, cfg.max_len)
        self.dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([EncoderBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = nn.LayerNorm(cfg.d_model)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids):
        # input_ids: (B, T) integer token ids
        pad_mask = input_ids.eq(self.cfg.pad_id)          # (B, T) True where PAD

        x = self.token_emb(input_ids) * math.sqrt(self.cfg.d_model)
        x = self.pos_enc(x)
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x, key_padding_mask=pad_mask)
        x = self.norm(x)

        # Masked mean pooling: average non-PAD token vectors.
        keep = (~pad_mask).unsqueeze(-1).float()          # (B, T, 1)
        summed = (x * keep).sum(dim=1)                    # (B, d_model)
        counts = keep.sum(dim=1).clamp(min=1e-6)
        pooled = summed / counts

        # L2-normalize so dot product == cosine similarity.
        return F.normalize(pooled, p=2, dim=-1)


# ---------------------------------------------------------------------------
# Batch helper: turn a list of id-lists into a padded (B, T) tensor
# ---------------------------------------------------------------------------
def collate(batch_ids, max_len: int, pad_id: int = 0, device="cpu"):
    """batch_ids: list of List[int].  Returns LongTensor (B, T)."""
    trimmed = [ids[:max_len] for ids in batch_ids]
    T = max(1, max(len(ids) for ids in trimmed))
    out = torch.full((len(trimmed), T), pad_id, dtype=torch.long)
    for i, ids in enumerate(trimmed):
        if ids:
            out[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    return out.to(device)


if __name__ == "__main__":
    # Tiny smoke test of shapes and the L2-normalization property.
    cfg = ModelConfig(vocab_size=100, d_model=32, n_heads=4, n_layers=2,
                      d_ff=64, max_len=16)
    model = EncoderModel(cfg)
    ids = collate([[2, 5, 6, 7, 3], [2, 9, 3]], max_len=16)
    emb = model(ids)
    print("input :", tuple(ids.shape))
    print("output:", tuple(emb.shape))
    print("norms :", emb.norm(dim=-1).tolist(), "(should be ~1.0)")
    params = sum(p.numel() for p in model.parameters())
    print("params:", f"{params:,}")
