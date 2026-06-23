"""
decoder_model.py - A GPT-style DECODER Transformer, written FROM SCRATCH.

How this differs from the encoder (model.py)
--------------------------------------------
The encoder reads a whole text at once and produces ONE meaning vector (good for
search). A decoder is a *generator*: it predicts the next token given everything
before it, one token at a time. Chain that prediction and it writes text. This
is exactly the family ChatGPT belongs to (decoder-only).

The single most important new idea is the **causal mask**. When the model is
learning to predict token #5, it must only look at tokens #1-#4 -- never at the
future tokens it's trying to predict. We enforce that by masking out the upper
triangle of the attention scores (every "look at a later position" is set to
-infinity before softmax). Everything else -- multi-head attention, positional
encoding, residual + LayerNorm -- is the same machinery as the encoder, still
hand-written on top of nn.Linear / nn.Embedding / nn.LayerNorm.

Pipeline:
    token ids -> token embeddings + positional encoding
              -> [ causal decoder block ] x N
              -> LayerNorm -> LM head (Linear to vocab) -> next-token logits

We tie the LM head weights to the token embedding (a standard trick that saves
parameters and improves small models).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DecoderConfig:
    vocab_size: int = 8000
    d_model: int = 384
    n_heads: int = 6
    n_layers: int = 6
    d_ff: int = 1536
    block_size: int = 256     # max context length the model can see
    dropout: float = 0.1
    pad_id: int = 0

    def to_dict(self):
        return asdict(self)


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with a causal mask so each position can only
    attend to itself and earlier positions (never the future)."""

    def __init__(self, cfg: DecoderConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_model // cfg.n_heads
        self.d_model = cfg.d_model

        self.w_q = nn.Linear(cfg.d_model, cfg.d_model)
        self.w_k = nn.Linear(cfg.d_model, cfg.d_model)
        self.w_v = nn.Linear(cfg.d_model, cfg.d_model)
        self.w_o = nn.Linear(cfg.d_model, cfg.d_model)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

        # Lower-triangular matrix of ones; (1,1,T,T). Saved as a buffer.
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        self.register_buffer("causal", mask.view(1, 1, cfg.block_size, cfg.block_size))

    def forward(self, x, key_padding_mask=None):
        B, T, _ = x.shape

        def split(t):
            return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        q, k, v = split(self.w_q(x)), split(self.w_k(x)), split(self.w_v(x))
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B,H,T,T)

        # 1) causal mask: forbid attending to future positions
        scores = scores.masked_fill(self.causal[:, :, :T, :T] == 0, float("-inf"))
        # 2) padding mask: forbid attending to <pad> positions
        if key_padding_mask is not None:
            scores = scores.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        # rows that were entirely -inf (a pad query) become nan -> zero them
        attn = torch.nan_to_num(attn)
        attn = self.attn_drop(attn)
        ctx = attn @ v                                  # (B,H,T,d_head)
        ctx = ctx.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.resid_drop(self.w_o(ctx))


class FeedForward(nn.Module):
    def __init__(self, cfg: DecoderConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class DecoderBlock(nn.Module):
    def __init__(self, cfg: DecoderConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.ff = FeedForward(cfg)

    def forward(self, x, key_padding_mask=None):
        x = x + self.attn(self.norm1(x), key_padding_mask)
        x = x + self.ff(self.norm2(x))
        return x


class PositionalEncoding(nn.Module):
    """Same sinusoidal positional encoding used by the encoder."""

    def __init__(self, d_model, block_size):
        super().__init__()
        pe = torch.zeros(block_size, d_model)
        pos = torch.arange(0, block_size, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float)
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class GPTDecoder(nn.Module):
    def __init__(self, cfg: DecoderConfig):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model,
                                      padding_idx=cfg.pad_id)
        self.pos_enc = PositionalEncoding(cfg.d_model, cfg.block_size)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([DecoderBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Weight tying: share the embedding table with the output projection.
        self.lm_head.weight = self.token_emb.weight
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, targets=None):
        pad_mask = input_ids.eq(self.cfg.pad_id)
        x = self.token_emb(input_ids)
        x = self.pos_enc(x)
        x = self.drop(x)
        for blk in self.blocks:
            x = blk(x, key_padding_mask=pad_mask)
        x = self.norm(x)
        logits = self.lm_head(x)                          # (B, T, vocab)

        loss = None
        if targets is not None:
            # Shift handled by caller: predict targets[t] from logits[t].
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=self.cfg.pad_id,
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=120, temperature=0.9, top_k=40,
                 eos_id=None):
        """Autoregressive sampling. idx: (1, T) starting token ids.

        At each step we feed the running sequence, take the logits for the LAST
        position, optionally apply temperature + top-k, sample one token, append
        it, and repeat. Stop early on eos_id.
        """
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]      # keep within context
            logits, _ = self.forward(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k is not None and top_k < logits.size(-1):
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            if eos_id is not None and int(next_id) == eos_id:
                break
        return idx


if __name__ == "__main__":
    cfg = DecoderConfig(vocab_size=200, d_model=64, n_heads=4, n_layers=2,
                        d_ff=128, block_size=32)
    m = GPTDecoder(cfg)
    x = torch.randint(4, 200, (2, 10))
    logits, loss = m(x, targets=x)
    print("logits:", tuple(logits.shape), "loss:", round(loss.item(), 3))
    out = m.generate(torch.tensor([[2, 7, 8]]), max_new_tokens=5, top_k=10)
    print("generated ids:", out.tolist())
    print("params:", f"{sum(p.numel() for p in m.parameters()):,}")
