"""
The two arms of the transformer cut test (note: companion_notes/expressivity/The_Transformer_Cut_Test.md).

  gpt     the matched GPT-2-style decoder of the Gen 1 Dyck test (matched_baseline_model.py): width 64, 2 blocks,
          4 heads, tied embeddings.
  gptcut  the same model with the cut of the Gen 1 SPLM's detached context: in every block the keys and values
          are computed from the detached states, the query from the live ones. The cut is placed before the
          block's LayerNorm, so only the states are detached; every weight (LayerNorm, the key and value
          projections) still receives its gradient.

Both arms are built by the same constructor in the same order, so a given seed gives them identical weights.
The forward pass of gptcut is the forward pass of gpt; only the gradient differs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from matched_baseline_model import MatchedConfig, MatchedGPT, Block, CausalSelfAttention   # noqa: E402

D, N_LAYER, N_HEAD = 64, 2, 4
ARMS = ['gpt', 'gptcut']


class CutAttention(CausalSelfAttention):
    """Causal self-attention whose keys and values read a separate (detached) input."""

    def forward_cut(self, xq: torch.Tensor, xkv: torch.Tensor) -> torch.Tensor:
        B, T, Dm = xq.shape
        # The full projection is applied to both inputs (the same matrix product as the uncut arm, so the forward
        # pass is identical bit for bit); the query is taken from the live one, the keys and values from the
        # detached one.
        q, _, _ = self.qkv(xq).split(Dm, dim=-1)
        _, k, v = self.qkv(xkv).split(Dm, dim=-1)
        q, k, v = (z.view(B, T, self.n_head, self.d_head).transpose(1, 2) for z in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, Dm)
        return self.drop(self.proj(out))


class CutBlock(Block):
    def forward(self, x, kv_cache=None, use_cache=False):
        assert kv_cache is None and not use_cache, 'the cut arm is for training and evaluation only'
        x = x + self.attn.forward_cut(self.ln1(x), self.ln1(x.detach()))
        x = x + self.mlp(self.ln2(x))
        return x, None


def build(arm: str, vocab: int, max_len: int) -> nn.Module:
    m = MatchedGPT(MatchedConfig(vocab_size=vocab, d=D, max_len=max_len, n_layer=N_LAYER, n_head=N_HEAD))
    if arm == 'gptcut':
        for blk in m.blocks:                    # same parameters, same initial values: only the class changes
            blk.__class__ = CutBlock
            blk.attn.__class__ = CutAttention
    elif arm != 'gpt':
        raise ValueError(arm)
    return m


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
