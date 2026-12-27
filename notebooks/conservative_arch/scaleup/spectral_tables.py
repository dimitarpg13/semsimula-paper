"""Frozen spectral tables with trained maps, for a ladder model (2026-12-26).

The input embedding E and the output head W of a Gen 3 model are two trained V x d tables (V = 50,257, d = 384:
38,597,376 numbers). debug/analytic_tables.py builds two tables of the same shape in closed form from next-token
pair counts, the spectral tables E0 (input rows) and W0 (output rows). This module puts them into a model as
fixed buffers and leaves two d x d matrices to train:

    E = E0 A        the starting position of token x is  E0[x] @ A
    W = W0 B        the logit of token y is              h . (W0[y] @ B)  =  (h @ B^T) . W0[y]

A and B start at the identity, so the model starts with the spectral tables themselves. The output table is
stored times a fixed number, output_scale: the state that reaches the head is LayerNormed, and the scale is the
one at which the two tables, with that normalisation between them, give the lowest loss on held-out pairs
(0.18 for the OpenWebText tables; debug/analytic_tables.py, stage arm). Keeping the scale in the stored table,
not in B, leaves a step of the optimizer the same relative size on both maps. No offset is added to either
table: a vector common to every input row is already there (the position table P is added to every token), and
a vector common to every head row shifts all the logits of a position by the same amount, which the softmax
removes. The tables are not saved with the model's parameters (buffers with persistent=False): a checkpoint
holds A and B, and the tables come from their file.

A trained gain on the output side (output_gain=True; 2026-12-26). With the two maps alone, every logit is a
combination of the d columns of the frozen output table: B turns and stretches the state before the table reads
it, and nothing trained acts on a single token type. The gain adds one trained number per type, g_y, started
at 1:

    W = G W0 B,  G = diag(g)      the logit of token y is  g_y (h @ B^T) . W0[y]

so the length of each head row is free while its direction stays the table's (turned by B). It is V = 50,257
numbers, a vector like the model's output bias, which is added after it: logit_y = g_y z_y + b_y. Started at 1,
the model with a gain starts as the same function as the model without one. Off (the default), the head has no
such parameter and its saved state has no such entry, so a model built without a gain is unchanged.

    install_spectral_tables(model, E0, W0, output_scale, output_gain=False)

replaces model.E and model.lm_head in place and returns the number of trained parameters removed, net of the
gain's. It must run before the optimizer is built. The parameters are named E.map, lm_head.map and
lm_head.gain, so the training loop's gradient clip groups, which are keyed by the first part of a parameter's
name, keep their names 'E' and 'lm_head'. The gain is a vector, so a training loop that decays only matrices
leaves it out of weight decay (decay would pull it to 0, not to 1).

In the ladder notebook the switch is ANALYTIC_TABLES (Cell 0): 'spectral' is the arm SR2-NP-AT, 'spectral_gain'
the arm SR2-NP-AT-G, the same with the gain. Cell 5 loads the tables file, compares the SHA-256 of both tables with Cell 0's, and
calls install_spectral_tables. The check of the switch on the CPU is debug/verify_analytic_tables_switch.py.

Companion notes: companion_notes/productization/analytic_tables/07_The_Frozen_Tables_Arm.md and, for the gain,
10_A_Trained_Gain_On_The_Output_Side.md in the same folder.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralEmbedding(nn.Module):
    """E = E0 A with E0 fixed (V x r) and A trained (r x d). Stands in for nn.Embedding."""

    def __init__(self, table: torch.Tensor, width: int):
        super().__init__()
        self.register_buffer('table', table.detach().clone().float(), persistent=False)
        self.map = nn.Parameter(torch.eye(table.shape[1], width))
        self.num_embeddings, self.embedding_dim = table.shape[0], width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.embedding(x, self.table) @ self.map

    @property
    def weight(self) -> torch.Tensor:
        """The whole table E0 A, for code that reads model.E.weight. Computed on each call."""
        return self.table @ self.map


class SpectralHead(nn.Module):
    """W = W0 B with W0 fixed (V x r) and B trained (r x d). Stands in for nn.Linear(d, V, bias=False).
    With gain=True, W = diag(g) W0 B: one trained number per token type, started at 1, multiplies that type's
    logit. With gain=False the module has no such parameter (self.gain is None)."""

    def __init__(self, table: torch.Tensor, width: int, gain: bool = False):
        super().__init__()
        self.register_buffer('table', table.detach().clone().float(), persistent=False)
        self.map = nn.Parameter(torch.eye(table.shape[1], width))
        self.register_parameter('gain', nn.Parameter(torch.ones(table.shape[0])) if gain else None)
        self.in_features, self.out_features = width, table.shape[0]

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = F.linear(h @ self.map.T, self.table)
        return z if self.gain is None else z * self.gain

    @property
    def weight(self) -> torch.Tensor:
        """The whole table W0 B (diag(g) W0 B with a gain), for code that reads model.lm_head.weight.
        Computed on each call."""
        w = self.table @ self.map
        return w if self.gain is None else self.gain[:, None] * w


def install_spectral_tables(model: nn.Module, input_table, output_table, output_scale: float = 1.0,
                            output_gain: bool = False) -> int:
    """Replace model.E and model.lm_head by the frozen tables with their trained maps; the output table is
    stored times output_scale. output_gain=True adds the head's trained gain per token type, started at 1.
    Returns the number of trained parameters this removes, net of what it adds. The model must have an untied
    head (model.lm_head is not None)."""
    if getattr(model, 'lm_head', None) is None:
        raise ValueError('install_spectral_tables needs an untied head (TIE_EMBEDDINGS = False)')
    old_e, old_w = model.E.weight, model.lm_head.weight
    v, d = old_e.shape
    e0 = torch.as_tensor(input_table, dtype=torch.float32)
    w0 = torch.as_tensor(output_table, dtype=torch.float32) * float(output_scale)
    if e0.shape[0] != v or w0.shape[0] != v:
        raise ValueError(f'tables have {e0.shape[0]} and {w0.shape[0]} rows, the model {v}')
    before = old_e.numel() + old_w.numel()
    model.E = SpectralEmbedding(e0, d).to(old_e.device)
    model.lm_head = SpectralHead(w0, d, gain=output_gain).to(old_w.device)
    return before - sum(p.numel() for m in (model.E, model.lm_head) for p in m.parameters())
