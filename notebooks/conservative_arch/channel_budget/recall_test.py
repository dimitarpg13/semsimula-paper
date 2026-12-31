"""Recall by content through a bank of context channels: moving averages against content-addressed, side by side.

The task. A window holds n items and then one query. Every item has a key (one of 128, no key twice in a window)
and a value (a Gaussian vector of width 16). The query names one of the n keys, chosen at random. The answer is the
value stored with that key. The wanted item is therefore 1 to n tokens back, with equal chances.

The two models are one model with one switch. Both read the window through the models' own context-channel module,
MultiChannelXi (multixi/model_multixi.py), with five channels started at the ladder's decays, and both pass the
query's state and the five summaries to the same two-hidden-layer readout, which returns its estimate of the value.

  moving-average arm      content_route=False   weights depend on the distance alone
  content-addressed arm   content_route=True    the same softmax with the content term added (key width 48)

Same seed, same windows, same optimiser, same number of steps. The measure is the share of the wanted value
recovered: 1 - (mean squared error) / (variance of the value), overall and by the distance to the wanted item.

What the analysis says before any training (11_The_Budget_of_a_Moving_Average_Bank.md, section 4):
  - no reader of five moving averages, however built or trained, recovers more than min(5, n) / n on average;
  - a content-addressed channel can return the wanted item whole at every n and every distance.

  python recall_test.py --n 32 --arm ma --seed 0
  python recall_test.py --queue                    # the whole sweep, one run after another, CPU
  python recall_test.py --longer                   # 128 items again with twice the steps (6,000), every arm and seed
  python recall_test.py --arm ma --n 2 --steps 12000 --out recall_side    # a single run, kept apart from the sweep
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from multixi.model_multixi import MultiChannelXi, causal_ema_logits   # noqa: E402  (the models' own channel module)
from channel_budget import budget                         # noqa: E402

OUT = HERE / "results" / "recall"
OUT_LONGER = HERE / "results" / "recall_longer"
N_KEYS, D_VAL = 128, 16
D = N_KEYS + D_VAL + 1                                    # key code, value, and one flag that marks the query
ALPHAS5 = [0.50, 0.75, 0.95, 0.99, 0.995]                 # the ladder's starting decays
NS = [2, 4, 8, 16, 32, 64, 128]
SEEDS = [0, 1, 2]
ARMS = {                                                  # name: (content term, channels, starting decays)
    "ma": (False, 5, ALPHAS5),
    "ca": (True, 5, ALPHAS5),
    "ca1": (True, 1, [0.99]),
}


def make_batch(B, n, gen):
    """States of n items and one query. Returns states (B, n + 1, D), the wanted value (B, D_VAL), its distance (B,)."""
    keys = torch.rand(B, N_KEYS, generator=gen).argsort(dim=1)[:, :n]       # n different keys per window
    vals = torch.randn(B, n, D_VAL, generator=gen)
    qi = torch.randint(0, n, (B,), generator=gen)                           # position of the wanted item
    h = torch.zeros(B, n + 1, D)
    h[:, :n, :N_KEYS].scatter_(2, keys.unsqueeze(-1), 1.0)
    h[:, :n, N_KEYS:N_KEYS + D_VAL] = vals
    h[:, n, :N_KEYS].scatter_(1, keys.gather(1, qi.unsqueeze(1)), 1.0)      # the query carries the key, no value
    h[:, n, -1] = 1.0
    return h, vals[torch.arange(B), qi], n - qi


class RecallModel(nn.Module):
    def __init__(self, content, H, alphas, n, d_k=48, hidden=512):
        super().__init__()
        self.xi = MultiChannelXi(K=H, max_len=n + 1, alpha_inits=alphas, learnable=True,
                                 content_route=content, d=D, content_d_k=d_k)
        self.readout = nn.Sequential(nn.Linear((H + 1) * D, hidden), nn.GELU(),
                                     nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, D_VAL))

    def query_weights(self, h):
        """The query's channel weights over the sources, (B, H, n + 1).

        The arithmetic of MultiChannelXi.forward for the last row alone: the softmax over the sources of the distance
        term plus, with the content term, the query against each source's key. check_against_module() compares the
        result with the module's own forward.
        """
        B, T, _ = h.shape
        xi = self.xi
        base = torch.stack([causal_ema_logits(T, a, h.dtype, h.device)[-1] for a in xi.alpha], dim=0)      # (H, T)
        if xi.W_q is None:
            return torch.softmax(base, dim=-1).unsqueeze(0).expand(B, -1, -1)
        dk = xi.content_d_k
        q = xi.W_q(h[:, -1]).view(B, xi.K, dk)
        kk = xi.W_k(h).view(B, T, xi.K, dk)
        content = torch.einsum("bhk,bthk->bht", q, kk) * (dk ** -0.5)
        return torch.softmax(base.unsqueeze(0) + content, dim=-1)

    def forward(self, h):
        xis = torch.einsum("bht,btd->bhd", self.query_weights(h), h)       # the query's five summaries
        return self.readout(torch.cat([h[:, -1], xis.flatten(1)], dim=1))

    @torch.no_grad()
    def check_against_module(self, h):
        """Largest difference between the summaries built here and the last row of MultiChannelXi.forward."""
        mine = torch.einsum("bht,btd->bhd", self.query_weights(h), h)
        return float((mine - self.xi(h)[:, -1]).abs().max())


def run(arm, n, seed, steps, batch=128, lr=1e-3, n_eval=20000, quiet=False, out=None):
    out = out or OUT
    content, H, alphas = ARMS[arm]
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(1000 + seed)      # the windows: the same for every arm at a given seed and n
    model = RecallModel(content, H, alphas, n)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * s / steps))))
    t0 = time.time()
    curve = []
    for step in range(steps):
        h, y, _ = make_batch(batch, n, gen)
        loss = ((model(h) - y) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % 500 == 0:
            curve.append([step + 1, 1.0 - float(loss)])   # the value has unit variance per coordinate
            if not quiet:
                print(f"  {arm} n={n} seed={seed} step {step + 1}: share recovered on the batch {1.0 - float(loss):.4f}", flush=True)
    # evaluation on fresh windows
    model.eval()
    module_diff = model.check_against_module(make_batch(8, n, torch.Generator().manual_seed(5))[0])
    assert module_diff < 1e-5, module_diff
    egen = torch.Generator().manual_seed(777)             # the same evaluation windows for every arm and seed
    se = torch.zeros(n + 1); cnt = torch.zeros(n + 1); wsum = torch.zeros(n + 1)
    with torch.no_grad():
        done = 0
        while done < n_eval:
            h, y, lag = make_batch(500, n, egen)
            err = ((model(h) - y) ** 2).mean(dim=1)       # per window, per coordinate
            w = model.query_weights(h)                    # (B, H, n + 1), sources in window order
            w_wanted = w.gather(2, (n - lag).view(-1, 1, 1).expand(-1, w.shape[1], 1)).squeeze(-1).max(dim=1).values
            se.index_add_(0, lag, err); cnt.index_add_(0, lag, torch.ones_like(err)); wsum.index_add_(0, lag, w_wanted)
            done += 500
    by_lag = (1.0 - se[1:] / cnt[1:].clamp(min=1)).tolist()
    taus = (-1.0 / torch.log(model.xi.alpha.detach().double())).tolist()
    # The bank's budget at the trained decays (the query's row, the token itself taken as known).
    k = np.arange(n + 1, dtype=np.float64)
    W = np.stack([np.exp(-k / t) for t in taus]); W = (W / W.sum(1, keepdims=True))[:, 1:]
    rho = budget(W)
    res = {
        "arm": arm, "content": content, "channels": H, "n": n, "seed": seed, "steps": steps, "batch": batch, "lr": lr,
        "share_recovered": float(1.0 - se[1:].sum() / cnt[1:].sum()),
        "share_recovered_by_distance": by_lag,
        "weight_on_wanted_best_channel": float(wsum[1:].sum() / cnt[1:].sum()),
        "weight_on_wanted_by_distance": (wsum[1:] / cnt[1:].clamp(min=1)).tolist(),
        "decay_lengths": taus,
        "budget_by_distance_at_trained_decays": rho.tolist(),
        "bound_moving_average": min(H, n) / n,
        "parameters": sum(p.numel() for p in model.parameters()),
        "largest_difference_from_module_forward": module_diff,
        "curve": curve, "seconds": time.time() - t0,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{arm}_n{n}_s{seed}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"{arm} n={n} seed={seed}: share recovered {res['share_recovered']:.4f} (five moving averages cannot exceed "
          f"{5 / n if n > 5 else 1.0:.4f}); weight on the wanted item {res['weight_on_wanted_best_channel']:.3f}; "
          f"decay lengths {np.round(taus, 1).tolist()}; {res['seconds']:.0f} s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ARMS), default="ma")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--queue", action="store_true", help="every arm, n and seed, one run after another")
    ap.add_argument("--longer", action="store_true",
                    help="the largest window again with twice the steps, every arm and seed, into results/recall_longer/")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=None, help="for a single run: write into results/<OUT>/ instead of results/recall/")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.longer:
        for seed in SEEDS:
            for arm in ARMS:
                if not (OUT_LONGER / f"{arm}_n{NS[-1]}_s{seed}.json").exists():
                    run(arm, NS[-1], seed, 2 * a.steps, quiet=True, out=OUT_LONGER)
        return
    if not a.queue:
        run(a.arm, a.n, a.seed, a.steps, out=HERE / "results" / a.out if a.out else None)
        return
    for seed in SEEDS:
        for n in NS:
            for arm in ARMS:
                if (OUT / f"{arm}_n{n}_s{seed}.json").exists():
                    continue
                run(arm, n, seed, a.steps, quiet=True)


if __name__ == "__main__":
    main()
