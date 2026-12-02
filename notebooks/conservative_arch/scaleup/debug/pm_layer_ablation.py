#!/usr/bin/env python3
"""The wells removed layer by layer (2026-12-01).

    python3 pm_layer_ablation.py OUT_DIR folder=<run folder> ckpts=<file>[,<file>...] [groups=all:0-7,top:6-7,...] [batches=4] [threads=6]

For L8-PMX-K16-NP (companion_notes/depth_ladder/L8_PMX_K16_NP_Wells_at_Depth.md, §8.9): pm_depth_readout.py shows where
the trained wells sit -- in which layers the depths are large, and with which sign; this reads which layers' wells the
model leans on. Each checkpoint is rebuilt from the folder's tag (code_arm.build, OpenWebText validation tokens) and
scored, inference only, on the probes' 16 windows (4 batches of 4 x 512 tokens, batch seed 20261009). For each group of
layers the depths a_{l,v} of those layers are set to zero (pm_depth, the only place the depths enter; pm_effective_depth
maps zero to zero under the depth cap too), so no well acts there and every other layer is unchanged; the occupations
phi are read from each layer's own state as before. The reading is the perplexity change against the unchanged model on
the same tokens, paired by sequence (the spread over the 16 sequences in brackets), overall and by position bucket.
Writes OUT_DIR/pm_layer_ablation.json."""
import json, sys
from pathlib import Path
import numpy as np
import torch

OUT = Path(sys.argv[1]); OPTS = dict(a.split('=', 1) for a in sys.argv[2:])
FOLDER = OPTS['folder']; CKPTS = OPTS['ckpts'].split(','); NB_ = int(OPTS.get('batches', 4))
torch.set_num_threads(int(OPTS.get('threads', 6))); OUT.mkdir(parents=True, exist_ok=True)
sys.argv = [sys.argv[0], str(OUT / 'harness')]
sys.path.insert(0, str(Path(__file__).parent))
import code_arm                                                                     # noqa: E402
BUCKETS = [(0, 16), (16, 64), (64, 128), (128, 256), (256, 512)]


def layers(spec):
    a, _, b = spec.partition('-')
    return list(range(int(a), int(b or a) + 1))


res = {}
for ck in CKPTS:
    model, g, _ = code_arm.build(FOLDER, OUT, ck, code_val='_code_' in FOLDER)
    model.to('cpu'); model.eval(); model.cfg.use_layer_checkpoint = False
    L = model.pm_depth.shape[0]
    GROUPS = dict(s.split(':') for s in OPTS.get('groups', f'all:0-{L - 1}').split(','))
    A = model.pm_depth.data.clone()
    rng = np.random.default_rng(20261009)
    batches = [g['get_batch'](g['val_ids'], 4, 512, rng) for _ in range(NB_)]
    nll = {}
    for v, spec in [('base', '')] + list(GROUPS.items()):
        model.pm_depth.data.copy_(A)
        if spec:
            model.pm_depth.data[layers(spec)] = 0.0
        rows = []
        for xb, yb in batches:
            with torch.enable_grad():
                lo = model(torch.from_numpy(xb))[0].detach()
            ce = torch.nn.functional.cross_entropy(lo.reshape(-1, lo.shape[-1]), torch.from_numpy(yb).reshape(-1), reduction='none')
            rows.append(ce.reshape(xb.shape).numpy())
        nll[v] = np.concatenate(rows)
    model.pm_depth.data.copy_(A)
    R = {'base_ppl': float(np.exp(nll['base'].mean())), 'groups': GROUPS, 'change': {}}
    print(f'\n== {ck}\n   base perplexity {R["base_ppl"]:.2f} ({NB_} x 4 x 512 tokens); perplexity change with the wells removed '
          f'in the layers named (paired by sequence; per-sequence spread in brackets)')
    print(f'   {"layers":14s} {"all":>17s}' + ''.join(f'{f"t {a}-{b - 1}":>17s}' for a, b in BUCKETS))
    for v, spec in GROUPS.items():
        cells, row = [], []
        for a, b in [(0, 512)] + BUCKETS:
            d = nll[v][:, a:b].mean(1) - nll['base'][:, a:b].mean(1)
            cells.append(f'{np.expm1(d.mean()) * 100:+8.2f}% ({d.std(ddof=1) * 100:5.2f})'); row.append(float(np.expm1(d.mean())))
        R['change'][v] = row
        print(f'   {v + " (" + spec + ")":14s} ' + ' '.join(f'{c:>16s}' for c in cells))
    res[ck] = R
    del model, g
(OUT / 'pm_layer_ablation.json').write_text(json.dumps(res, indent=1)); print('wrote', OUT / 'pm_layer_ablation.json')
