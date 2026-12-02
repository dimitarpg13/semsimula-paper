#!/usr/bin/env python3
"""Per-token loss by position for several checkpoints, compared in pairs (2026-12-01).

    python3 nll_by_position.py OUT_DIR <name>=<run folder>:<checkpoint file> [...] pairs=<a>/<b>[,<c>/<d>...] [batches=4] [threads=6]

For L8-PMX-K16-NP against SR2-NP-L8 at the same step (companion_notes/depth_ladder/L8_PMX_K16_NP_Wells_at_Depth.md, §8):
where along the window does one model beat the other? Each checkpoint is rebuilt from its folder's tag (code_arm.build,
OpenWebText validation tokens) and scored, inference only, on the probes' 16 windows: 4 batches of 4 sequences of 512
tokens, batch seed 20261009. The per-token losses are saved (OUT_DIR/nll_<name>.npy, shape (16, 512)) and reused on a rerun.
For each pair a/b: the perplexity change of b against a, exp(mean(nll_b - nll_a)) - 1, overall and per position bucket,
paired by sequence (the spread over the 16 sequences in brackets). Writes OUT_DIR/nll_by_position.json."""
import json, sys
from pathlib import Path
import numpy as np
import torch

OUT = Path(sys.argv[1]); ARGS = dict(a.split('=', 1) for a in sys.argv[2:])
PAIRS = [p.split('/') for p in ARGS.pop('pairs').split(',')]; NB_ = int(ARGS.pop('batches', 4))
torch.set_num_threads(int(ARGS.pop('threads', 6))); OUT.mkdir(parents=True, exist_ok=True)
RUNS = {k: v.split(':', 1) for k, v in ARGS.items()}                 # name -> (folder, checkpoint file)
sys.argv = [sys.argv[0], str(OUT / 'harness')]
sys.path.insert(0, str(Path(__file__).parent))
import code_arm                                                        # noqa: E402
BUCKETS = [(0, 16), (16, 64), (64, 128), (128, 256), (256, 512)]

nll = {}
for name, (folder, ck) in RUNS.items():
    f = OUT / f'nll_{name}.npy'
    if f.exists():
        nll[name] = np.load(f); continue
    model, g, _ = code_arm.build(folder, OUT, ck, code_val='_code_' in folder)
    model.to('cpu'); model.eval(); model.cfg.use_layer_checkpoint = False
    rng = np.random.default_rng(20261009); rows = []
    for _ in range(NB_):
        xb, yb = g['get_batch'](g['val_ids'], 4, 512, rng)
        with torch.enable_grad():
            lo = model(torch.from_numpy(xb))[0].detach()
        ce = torch.nn.functional.cross_entropy(lo.reshape(-1, lo.shape[-1]), torch.from_numpy(yb).reshape(-1), reduction='none')
        rows.append(ce.reshape(xb.shape).numpy())
    nll[name] = np.concatenate(rows); np.save(f, nll[name])
    print(f'{name}: perplexity {np.exp(nll[name].mean()):.2f}  ({ck})', flush=True)
    del model, g

res = {n: {'ppl': float(np.exp(v.mean())), 'ppl_by_bucket': [float(np.exp(v[:, a:b].mean())) for a, b in BUCKETS]} for n, v in nll.items()}
print(f'\nperplexity change of b against a by position bucket ({NB_} x 4 x 512 tokens, paired by sequence; spread over sequences in brackets)')
print(f'   {"b / a":28s} {"all":>17s}' + ''.join(f'{f"t {a}-{b - 1}":>17s}' for a, b in BUCKETS))
for a, b in PAIRS:
    cells, row = [], []
    for lo_, hi_ in [(0, 512)] + BUCKETS:
        d = nll[b][:, lo_:hi_].mean(1) - nll[a][:, lo_:hi_].mean(1)
        cells.append(f'{np.expm1(d.mean()) * 100:+8.2f}% ({d.std(ddof=1) * 100:5.2f})'); row.append(float(np.expm1(d.mean())))
    res[f'{b}/{a}'] = row
    print(f'   {b + " / " + a:28s} ' + ' '.join(f'{c:>16s}' for c in cells))
print('   perplexity by bucket: ' + '; '.join(f'{n} ' + ', '.join(f'{v:.1f}' for v in r['ppl_by_bucket']) for n, r in res.items() if 'ppl' in r))
(OUT / 'nll_by_position.json').write_text(json.dumps(res, indent=1)); print('wrote', OUT / 'nll_by_position.json')
