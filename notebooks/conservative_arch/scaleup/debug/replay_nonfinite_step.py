"""Replay a captured non-finite training step on the CPU and find where the NaN starts (2026-12-07).

Cell 6's spike capture saves, on the first step of a non-finite streak, the weights before the step, both
microbatches and the RNG state (<prefix>_step<N>_spikebatch.pt). This script rebuilds the arm from its run tag with
the ladder harness (code_arm.build, the notebook's own cells), loads the bundle's weights, and re-runs that step's
training loss -- Cell 6's forward_with_vreg plus the register repulsion -- one sequence at a time (the 16 x 512
microbatch does not fit a CPU in memory; per sequence it is ~3 GB).

    scan                 every sequence of both microbatches: losses, gradient finiteness, the non-finite parameters.
                         Check: the mean next-token loss over the 32 sequences equals the bundle's ntp (Cell 6
                         averages the two microbatch means; equal token counts make the two means the same).
    locate <mb> <i>      one sequence under torch.autograd.detect_anomaly(check_nan=True): the backward function that
                         first returns NaN, with the forward line that created it.
    f64 <mb> <i>         the same sequence with the model in float64 (does the NaN depend on precision?).

Usage:
    python replay_nonfinite_step.py OUT BUNDLE FOLDER scan|locate|f64 [mb i] [threads=6]
OUT: a results folder (the harness writes there); BUNDLE: the _spikebatch.pt file; FOLDER: the run's Drive folder
name (semsimula_fock_cfc_baoab_owt_<tag>), which fixes the build. The bundle is linked into
~/Downloads/FOLDER/checkpoints/ for the harness, which loads checkpoints from there.
"""

import json
import math
import resource
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DBG = Path(__file__).resolve().parent
sys.path.insert(0, str(DBG))


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9      # macOS: bytes


def build(out, bundle, folder):
    ck_dir = Path.home() / 'Downloads' / folder / 'checkpoints'
    ck_dir.mkdir(parents=True, exist_ok=True)
    link = ck_dir / bundle.name
    if not link.exists():
        link.symlink_to(bundle)
    sys.argv = [sys.argv[0], str(Path(out) / 'harness')]
    import code_arm
    model, g, _ = code_arm.build(folder, out, bundle.name, code_val=False)
    model.to('cpu')
    model.cfg.use_layer_checkpoint = False
    return model, g


def seq_loss(model, g, x, y):
    """Cell 6's forward_with_vreg + pop_repulsion_loss, for one (1, T) sequence."""
    h0 = model._embed(x)
    h_L, _ = model._stack_forward(h0, x, return_trajectory=False)
    logits = model.compute_logits(h_L)
    ntp = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1))
    loss = ntp
    vreg = torch.zeros(())
    if g['LAMBDA_V'] > 0:
        xis = model.xi_module(h_L.detach())
        vreg = (model.V_theta(xis, h_L).float() ** 2).mean()
        loss = loss + g['LAMBDA_V'] * vreg
    if g['LAMBDA_FOCK_REG'] > 0:
        loss = loss - g['LAMBDA_FOCK_REG'] * torch.log(model.xi_module.alpha + g['FOCK_REG_EPS']).sum()
    assert g.get('FOCK_GATE_L1') is None and g.get('WELL_REACH_RHO') is None
    rep = torch.zeros(())
    if g['REGISTER_REPULSION']:
        rep = model.pop_repulsion_loss()
        loss = loss + rep
    return loss, ntp, vreg, rep, logits


def grad_report(model):
    bad, norms = [], {}
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        fin = torch.isfinite(p.grad)
        if not bool(fin.all()):
            bad.append((n, int((~fin).sum()), int(fin.numel()), bool(torch.isnan(p.grad).any())))
        else:
            norms[n] = float(p.grad.norm())
    return bad, norms


def one(model, g, xb, yb, i, rng_cpu):
    torch.set_rng_state(rng_cpu)
    model.zero_grad(set_to_none=True)
    x = torch.from_numpy(xb[i:i + 1].astype(np.int64))
    y = torch.from_numpy(yb[i:i + 1].astype(np.int64))
    t0 = time.time()
    loss, ntp, vreg, rep, logits = seq_loss(model, g, x, y)
    fin_fwd = bool(torch.isfinite(logits).all())
    loss.backward()
    bad, norms = grad_report(model)
    return {'ntp': float(ntp), 'vreg': float(vreg), 'rep': float(rep), 'loss': float(loss), 'logits_finite': fin_fwd,
            'n_bad_params': len(bad), 'bad': bad[:40], 'grad_norm_finite_part': math.sqrt(sum(v * v for v in norms.values())),
            'sec': round(time.time() - t0, 1), 'rss_gb': round(rss_gb(), 2)}


def main():
    out, bundle, folder, mode = Path(sys.argv[1]), Path(sys.argv[2]).expanduser().resolve(), sys.argv[3], sys.argv[4]
    rest = sys.argv[5:]
    threads = next((int(a[8:]) for a in rest if a.startswith('threads=')), 6)
    pos = [a for a in rest if '=' not in a]
    torch.set_num_threads(threads)
    out.mkdir(parents=True, exist_ok=True)
    b = torch.load(bundle, map_location='cpu', weights_only=False)
    meta = {k: v for k, v in b.items() if k not in ('model_state_dict', 'batches', 'rng_state_cpu', 'rng_state_cuda')}
    print('bundle:', json.dumps(meta), flush=True)
    model, g = build(out, bundle, folder)
    sd = b['model_state_dict']
    cur = model.state_dict()
    diff = [k for k in sd if k in cur and not torch.equal(sd[k].to(cur[k].dtype), cur[k])]
    print(f'CHECK  model weights == bundle weights: {len(diff)} tensors differ (0 expected)', flush=True)
    assert not diff, diff[:5]
    model.train()
    batches = b['batches']
    rng_cpu = b['rng_state_cpu']
    print(f'model: L={model.cfg.L} d={model.cfg.d}  train mode  layer checkpoint off  threads {threads}  '
          f'LAMBDA_V={g["LAMBDA_V"]} LAMBDA_FOCK_REG={g["LAMBDA_FOCK_REG"]} REGISTER_REPULSION={g["REGISTER_REPULSION"]}',
          flush=True)

    if mode == 'scan':
        rows, path = [], out / 'scan.jsonl'
        done = set()
        if path.exists():                          # resumable: one line per sequence
            for line in open(path):
                r = json.loads(line)
                rows.append(r)
                done.add((r['mb'], r['i']))
        with open(path, 'a') as f:
            for mb, (xb, yb) in enumerate(batches):
                for i in range(xb.shape[0]):
                    if (mb, i) in done:
                        continue
                    r = {'mb': mb, 'i': i, **one(model, g, xb, yb, i, rng_cpu)}
                    rows.append(r)
                    f.write(json.dumps(r) + '\n'); f.flush()
                    print(f"  mb {mb} seq {i:2d}: ntp {r['ntp']:.4f}  loss {r['loss']:.4f}  logits finite "
                          f"{r['logits_finite']}  non-finite params {r['n_bad_params']}  "
                          f"({r['sec']}s, max RSS {r['rss_gb']} GB)", flush=True)
        ntp = float(np.mean([r['ntp'] for r in rows]))
        print(f"CHECK  mean ntp over {len(rows)} sequences {ntp:.4f}  vs bundle ntp {meta['ntp']:.4f}", flush=True)
        nan_seqs = [(r['mb'], r['i']) for r in rows if r['n_bad_params']]
        print(f'RESULT sequences with a non-finite gradient: {nan_seqs or "none"}', flush=True)
        print('ALLDONE', flush=True)

    elif mode in ('locate', 'f64'):
        mb, i = int(pos[0]), int(pos[1])
        xb, yb = batches[mb]
        if mode == 'f64':
            model.double()
            r = one(model, g, xb, yb, i, rng_cpu)
            print(f'RESULT float64  mb {mb} seq {i}: {json.dumps(r)}', flush=True)
        else:
            torch.set_rng_state(rng_cpu)
            model.zero_grad(set_to_none=True)
            x = torch.from_numpy(xb[i:i + 1].astype(np.int64))
            y = torch.from_numpy(yb[i:i + 1].astype(np.int64))
            with warnings.catch_warnings():
                warnings.simplefilter('always')
                try:
                    with torch.autograd.detect_anomaly(check_nan=True):
                        loss, ntp, *_ = seq_loss(model, g, x, y)
                        loss.backward()
                    print(f'RESULT anomaly mode: no NaN in the backward (loss {float(loss):.4f})', flush=True)
                except RuntimeError as e:
                    print(f'RESULT anomaly mode: {e}', flush=True)
                    traceback.print_exc()
        print('ALLDONE', flush=True)


if __name__ == '__main__':
    main()
