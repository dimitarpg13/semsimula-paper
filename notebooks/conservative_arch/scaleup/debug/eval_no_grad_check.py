"""Does Cell 6's evaluation give the same losses under torch.no_grad, and what does it save? (2026-12-06)

    THREADS=6 python3 eval_no_grad_check.py OUT_DIR FOLDER [ckpt=<file>] [windows=2] [eval_iters=2] [time_iters=3]
                                            [pair=<folder of an arm with the pair force>]

Cell 6's evaluate() has run, since 2026-09-06, a weight-inert backward pass after every evaluation batch, with layer
checkpointing on (EVAL_LAYER_CHECKPOINT), then gc.collect() and torch.cuda.empty_cache(): the forward records the
autograd graph of the closed-form V_theta force, and the backward was the way to free it. So every evaluation batch
costs a training step with checkpointing. On SR2-NP-L8-2B an evaluation takes 73 s on the A100 80 GB, slower per token
than training. The fix (Cell 6, 2026-12-06) runs the forward under torch.no_grad when the forward takes no autograd
gradient (_eval_graph_free(): the V_theta force in closed form, no pair force unless in closed form, no attention pair,
no potential-type exchange field), and keeps the old path otherwise.

This script takes evaluate() as it is at HEAD and as it is in the working tree, straight from the notebook, and runs
Cell 6's sequence once with each from the same weights and batch-sampler seed:

    training step (GRAD_ACCUM = 2 micro-batches of `windows` windows, as Cell 6)
    resonance check (training mode, torch.enable_grad, forward_with_vreg, loss dropped) and the drain
    evaluate() (`eval_iters` batches from the same sampler)
    training step again

and compares, bit for bit: both training steps' losses, the evaluation loss, and every gradient after the second
step. Then it times each evaluate() over `time_iters` batches, with the peak resident memory above the start, against
one training micro-batch. With `pair=`, it also builds an arm with the pair force and checks that _eval_graph_free()
says no and that the model's guard refuses a forward under torch.no_grad. No optimizer step is taken. Layer
checkpointing is off for training, as on 80 GB cards. Written to OUT_DIR/eval_no_grad.json.
"""
import gc
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import torch

DBG = Path(__file__).resolve().parent
sys.path.insert(0, str(DBG))
sys.path.insert(0, str(DBG.parent))
import eigensolve_routes as ER                                  # noqa: E402  (build)
import resonance_drain_check as RD                              # noqa: E402  (train_step, resonance_check)

NB = DBG.parent / 'colab_fock_cfc_baoab_lowrank_depth_ladder_openwebtext_d384.ipynb'
NB_REL = 'notebooks/conservative_arch/scaleup/' + NB.name
RSS_LIMIT = 28e9
_proc = psutil.Process()

# evaluate() reads CUDA's memory counters; on the CPU they are zero
for _f in ('memory_allocated', 'memory_reserved', 'max_memory_allocated'):
    setattr(torch.cuda, _f, lambda *a, **k: 0)
torch.cuda.reset_peak_memory_stats = lambda *a, **k: None
torch.cuda.empty_cache = lambda *a, **k: None


def _watchdog():
    while True:
        if _proc.memory_info().rss > RSS_LIMIT:
            print(f'RSS above {RSS_LIMIT / 1e9:.0f} GB: stopping', flush=True)
            os._exit(3)
        time.sleep(0.5)


def cell6_source(rev):
    """Cell 6's source at a git revision (None: the working tree)."""
    raw = (NB.read_text() if rev is None else
           subprocess.run(['git', 'show', f'{rev}:{NB_REL}'], cwd=DBG, capture_output=True, text=True,
                          check=True).stdout)
    return ''.join(json.loads(raw)['cells'][12]['source'])


def eval_namespace(model, g, rev, W):
    """evaluate() (and _eval_graph_free() where it exists) from Cell 6 at `rev`, bound to this model."""
    s = cell6_source(rev)
    a = s.find('def _eval_graph_free') if 'def _eval_graph_free' in s else s.find('@torch.no_grad()\ndef evaluate')
    assert a >= 0, 'evaluate() not found where expected in Cell 6'
    b = s.find('\n_VS_PROBE_BATCHES', a)
    ns = dict(model=model, get_batch=g['get_batch'], val_ids=g['val_ids'], BATCH_SIZE=W, BLOCK_SIZE=512,
              DEVICE='cpu', torch=torch, np=np, gc=gc, EVAL_LAYER_CHECKPOINT=True)
    exec(compile(s[a:b], f'cell6@{rev or "worktree"}', 'exec'), ns)
    return ns


class PeakRSS:
    """Peak resident memory above the start, sampled every 20 ms."""
    def __enter__(self):
        self.base = self.peak = _proc.memory_info().rss
        self.run = True
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()
        return self

    def _loop(self):
        while self.run:
            self.peak = max(self.peak, _proc.memory_info().rss)
            time.sleep(0.02)

    def __exit__(self, *exc):
        self.run = False
        self.t.join()
        self.above = self.peak - self.base


def sequence(model, g, ns, W, iters):
    torch.manual_seed(0)
    rng = np.random.default_rng(20261009)
    out = {}
    out['step1_losses'], x, y = RD.train_step(model, g, rng, W)
    RD.resonance_check(model, g, x, y)
    model.pop_repulsion_loss()
    ns.update(rng=rng, EVAL_ITERS=iters)
    out['eval_loss'] = ns['evaluate']()
    out['checkpoint_flag_after_eval'] = bool(model.cfg.use_layer_checkpoint)
    out['training_mode_after_eval'] = bool(model.training)
    out['step2_losses'], _, _ = RD.train_step(model, g, rng, W)
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    return out, grads


def time_eval(model, g, ns, W, iters):
    ns.update(rng=np.random.default_rng(7), EVAL_ITERS=iters, _EVAL_NO_GRAD_CHECKED=True)
    gc.collect()
    with PeakRSS() as m:
        t0 = time.perf_counter()
        ns['evaluate']()
        dt = time.perf_counter() - t0
    return {'seconds_per_batch': dt / iters, 'peak_rss_above_start_gb': m.above / 1e9}


def time_train_microbatch(model, g, W, reps=2):
    from layer_step_anatomy import training_loss
    rng = np.random.default_rng(11)
    model.train()
    ts = []
    with PeakRSS() as m:
        for _ in range(reps):
            xb, yb = g['get_batch'](g['val_ids'], W, 512, rng)
            x, y = torch.from_numpy(xb), torch.from_numpy(yb)
            model.zero_grad(set_to_none=True)
            t0 = time.perf_counter()
            training_loss(model, g, x, y).backward()
            ts.append(time.perf_counter() - t0)
            model.pop_repulsion_loss()
    model.zero_grad(set_to_none=True)
    return {'seconds_per_microbatch': float(np.median(ts)), 'peak_rss_above_start_gb': m.above / 1e9}


def pair_arm(out_dir, folder, W):
    model, g, ckpt = ER.build(out_dir, folder, None)
    ns = eval_namespace(model, g, None, W)
    res = {'folder': folder, 'ckpt': ckpt, 'graph_free': bool(ns['_eval_graph_free']())}
    xb, yb = g['get_batch'](g['val_ids'], 1, 512, np.random.default_rng(3))
    model.eval()
    try:
        with torch.no_grad():
            model(torch.from_numpy(xb), torch.from_numpy(yb))
        res['no_grad_forward'] = 'ran'
    except RuntimeError as e:
        res['no_grad_forward'] = 'refused: ' + str(e).split('\n')[0][:160]
    finally:
        model.train()
    return res


def main():
    out_dir, folder = Path(sys.argv[1]).resolve(), sys.argv[2]
    opts = dict(a.split('=', 1) for a in sys.argv[3:])
    W, iters, titers = int(opts.get('windows', 2)), int(opts.get('eval_iters', 2)), int(opts.get('time_iters', 3))
    torch.set_num_threads(int(os.environ.get('THREADS', '6')))
    threading.Thread(target=_watchdog, daemon=True).start()
    out_dir.mkdir(parents=True, exist_ok=True)
    model, g, ckpt = ER.build(out_dir, folder, opts.get('ckpt'))
    model.cfg.use_layer_checkpoint = False
    old, new = eval_namespace(model, g, 'HEAD', W), eval_namespace(model, g, None, W)
    assert '_eval_graph_free' not in old and '_eval_graph_free' in new, 'HEAD already has the fix, or the tree lacks it'
    res = {'folder': folder, 'ckpt': ckpt, 'windows': W, 'eval_iters': iters, 'time_iters': titers,
           'graph_free': bool(new['_eval_graph_free']())}
    print('graph-free forward:', res['graph_free'], flush=True)

    a, ga = sequence(model, g, old, W, iters)
    print('HEAD     :', json.dumps(a), flush=True)
    b, gb = sequence(model, g, new, W, iters)
    print('no_grad  :', json.dumps(b), flush=True)
    diff = {n: float((ga[n] - gb[n]).abs().max()) for n in ga if n in gb and not torch.equal(ga[n], gb[n])}
    res.update({
        'head': a, 'no_grad': b,
        'step1_losses_equal': a['step1_losses'] == b['step1_losses'],
        'eval_loss_equal': a['eval_loss'] == b['eval_loss'],
        'step2_losses_equal': a['step2_losses'] == b['step2_losses'],
        'step2_grads_bit_identical': not diff and sorted(ga) == sorted(gb),
        'step2_grad_tensors': len(ga), 'step2_grad_diffs': diff,
    })
    res['timing'] = {'train_microbatch': time_train_microbatch(model, g, W),
                     'evaluate_head': time_eval(model, g, old, W, titers),
                     'evaluate_no_grad': time_eval(model, g, new, W, titers)}
    for k in ('graph_free', 'step1_losses_equal', 'eval_loss_equal', 'step2_losses_equal', 'step2_grads_bit_identical'):
        print(f'{k:28s} {res[k]}')
    for k, v in res['timing'].items():
        print(f'{k:20s} ' + '  '.join(f'{kk} {vv:.3f}' for kk, vv in v.items()), flush=True)
    if opts.get('pair'):
        del model, g, old, new
        gc.collect()
        res['pair_arm'] = pair_arm(out_dir, opts['pair'], W)
        print('pair arm :', json.dumps(res['pair_arm']), flush=True)
    (out_dir / 'eval_no_grad.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
