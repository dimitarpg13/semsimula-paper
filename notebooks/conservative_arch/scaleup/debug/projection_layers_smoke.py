"""From-scratch CPU smoke of the plain arm without the per-step projection at layers 1-7 (2026-12-09).

    THREADS=2 python3 projection_layers_smoke.py OUT_DIR FOLDER [steps=30] [batch=2] [block=256] [lr=1.2e-3]
                                                 [layers=0] [arms=plain,control]

The model is built from the ladder notebook's own Cells 0, 1, 1b, 2, 4, 5 and 5b, as verify_pm_switch.build does, with
FOLDER's tag (copy_split.tag_repl) and, for the plain arm, LN_AFTER_STEP_LAYERS = (`layers`,) and LN_READOUT = True;
no checkpoint is loaded, so it starts from the notebook's initialisation. The control is the same build with the
projection at every layer. Both start from the same seed and see the same batches (OpenWebText validation tokens,
seed 20261209). Each step: Cell 6's training loss (layer_step_anatomy.training_loss), AdamW at a constant `lr`
(the peak rate, harsher than the warmup a real run starts with), weight decay 0.01, gradient norm clipped at 1.
Recorded per step: the loss, finiteness of the loss and of every gradient, the median |h - mean(h)| / sqrt(d) of the
state at the end of each layer step, and cfc_baoab.GRAM_SVD_FALLBACKS. It checks plumbing and the first steps'
numerics; it says nothing about how the arm trains.
Written to OUT_DIR/projection_layers_smoke_<name>.json.
"""
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

DBG = Path(__file__).resolve().parent
sys.path.insert(0, str(DBG))
sys.path.insert(0, str(DBG.parent))


def build_fresh(folder, repl, out):
    """verify_pm_switch.build without the checkpoint: the notebook's model at its initialisation."""
    sys.argv = [sys.argv[0], str(Path(out) / 'harness')]
    import verify_pm_switch as P
    G, V = P.G, P.V
    c0 = G.cells['Cell 0:']
    for old, new in repl:
        assert c0.count(old) == 1, old
        c0 = c0.replace(old, new)
    os.chdir(G.REPO / 'notebooks/conservative_arch/scaleup')
    g = {'__name__': '__main__'}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(G.strip(c0), 'Cell0', 'exec'), g)
        exec(compile(G.strip(G.cells['Cell 1:']), 'Cell1', 'exec'), g)
        g['CKPT_DIR'] = Path.home() / 'Downloads' / folder / 'checkpoints'
        g['RESULTS_DIR'] = G.OUT / 'results'; g['RESULTS_DIR'].mkdir(parents=True, exist_ok=True)
        g['DATA_DIR'] = G.OUT / 'data'; g['GDRIVE_ROOT'] = G.OUT
        exec(compile(G.strip(G.cells['Cell 1b:']), 'Cell1b', 'exec'), g)
        g['DATA_DIR'] = G.OUT / 'data'
        exec(compile(G.strip(G.cells['Cell 2:']), 'Cell2', 'exec'), g)
        exec('from data_module import get_batch', g)
        g['val_ids'] = np.load(G.VAL); g['train_ids'] = g['val_ids']
        exec(compile(G.strip(G.cells['Cell 4:']), 'Cell4', 'exec'), g)
        exec(compile(G.strip(G.cells['Cell 5:']), 'Cell5', 'exec'), g)
        g['PROBE_MAX_STEPS'] = g.get('PROBE_MAX_STEPS')
        exec(compile(G.strip(V.c5b), 'Cell5b', 'exec'), g)
    return g['model'], g, buf.getvalue()


def cell6_probe(model, g):
    """Run Cell 6's ln_norm_probe (its source, cut from the notebook) once on `model`; return its log record."""
    import verify_pm_switch as P
    src = next(t for t in (''.join(c['source']) for c in json.load(open(P.G.NB))['cells'])
               if t.startswith('# == Cell 6:'))
    i, j = src.index('# Per-layer state norms (2026-12-09'), src.index('def ls_refinement_probe')
    logged = []
    ns = {'np': np, 'torch': torch, 'json': json, 'model': model, 'get_batch': g['get_batch'],
          'val_ids': g['val_ids'], 'BLOCK_SIZE': 512, 'DEVICE': 'cpu', '_eval_graph_free': lambda: True,
          '_log_write': logged.append, 'LN_AFTER_STEP_LAYERS': model.cfg.ln_after_step_layers,
          'LN_READOUT': model.cfg.ln_readout}
    exec(compile(src[i:j], 'Cell6:ln_norm_probe', 'exec'), ns)
    assert ns['_ln_probe_on']
    had = '_layer_step_langevin' in model.__dict__
    ns['ln_norm_probe'](0)
    assert ('_layer_step_langevin' in model.__dict__) == had, 'the probe did not restore the layer step'
    return json.loads(logged[0])


def main():
    out_dir, folder = Path(sys.argv[1]).resolve(), sys.argv[2]
    opts = dict(a.split('=', 1) for a in sys.argv[3:])
    steps, B, T = int(opts.get('steps', 30)), int(opts.get('batch', 2)), int(opts.get('block', 256))
    lr = float(opts.get('lr', 1.2e-3))
    layers = tuple(int(v) for v in opts.get('layers', '0').split(','))
    arms = opts.get('arms', 'plain,control').split(',')
    torch.set_num_threads(int(os.environ.get('THREADS', '2')))
    out_dir.mkdir(parents=True, exist_ok=True)
    import code_arm
    CS = code_arm.copy_split_defs(out_dir)
    repl0, tag = CS.tag_repl(folder)
    from layer_step_anatomy import training_loss
    res = {'folder': folder, 'tag': tag, 'steps': steps, 'batch': B, 'block': T, 'lr': lr, 'layers': layers,
           'arms': {}}
    for arm in arms:
        repl = tuple(repl0)
        if arm == 'plain':
            repl += (('LN_AFTER_STEP_LAYERS      = None', f"LN_AFTER_STEP_LAYERS      = {layers!r}"),
                     ('LN_READOUT                = False', 'LN_READOUT                = True'))
        model, g, log = build_fresh(folder, repl, out_dir)
        CB = sys.modules['cfc_baoab']
        cfg, d = model.cfg, model.cfg.d
        model.cfg.use_layer_checkpoint = False
        init = {k: v.clone() for k, v in model.state_dict().items()}     # the first arm's init, loaded into the next
        if 'init' in res:
            ref = res['init']
            assert ref.keys() == init.keys()
            model.load_state_dict(ref)
        else:
            res['init'] = init
        rec = {'variant_tag': g.get('_variant_tag'), 'ln_after_step_layers': cfg.ln_after_step_layers,
               'ln_readout': cfg.ln_readout, 'loss': [], 'finite': [], 'norms': [], 'sec': []}
        norms = {}

        def hook_step(fn):
            def wrapped(*a, **kw):
                out = fn(*a, **kw)
                h = out[0] if isinstance(out, tuple) else out
                lay = kw.get('layer_idx', a[5] if len(a) > 5 else 0)    # (h, h_prev, m_b, gamma, dt, layer_idx)
                with torch.no_grad():
                    hc = h - h.mean(-1, keepdim=True)
                    norms[int(lay)] = float((hc.norm(dim=-1) / d ** 0.5).median())
                return out
            return wrapped
        model._layer_step_langevin = hook_step(model._layer_step_langevin)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        rng = np.random.default_rng(20261209)
        c0 = dict(CB.GRAM_SVD_FALLBACKS)
        model.train()
        for s in range(steps):
            xb, yb = g['get_batch'](g['val_ids'], B, T, rng)
            x, y = torch.from_numpy(xb), torch.from_numpy(yb)
            t0 = time.time()
            opt.zero_grad(set_to_none=True)
            loss = training_loss(model, g, x, y)
            loss.backward()
            fin = bool(torch.isfinite(loss)) and all(bool(torch.isfinite(p.grad).all())
                                                    for p in model.parameters() if p.grad is not None)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            rec['loss'].append(float(loss.detach())); rec['finite'].append(fin)
            rec['norms'].append([norms.get(l) for l in range(cfg.L)]); rec['sec'].append(time.time() - t0)
            print(f"{arm} step {s:3d} loss {rec['loss'][-1]:.4f} finite {fin} |h|/sqrt(d) "
                  + ' '.join('-' if v is None else f'{v:.2f}' for v in rec['norms'][-1])
                  + f"  ({rec['sec'][-1]:.1f}s)", flush=True)
            if not fin:
                break
        rec['gram_retries'] = {k: CB.GRAM_SVD_FALLBACKS[k] - c0[k] for k in c0}
        if arm == 'plain':                     # Cell 6's own ln_norm_probe, taken from the notebook, run once
            rec['cell6_ln_norm_probe'] = cell6_probe(model, g)
            print('cell 6 ln_norm_probe:', rec['cell6_ln_norm_probe'], flush=True)
        res['arms'][arm] = rec
        del model, opt
    res.pop('init', None)
    (out_dir / f"projection_layers_smoke_{opts.get('name', 'run')}.json").write_text(json.dumps(res, indent=2))
    print('done', json.dumps({a: {'last_loss': r['loss'][-1], 'all_finite': all(r['finite']),
                                  'gram_retries': r['gram_retries'], 'tag': r['variant_tag']}
                              for a, r in res['arms'].items()}), flush=True)


if __name__ == '__main__':
    main()
