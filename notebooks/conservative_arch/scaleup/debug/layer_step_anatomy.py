"""The layer step and the micro-batch loop of SR2-NP-L8, measured on the CPU (2026-12-04), for the deep dive in
companion_notes/deep_dives/layer_step_and_micro_batching/.

    THREADS=6 python3 layer_step_anatomy.py OUT_DIR FOLDER memory [ckpt=<file>]
    THREADS=6 python3 layer_step_anatomy.py OUT_DIR FOLDER accum [ckpt=<file>] [windows=2]

FOLDER is a ladder run folder in ~/Downloads, rebuilt from its tag by code_arm.build (OpenWebText validation tokens,
batch seed 20261009), in training mode. The loss is Cell 6's training loss (forward_with_vreg plus the register
repulsion): cross-entropy, LAMBDA_V times the V_theta regulariser, the Fock coupling regulariser and the repulsion
term, as the training loop builds it.

memory: one window of 512 tokens.
    (1) Layer checkpointing off. torch.autograd.graph.saved_tensors_hooks sees every tensor autograd saves for the
        backward pass during the forward; each is recorded with the component active when it was saved (the labels
        of eigensolve_routes.py's accounting) and the layer step it was saved in. A storage is counted once, and
        parameters not at all; of these, the ones the loss's autograd graph reaches are the activation memory the
        backward pass needs (the rest belong to branches whose outputs are discarded, freed during the forward).
    (2) Layer checkpointing on. The same forward, with torch.utils.checkpoint.checkpoint wrapped to record the
        inputs of each layer's segment and the hook recording what autograd keeps. Inside a segment the checkpoint's
        own hooks take precedence and keep nothing; the segment's inputs are saved before those hooks are entered,
        by torch's _NoopSaveInputs (ctx.save_for_backward), so the hook sees them: what it records is everything
        the checkpointed forward keeps, the segment inputs included.
    Both run the backward pass; the gradients of the two runs are compared (the checkpoint changes no arithmetic).
    (3) The forward of Cell 6's evaluate(): model.eval(), model(x, y) under torch.enable_grad(), checkpointing off,
        recorded the same way, then its weight-inert backward.
    (4) Cell 6's resonance check: a training-mode forward_with_vreg with no backward, the loss dropped and no
        pop_repulsion_loss(). The per-layer repulsion terms stay on the model until the next training forward; every
        saved tensor reachable from their autograd graphs is counted (each node's _saved_* attributes, storages once,
        parameters not at all).
    (5) Layer checkpointing on: the repulsion terms the backward pass's recompute appends to the model, and what
        they keep alive until the next training forward.
    (6) Cell 6's evaluate() binds the logits to `_`: the saved tensors reachable from them before and after its
        weight-inert backward.
    Written to memory.json.

accum: two micro-batches of `windows` windows each (default 2).
    (1) The gradient of one micro-batch holding both, and the gradient accumulated over the two micro-batches as
        Cell 6 accumulates it, (loss / 2).backward() each, compared parameter by parameter.
    (2) Clip-then-sum on the groups E and P (Cell 6, threshold 0.3): each micro-batch's own gradient of the group,
        its norm, the clipped sum, and the sum-then-clip result every other group gets (default threshold 1.0),
        with the angle between the two.
    (3) The per-group norms of the accumulated gradient, grouped as clip_grads_per_group groups them, with the
        overrides SR2-NP-L8's run printed.
    (4) The register repulsion's own gradient on the micro-batch holding both, per clip group, against the whole
        loss's: with no reverse channel the registers never enter the logits, so this term is their only effect on
        training (it reaches the token states through the creation gate's keys, which read h).
    Written to accum.json.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

DBG = Path(__file__).resolve().parent
sys.path.insert(0, str(DBG))
sys.path.insert(0, str(DBG.parent))
import eigensolve_routes as ER                     # noqa: E402  (build, the labels and the wrappers)
from grad_clip_utils import GradClipConfig, assign_clip_group   # noqa: E402

# SR2-NP-L8's per-group clip settings, as its run printed them (L8_SR2-NP_0.5B_OWT_32500steps_output.txt, line 15)
CLIP_CFG = GradClipConfig(default_clip=1.0, overrides={
    'V_phi': 0.3, 'log_tau': 0.3, 'creation_gate_qkv.logit_scale': 0.3, 'creation_gate': 0.3,
    'destruction_gate': 0.3, 'reverse_channel_scale': 0.1, 'reverse_ch': 0.1, 'register': 0.3, 'depth_code': 0.25})
CTS_GROUPS, CTS_THRESHOLD = ('E', 'P'), 0.3       # Cell 6: CLIP_THEN_SUM_GROUPS (untied), CLIP_THEN_SUM_THRESHOLD
LAYER = ['outside']


def training_loss(model, g, x, y):
    """Cell 6's forward_with_vreg plus the register repulsion the training loop adds (REGISTER_REPULSION)."""
    import torch.nn.functional as F
    h0 = model._embed(x)
    h_L, _ = model._stack_forward(h0, x, return_trajectory=False)
    ER.LABEL.append('head_and_loss')
    logits = model.compute_logits(h_L)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
    ER.LABEL.pop()
    ER.LABEL.append('v_regulariser')
    if g['LAMBDA_V'] > 0:
        xis = model.xi_module(h_L.detach())
        loss = loss + g['LAMBDA_V'] * (model.V_theta(xis, h_L).float() ** 2).mean()
    ER.LABEL.pop()
    if g['LAMBDA_FOCK_REG'] > 0:
        loss = loss - g['LAMBDA_FOCK_REG'] * torch.log(model.xi_module.alpha + g['FOCK_REG_EPS']).sum()
    if g.get('REGISTER_REPULSION'):
        loss = loss + model.pop_repulsion_loss()
    return loss


def label(model):
    """The accounting labels of eigensolve_routes.py, the register creation apart, and the layer index."""
    vt = model.V_theta
    for attr, lab in (('context_components', 'well_parameters'), ('harmonic_terms_lowrank', 'curvature_G'),
                      ('analytical_grad', 'forces')):
        ER._wrap_method(vt, attr, lab)
    for attr, lab in (('_layer_step_langevin', 'layer_glue'), ('_layer_step_langevin_core', 'layer_step_other'),
                      ('_layer_forces', 'forces'), ('_project', 'layernorm_project')):
        ER._wrap_method(model, attr, lab)
    ER._wrap_method(model.xi_module, 'forward', 'context_channels')
    ER._wrap_method(model.creation_gate_qkv, 'forward_prefix', 'registers')
    for name, lab in (('lowrank_modes', 'mode_solve'), ('damped_mode_coefficients', 'osc_coeffs'),
                      ('lowrank_damped_substep', 'exact_substeps'), ('ou_step', 'o_step')):
        ER._wrap_cb(name, lab)
    step = model._fock_layer_step                  # the depth-routing wrapper install_aniso_depth_routing set

    def layer_step(h, h_prev, r, salience, m_b, gamma, dt, layer_idx, *a, **k):
        LAYER.append(int(layer_idx)); ER.LABEL.append('fock_and_glue')
        try:
            return step(h, h_prev, r, salience, m_b, gamma, dt, layer_idx, *a, **k)
        finally:
            ER.LABEL.pop(); LAYER.pop()
    model._fock_layer_step = layer_step


class SavedRecorder:
    """Every tensor autograd saves in the forward: component, layer, shape, dtype, bytes of its storage (once).
    The recorder holds a reference to every storage it has seen until restrict() or release(), so that no address is
    freed and reused by another tensor while it records: a branch whose output is discarded frees its saved tensors
    during the forward, and without the references a later tensor at the same address would be taken for it."""

    def __init__(self, params):
        self.params, self.seen, self.rows, self.keep = params, set(), [], []

    def restrict(self, live):
        """Keep the rows whose storage is in `live` (reachable from the loss); return the bytes of all rows."""
        total = sum(r[4] for r in self.rows)
        self.rows = [r for r in self.rows if r[5] in live]
        self.release()
        return total

    def release(self):
        self.keep = []

    def pack(self, t):
        try:
            st = t.untyped_storage()
            ptr, nb = st.data_ptr(), st.nbytes()
        except (RuntimeError, NotImplementedError):
            return t
        if ptr in self.params or ptr in self.seen or nb == 0:
            return t
        self.seen.add(ptr)
        self.keep.append(t)
        self.rows.append([ER.LABEL[-1], LAYER[-1], list(t.shape), str(t.dtype).replace('torch.', ''), nb, ptr])
        return t

    def __enter__(self):
        self.ctx = torch.autograd.graph.saved_tensors_hooks(self.pack, lambda t: t)
        self.ctx.__enter__()
        return self

    def __exit__(self, *exc):
        self.ctx.__exit__(*exc)


def memory(out, folder, ckpt):
    torch.set_num_threads(int(os.environ.get('THREADS', '6')))
    model, g, ckpt = ER.build(out, folder, ckpt)
    model.train()
    label(model)
    params = {p.untyped_storage().data_ptr() for p in model.parameters()}
    rng = np.random.default_rng(20261009)
    xb, yb = g['get_batch'](g['val_ids'], 1, 512, rng)
    x, y = torch.from_numpy(xb), torch.from_numpy(yb)
    res = {'folder': folder, 'ckpt': ckpt, 'windows': 1, 'tokens': 512,
           'params': sum(p.numel() for p in model.parameters())}

    # (1) checkpointing off
    model.cfg.use_layer_checkpoint = False
    model.zero_grad(set_to_none=True)
    torch.manual_seed(0)
    rec = SavedRecorder(params)
    t0 = time.perf_counter()
    with rec:
        loss = training_loss(model, g, x, y)
    t1 = time.perf_counter()
    saved_all = rec.restrict(graph_kept([loss.grad_fn], params)[1])
    loss.backward()
    t2 = time.perf_counter()
    res['off'] = {'loss': float(loss), 'saved': [r[:5] for r in rec.rows], 'saved_all_bytes': saved_all,
                  'fwd_s': t1 - t0, 'bwd_s': t2 - t1}
    grads_off = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    del loss

    # (2) checkpointing on: what the checkpoint keeps (segment inputs) and what is saved outside the segments
    import torch.utils.checkpoint as TUC
    orig_ckpt = TUC.checkpoint
    seg = []

    def ckpt_rec(fn, *args, **kw):
        ins = []
        for a in args:
            if isinstance(a, torch.Tensor):
                st = a.untyped_storage()
                ins.append([list(a.shape), str(a.dtype).replace('torch.', ''), st.nbytes(), st.data_ptr() in params])
        seg.append({'layer': len(seg), 'inputs': ins})
        return orig_ckpt(fn, *args, **kw)
    TUC.checkpoint = ckpt_rec
    model.cfg.use_layer_checkpoint = True
    model.zero_grad(set_to_none=True)
    torch.manual_seed(0)
    rec = SavedRecorder(params)
    try:
        t0 = time.perf_counter()
        with rec:
            loss = training_loss(model, g, x, y)
        t1 = time.perf_counter()
        loss.backward()
        t2 = time.perf_counter()
    finally:
        TUC.checkpoint = orig_ckpt
    diff = max(float((p.grad - grads_off[n]).abs().max() / grads_off[n].abs().max().clamp_min(1e-30))
               for n, p in model.named_parameters() if p.grad is not None)
    rec.release()
    res['on'] = {'loss': float(loss), 'saved_outside': [r[:5] for r in rec.rows], 'segments': seg, 'fwd_s': t1 - t0,
                 'bwd_s': t2 - t1, 'grad_max_rel_diff_vs_off': diff}
    del loss

    # (3) evaluate()'s forward (Cell 6): model.eval(), model(x, y) under torch.enable_grad(), checkpointing off
    model.cfg.use_layer_checkpoint = False
    model.eval()
    model.zero_grad(set_to_none=True)
    rec = SavedRecorder(params)
    with torch.enable_grad():
        with rec:
            ER.LABEL.append('eval_forward')
            _, loss = model(x, y)
            ER.LABEL.pop()
        saved_all = rec.restrict(graph_kept([loss.grad_fn], params)[1])
        loss.backward()
    model.train()
    res['eval'] = {'loss': float(loss), 'saved': [r[:5] for r in rec.rows], 'saved_all_bytes': saved_all}
    del loss

    # (4) Cell 6's resonance check: a training-mode forward_with_vreg with no backward, its loss dropped and no
    # pop_repulsion_loss(). What the repulsion terms left on the model keep alive: every saved tensor reachable from
    # their autograd graphs (each node's _saved_* attributes), storages once, parameters not at all.
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        h0 = model._embed(x)
        h_L, _ = model._stack_forward(h0, x, return_trajectory=False)
        logits = model.compute_logits(h_L)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss = loss + g['LAMBDA_V'] * (model.V_theta(model.xi_module(h_L.detach()), h_L).float() ** 2).mean()
    del loss, logits, h_L, h0
    terms = list(model._repulsion_terms)
    n_nodes, st, kept = graph_kept([t.grad_fn for t in terms], params)
    res['leftover_repulsion'] = {'terms': len(terms), 'graph_nodes': n_nodes, 'storages': len(st), 'bytes': kept}
    model._repulsion_terms = []

    # (5) checkpointing on: what the backward pass's recompute leaves on the model (the repulsion terms it appends)
    model.cfg.use_layer_checkpoint = True
    model.zero_grad(set_to_none=True)
    loss = training_loss(model, g, x, y)           # pops the forward's terms
    loss.backward()
    del loss
    terms = list(model._repulsion_terms)
    n_nodes, st, kept = graph_kept([t.grad_fn for t in terms], params)
    res['recompute_repulsion'] = {'terms': len(terms), 'graph_nodes': n_nodes, 'storages': len(st), 'bytes': kept}
    model._repulsion_terms = []

    # (6) evaluate() binds the logits to `_`: what they keep reachable before and after the weight-inert backward
    model.cfg.use_layer_checkpoint = False
    model.eval()
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        _, loss = model(x, y)
    before = graph_kept([_.grad_fn], params)[2]
    loss.backward()
    after = graph_kept([_.grad_fn], params)[2]
    model.train()
    model.zero_grad(set_to_none=True)
    res['eval_logits'] = {'bytes_before_backward': before, 'bytes_after_backward': after}
    (Path(out) / 'memory.json').write_text(json.dumps(res))
    summary_memory(out)


def graph_kept(roots, params):
    """Saved tensors reachable from autograd nodes: (number of nodes, set of storage addresses, bytes), storages
    once, parameters not at all. A node's saved tensors are its _saved_* attributes (saved_tensors for a custom
    Function); after a backward pass has freed them, reading one raises, and the tensor counts as gone. Not for a
    checkpointed graph: reading a saved tensor inside a segment starts its recompute."""
    nodes, st_seen, kept = {}, set(), 0           # id -> node keeps the Python wrappers alive, so ids stay unique
    stack = list(roots)
    while stack:
        n = stack.pop()
        if n is None or id(n) in nodes:
            continue
        nodes[id(n)] = n
        for a in [a for a in dir(n) if a.startswith('_saved_')] + ['saved_tensors']:
            try:
                v = getattr(n, a)
            except Exception:
                continue
            for t in (v if isinstance(v, (tuple, list)) else [v]):
                if isinstance(t, torch.Tensor):
                    st = t.untyped_storage()
                    if st.data_ptr() not in params and st.data_ptr() not in st_seen:
                        st_seen.add(st.data_ptr()); kept += st.nbytes()
        stack.extend(f for f, _ in n.next_functions)
    return len(nodes), st_seen, kept


def summary_memory(out, *_):
    R = json.loads((Path(out) / 'memory.json').read_text())
    off = R['off']['saved']
    tot = sum(r[4] for r in off)
    print(f'MEMORY  one window of 512 tokens, training loss, {R["params"]:,} parameters')
    print(f'  checkpointing off: {len(off):,} saved storages reachable from the loss, {tot / 2**20:.1f} MiB '
          f'({tot * 16 / 2**30:.2f} GiB at 16 windows); all saved in the forward {R["off"]["saved_all_bytes"] / 2**20:.1f} '
          f'MiB; forward {R["off"]["fwd_s"]:.1f} s, backward {R["off"]["bwd_s"]:.1f} s')
    by_layer, by_comp = {}, {}
    for comp, lay, shape, dt, nb in off:
        by_layer[str(lay)] = by_layer.get(str(lay), 0) + nb
        by_comp[comp] = by_comp.get(comp, 0) + nb
    print('    by layer (MiB): ' + '  '.join(f'{k}:{v / 2**20:.1f}' for k, v in by_layer.items()))
    for k, v in sorted(by_comp.items(), key=lambda kv: -kv[1]):
        print(f'    {k:20s} {v / 2**20:8.1f} MiB  {100 * v / tot:5.1f}%')
    big = sorted(off, key=lambda r: -r[4])[:12]
    print('    largest saved tensors: ' + '; '.join(f'{r[0]}@{r[1]} {tuple(r[2])} {r[3]} {r[4] / 2**20:.1f} MiB' for r in big))
    on = R['on']
    seg_in = sum(i[2] for s in on['segments'] for i in s['inputs'] if not i[3])
    kept = sum(r[4] for r in on['saved_outside'])
    print(f'  checkpointing on: {len(on["segments"])} segments; kept {kept / 2**20:.1f} MiB '
          f'({kept * 16 / 2**30:.2f} GiB at 16 windows), of it the segment inputs {seg_in / 2**20:.1f} MiB (storages '
          f'counted per segment); forward {on["fwd_s"]:.1f} s, backward {on["bwd_s"]:.1f} s; '
          f'gradients vs off: max rel diff {on["grad_max_rel_diff_vs_off"]:.1e}')
    s0 = on['segments'][1] if len(on['segments']) > 1 else on['segments'][0]
    print('    segment inputs (layer 1): ' + '; '.join(f'{tuple(i[0])} {i[1]} {i[2] / 2**20:.2f} MiB' for i in s0['inputs']))
    if 'eval' in R:
        ev = R['eval']['saved']
        et = sum(r[4] for r in ev)
        bc = {}
        for comp, lay, shape, dt, nb in ev:
            bc[comp] = bc.get(comp, 0) + nb
        print(f'  evaluate()\'s forward (model.eval(), model(x, y)), checkpointing off: reachable from the loss '
              f'{et / 2**20:.1f} MiB ({et * 16 / 2**30:.2f} GiB at 16 windows), all saved in the forward '
              f'{R["eval"]["saved_all_bytes"] / 2**20:.1f} MiB; reachable by component: '
              + '  '.join(f'{k}:{v / 2**20:.0f}' for k, v in sorted(bc.items(), key=lambda kv: -kv[1])))
    if 'leftover_repulsion' in R:
        lr = R['leftover_repulsion']
        print(f'  after a training-mode forward with no backward and no pop_repulsion_loss() (the resonance check): '
              f'{lr["terms"]} repulsion terms left on the model, {lr["graph_nodes"]:,} graph nodes, {lr["storages"]:,} '
              f'saved storages kept alive, {lr["bytes"] / 2**20:.1f} MiB ({lr["bytes"] * 16 / 2**30:.2f} GiB, '
              f'{lr["bytes"] * 16 / 1e9:.1f} GB at 16 windows)')
    if 'recompute_repulsion' in R:
        rr = R['recompute_repulsion']
        print(f'  after a training step with checkpointing on: {rr["terms"]} repulsion term(s) appended by the '
              f'recompute left on the model, {rr["bytes"] / 2**20:.1f} MiB kept ({rr["bytes"] * 16 / 1e9:.2f} GB at '
              f'16 windows)')
    if 'eval_logits' in R:
        el = R['eval_logits']
        print(f'  evaluate()\'s logits bound to `_`: {el["bytes_before_backward"] / 2**20:.1f} MiB of saved tensors '
              f'reachable before the weight-inert backward ({el["bytes_before_backward"] * 16 / 2**30:.2f} GiB at 16 '
              f'windows), {el["bytes_after_backward"] / 2**20:.1f} MiB after it')


def accum(out, folder, ckpt):
    torch.set_num_threads(int(os.environ.get('THREADS', '6')))
    W = int(next((a[8:] for a in sys.argv[4:] if a.startswith('windows=')), 2))
    model, g, ckpt = ER.build(out, folder, ckpt)
    model.train()
    model.cfg.use_layer_checkpoint = True          # memory only: the arithmetic is the same (memory mode checks it)
    rng = np.random.default_rng(20261009)
    mbs = [g['get_batch'](g['val_ids'], W, 512, rng) for _ in range(2)]
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    res = {'folder': folder, 'ckpt': ckpt, 'windows_per_microbatch': W}

    # (1a) one micro-batch holding both
    model.zero_grad(set_to_none=True)
    torch.manual_seed(0)
    x = torch.from_numpy(np.concatenate([mbs[0][0], mbs[1][0]]))
    y = torch.from_numpy(np.concatenate([mbs[0][1], mbs[1][1]]))
    t0 = time.perf_counter()
    loss = training_loss(model, g, x, y)
    loss.backward()
    res['joint'] = {'loss': float(loss), 'secs': time.perf_counter() - t0}
    g_joint = {n: p.grad.detach().clone() for n, p in named if p.grad is not None}

    # (1b) two micro-batches, accumulated as Cell 6 does; (2) each one's own E and P gradient on the way
    model.zero_grad(set_to_none=True)
    torch.manual_seed(0)
    own = {k: [] for k in CTS_GROUPS}
    cts = {}
    groups = {k: [p for n, p in named if assign_clip_group(n, CLIP_CFG)[0] == k] for k in CTS_GROUPS}
    losses = []
    t0 = time.perf_counter()
    for xb, yb in mbs:
        before = {k: [p.grad.detach().clone() if p.grad is not None else None for p in ps] for k, ps in groups.items()}
        loss = training_loss(model, g, torch.from_numpy(xb), torch.from_numpy(yb))
        (loss / 2).backward()
        losses.append(float(loss))
        for k, ps in groups.items():
            mine = [p.grad.detach() - (b if b is not None else 0) for p, b in zip(ps, before[k])]
            own[k].append(mine)
    res['accumulated'] = {'losses': losses, 'secs': time.perf_counter() - t0}
    g_acc = {n: p.grad.detach().clone() for n, p in named if p.grad is not None}
    per_param = []
    for n, ga in g_acc.items():
        gj = g_joint[n]
        per_param.append([n, float((ga - gj).norm() / gj.norm().clamp_min(1e-30)), float(gj.norm())])
    res['accumulated']['rel_diff_vs_joint'] = per_param

    # (2) clip-then-sum vs sum-then-clip on E and P
    def norm(ts):
        return math.sqrt(sum(float(t.double().pow(2).sum()) for t in ts))
    clip_rows = {}
    for k in CTS_GROUPS:
        g1, g2 = own[k]
        n1, n2 = norm(g1), norm(g2)
        c1, c2 = min(1.0, CTS_THRESHOLD / (n1 + 1e-6)), min(1.0, CTS_THRESHOLD / (n2 + 1e-6))
        cts_sum = [c1 * a + c2 * b for a, b in zip(g1, g2)]
        raw = [a + b for a, b in zip(g1, g2)]
        n_raw = norm(raw)
        stc = [t * min(1.0, CLIP_CFG.default_clip / (n_raw + 1e-6)) for t in raw]
        n_cts, n_stc = norm(cts_sum), norm(stc)
        dot = sum(float((a.double() * b.double()).sum()) for a, b in zip(cts_sum, stc))
        ang = math.degrees(math.acos(max(-1.0, min(1.0, dot / max(n_cts * n_stc, 1e-30)))))
        clip_rows[k] = {'own_norms': [n1, n2], 'clip_factors': [c1, c2], 'sum_norm': n_raw,
                        'clip_then_sum_norm': n_cts, 'sum_then_clip_norm': n_stc, 'angle_deg': ang,
                        'shapes': [list(t.shape) for t in g1]}
        cts[k] = cts_sum
    res['clip_then_sum'] = clip_rows

    # (3) per-group norms of the accumulated gradient (E and P with their clip-then-sum totals spliced in)
    grp = {}
    for n, p in named:
        if n not in g_acc:
            continue
        key, thr = assign_clip_group(n, CLIP_CFG)
        e = grp.setdefault(key, {'threshold': thr, 'sq': 0.0, 'tensors': 0, 'numel': 0})
        e['tensors'] += 1; e['numel'] += p.numel()
        if key in cts:
            continue
        e['sq'] += float(g_acc[n].double().pow(2).sum())
    for k in cts:
        grp[k]['sq'] = norm(cts[k]) ** 2
    res['groups'] = {k: {'threshold': v['threshold'], 'norm': math.sqrt(v['sq']), 'tensors': v['tensors'],
                         'numel': v['numel']} for k, v in grp.items()}
    res['no_grad'] = [n for n, p in named if n not in g_acc]

    # (4) the register repulsion's own gradient on the joint micro-batch, per clip group, against the whole loss's:
    # the registers never enter the logits (no reverse channel), so this is their only effect on training
    model.zero_grad(set_to_none=True)
    torch.manual_seed(0)
    h0 = model._embed(x)
    model._stack_forward(h0, x, return_trajectory=False)
    rep_loss = model.pop_repulsion_loss()
    rep_loss.backward()
    g_rep = {n: p.grad.detach().clone() for n, p in named if p.grad is not None}
    share = {}
    for n, p in named:
        if n not in g_joint:
            continue
        key, _ = assign_clip_group(n, CLIP_CFG)
        e = share.setdefault(key, [0.0, 0.0])
        e[0] += float(g_rep[n].double().pow(2).sum()) if n in g_rep else 0.0
        e[1] += float(g_joint[n].double().pow(2).sum())
    res['repulsion'] = {'value': float(rep_loss), 'by_group': {k: [math.sqrt(a), math.sqrt(b)] for k, (a, b) in share.items()},
                        'params_reached': len(g_rep), 'params_total': len(named)}
    (Path(out) / 'accum.json').write_text(json.dumps(res))
    summary_accum(out)


def summary_accum(out, *_):
    R = json.loads((Path(out) / 'accum.json').read_text())
    W = R['windows_per_microbatch']
    pp = R['accumulated']['rel_diff_vs_joint']
    worst = max(pp, key=lambda r: r[1])
    print(f'ACCUM  two micro-batches of {W} windows against one of {2 * W}: losses {R["accumulated"]["losses"]} '
          f'(joint {R["joint"]["loss"]:.5f}); largest relative gradient difference {worst[1]:.1e} ({worst[0]}), '
          f'median {sorted(r[1] for r in pp)[len(pp) // 2]:.1e} over {len(pp)} tensors')
    for k, c in R['clip_then_sum'].items():
        print(f'  {k}: own norms {c["own_norms"][0]:.4f} {c["own_norms"][1]:.4f}  factors {c["clip_factors"][0]:.3f} '
              f'{c["clip_factors"][1]:.3f}  raw sum {c["sum_norm"]:.4f}  clip-then-sum {c["clip_then_sum_norm"]:.4f}  '
              f'sum-then-clip {c["sum_then_clip_norm"]:.4f}  angle {c["angle_deg"]:.1f} deg')
    print('  groups: ' + '  '.join(f'{k}={v["norm"]:.3f}/{v["threshold"]:g} ({v["tensors"]})'
                                   for k, v in sorted(R['groups'].items(), key=lambda kv: -kv[1]['norm'])))
    if R['no_grad']:
        print(f'  parameters without a gradient: {R["no_grad"]}')
    rp = R['repulsion']
    print(f'  repulsion term {rp["value"]:.2e}: reaches {rp["params_reached"]} of {rp["params_total"]} parameter tensors; '
          'its gradient norm against the whole loss\'s, per group: '
          + '  '.join(f'{k}={a:.2e}/{b:.2e}' for k, (a, b) in sorted(rp['by_group'].items(), key=lambda kv: -kv[1][1])))


if __name__ == '__main__':
    OUT, FOLDER, MODE = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3]
    CKPT = next((a[5:] for a in sys.argv[4:] if a.startswith('ckpt=')), None)
    OUT.mkdir(parents=True, exist_ok=True)
    {'memory': memory, 'accum': accum, 'summary_memory': summary_memory,
     'summary_accum': summary_accum}[MODE](OUT, FOLDER, CKPT)
