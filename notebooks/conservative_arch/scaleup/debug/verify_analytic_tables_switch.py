"""Switch check: frozen analytic tables with trained maps, without and with the head's trained gain
(ANALYTIC_TABLES = 'spectral', the arm SR2-NP-AT, and 'spectral_gain'; 2026-12-26).

  python3 verify_analytic_tables_switch.py OUT_DIR

Builds models through the ladder notebook's own Cells 0-5b on the CPU, with no checkpoint: the parameters are
as the cells initialise them. Needs the tables file that debug/analytic_tables.py (stage arm) writes, where
copy_split.tag_repl looks for it, and the ladder's validation tokens (gradcheck_vphi_xi_paths.VAL). Writes only
under OUT_DIR.

OFF (ANALYTIC_TABLES = 'none', the default):
  1. Cell 0 gives the tags of SR2-NP's and SR2-NP-T's run folders, as before the switch existed
  2. SR2-NP builds with trained tables: nn.Embedding and nn.Linear, 76,434,307 parameters
ON (SR2-NP's Cell 0 plus ANALYTIC_TABLES = 'spectral', as copy_split.tag_repl rebuilds it from the arm's tag):
  3. the tag is SR2-NP's with 'atspec' for 'untied'; Cell 0 and Cell 5 print their [tables] lines
  4. 38,131,843 parameters as Cell 5 counts them, with the same fixed scalars as SR2-NP; the only names that
     change are E.weight and lm_head.weight, replaced by E.map and lm_head.map, and every other parameter keeps
     its shape
  5. the tables are the file's arrays, are buffers, and are not in the state dict
  6. the function: with every other parameter copied over, the arm gives the logits of SR2-NP whose two tables
     are set to E0 A and W0 B, at A = B = I and at random A, B
  7. one backward pass: both maps receive a gradient; under Cell 6's overrides they fall in the clip groups 'E'
     and 'lm_head'; both are matrices, so Cell 6 gives them the tables' weight decay
  8. a state dict saved from the arm loads strictly into a second arm model and gives the same logits
  9. refusals: a table with another checksum and a missing file (Cell 5); tied embeddings and an unknown value
     (Cell 0)
 10. the clip report (CLIP_REPORT; Cell 6's own code, cut from the notebook): on by default for the arm and off
     for SR2-NP; over three optimizer steps of two microbatches, run in Cell 6's order, its counts, means,
     largest norms, clipped shares and kept factors equal the ones computed here from the same clips; the
     maps' line reports that they moved; the readings are cleared after a report; forced on for SR2-NP it
     reports the clips and no maps
GAIN (the arm SR2-NP-AT-G: SR2-NP's Cell 0 plus ANALYTIC_TABLES = 'spectral_gain', the arm plus one trained number per token type,
lm_head.gain, started at 1, that multiplies the type's logit before the output bias is added):
 11. the tag is SR2-NP's with 'atgain' for 'untied'; Cell 0 and Cell 5 print their [tables] lines, with the
     gain's
 12. 38,182,100 parameters: the arm's and lm_head.gain, a vector of 50,257 ones that is in the state dict;
     every other parameter keeps its name and shape
 13. the function: with the arm's parameters copied over and the gain at 1, the logits are the arm's, bit for
     bit; at random gains and maps they are g_y (z_y - b_y) + b_y from the arm's logits z and the output bias
     b, and they are the logits of SR2-NP whose tables are set to E0 A and diag(g) W0 B (lm_head.weight)
 14. one backward pass: the gain receives a gradient; it falls in the clip group 'lm_head'; Cell 6's own
     split_decay_params (cut from the notebook) keeps it out of weight decay and leaves both maps in
 15. a saved state dict restores the model; the arm's state does not load strictly into it, nor its state
     into the arm (the one key lm_head.gain), so a checkpoint cannot be read by the wrong model unnoticed
 16. the clip report adds a [gain] line: after three optimizer steps the gain has moved, its five quantiles
     are in order, and the arm's report (check 10) carries no gain
Reported, not checked: the loss before any step on validation windows, for SR2-NP, the arm and the arm with the
gain; the gradient norms of the head's map and gain on two windows.
"""
import contextlib, copy, io, json, os, re, shutil, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DBG = Path(__file__).resolve().parent
sys.path.insert(0, str(DBG)); sys.path.insert(0, str(DBG.parent))
import gradcheck_vphi_xi_paths as G        # the notebook's cells, VAL, OUT (from OUT_DIR)
import verify_vphi_xi_grad_path as V       # Cell 5b
from grad_clip_utils import GradClipConfig, assign_clip_group, clip_grads_per_group
from spectral_tables import SpectralEmbedding, SpectralHead

_P = 'semsimula_fock_cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2_L2probe_ob_'
_S = '_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn'
SR2NP, SR2NP_T, SR2NP_AT, SR2NP_GAIN = _P + 'untied' + _S, _P + 'tied' + _S, _P + 'atspec' + _S, _P + 'atgain' + _S
N_SR2NP, N_ARM, N_GAIN, VOCAB = 76_434_307, 38_131_843, 38_182_100, 50_257
OK = []


def check(name, cond, detail=''):
    OK.append(bool(cond))
    print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f'  ({detail})' if detail else ''))


def load_tag_repl():
    """copy_split.tag_repl without running the script's modes."""
    src = (DBG / 'copy_split.py').read_text()
    src = src[:src.index("\nif MODE == 'nll':")]
    ns = {'__name__': 'copy_split', '__file__': str(DBG / 'copy_split.py')}
    argv, sys.argv = sys.argv, ['copy_split.py', str(G.OUT), 'probe']
    try:
        exec(compile(src, str(DBG / 'copy_split.py'), 'exec'), ns)
    finally:
        sys.argv = argv
    return ns['tag_repl']


def run_cells(repl, cell0_only=False):
    """Cell 0 with the replacements, then Cells 1-5b. Returns (globals, printed text). No checkpoint is loaded."""
    c0 = G.cells['Cell 0:']
    for old, new in repl:
        assert c0.count(old) == 1, old
        c0 = c0.replace(old, new)
    os.chdir(G.REPO / 'notebooks/conservative_arch/scaleup')
    g = {'__name__': '__main__'}
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(G.strip(c0), 'Cell0', 'exec'), g)
        if cell0_only:
            return g, out.getvalue()
        exec(compile(G.strip(G.cells['Cell 1:']), 'Cell1', 'exec'), g)
        g['CKPT_DIR'] = G.OUT / 'no_checkpoints'; g['CKPT_DIR'].mkdir(parents=True, exist_ok=True)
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
    return g, out.getvalue()


def refuses(repl, error, text, cell0_only=False):
    try:
        run_cells(repl, cell0_only=cell0_only)
    except error as e:
        return text in str(e)
    return False


def clip_report_code(model, cfg, tables, force=None):
    """Cell 6's clip-report block, cut from the notebook and run on `model`; returns its namespace."""
    c6 = next(s for s in (''.join(c['source']) for c in json.load(open(G.NB))['cells']) if s.startswith('# == Cell 6:'))
    src = c6[c6.index('# -- Clip report (2026-12-26'):c6.index('# SS49.8/SS50: resolve log_tau once')]
    cts = {}
    for n, p in model.named_parameters():               # as Cell 6 builds _CLIP_THEN_SUM_PARAMS, untied
        key, _ = assign_clip_group(n, cfg)
        if p.requires_grad and key in ('E', 'P'):
            cts.setdefault(key, []).append(p)
    ns = {'model': model, 'math': __import__('math'), 'torch': torch, 'PER_GROUP_CLIP': True, 'LOG_INTERVAL': 50,
          'ANALYTIC_TABLES': tables, 'CLIP_REPORT': force, 'CLIP_THEN_SUM_THRESHOLD': 0.3,
          'assign_clip_group': assign_clip_group, '_GRAD_CLIP_CFG': cfg, '_CLIP_THEN_SUM_PARAMS': cts}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(src, 'Cell6:clip_report', 'exec'), ns)
    return ns


def train_steps(model, ns, cfg, x, y, steps=3, accum=2):
    """Optimizer steps in Cell 6's order: per microbatch the backward and the clip of the clip_then_sum groups,
    then their sum put back, then clip_grads_per_group. Returns the norms this function saw itself."""
    cts, cap = ns['_CLIP_THEN_SUM_PARAMS'], ns['CLIP_THEN_SUM_THRESHOLD']
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.2e-3, betas=(0.9, 0.95), weight_decay=0.01)
    seen = {}
    model.train()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        run = {}
        for mb in range(accum):
            i = (step * accum + mb) % (len(x) // 2) * 2
            (model(x[i:i + 2, :128], y[i:i + 2, :128])[1] / accum).backward()
            if hasattr(model, 'pop_repulsion_loss'):
                model.pop_repulsion_loss()
            for gparams in cts.values():
                gn = nn.utils.clip_grad_norm_(gparams, cap)
                if ns['_CLIP_REPORT']:
                    ns['_clip_rep_note'](ns['_clip_rep_mb'], ns['_CLIP_REP_KEY'][id(gparams)], float(gn), cap)
                seen.setdefault(ns['_CLIP_REP_KEY'][id(gparams)] + '/microbatch', []).append((float(gn), cap))
                for p in gparams:
                    run[id(p)] = run.get(id(p), 0) + p.grad.detach().clone()
                    p.grad.zero_()
        for gparams in cts.values():
            for p in gparams:
                p.grad = run[id(p)]
        _, pg = clip_grads_per_group(model, cfg)
        if ns['_CLIP_REPORT']:
            for gk, thr in ns['_CLIP_REP_THR'].items():
                if gk in pg:
                    ns['_clip_rep_note'](ns['_clip_rep_step'], gk, pg[gk], thr)
        for gk in ('E', 'lm_head', 'P'):
            seen.setdefault(gk + '/step', []).append((pg[gk], cfg.default_clip))
        opt.step()
    model.zero_grad(set_to_none=True)
    return seen


def windows(n, T=512):
    val = np.load(G.VAL)
    st = (np.arange(n) * ((len(val) - T - 1) / n)).astype(np.int64)
    xy = np.stack([val[s:s + T + 1] for s in st]).astype(np.int64)
    return torch.from_numpy(xy[:, :T]), torch.from_numpy(xy[:, 1:])


def logits(model, x):
    model.eval()
    with torch.enable_grad():              # the layer step takes forces as autograd gradients
        return model(x)[0].detach()


def loss(model, x, y):
    return float(np.mean([F.cross_entropy(logits(model, x[i:i + 1])[0], y[i]).item() for i in range(len(x))]))


if __name__ == '__main__':
    torch.set_num_threads(4)
    res = G.REPO / 'notebooks/conservative_arch/scaleup/results'
    had = {p.name for p in res.iterdir()}
    tag_repl = load_tag_repl()
    tag = lambda folder: folder[len('semsimula_fock_cfc_baoab_owt_'):]
    x, y = windows(8)
    xs = x[:2, :128]

    print("OFF (ANALYTIC_TABLES = 'none')")
    for name, folder in (('SR2-NP', SR2NP), ('SR2-NP-T', SR2NP_T)):
        g, _ = run_cells(tag_repl(folder)[0], cell0_only=True)
        check(f"1. Cell 0 gives {name}'s tag", g['_variant_tag'] == tag(folder))
    g0, out0 = run_cells(tag_repl(SR2NP)[0])
    m0 = g0['model']
    check('2. SR2-NP builds with trained tables',
          type(m0.E) is nn.Embedding and type(m0.lm_head) is nn.Linear and m0.num_params() == N_SR2NP
          and '[tables]' not in out0, f'{m0.num_params():,} parameters')

    print("ON (ANALYTIC_TABLES = 'spectral')")
    repl, want = tag_repl(SR2NP_AT)
    g1, out1 = run_cells(repl)
    m1 = g1['model']
    m2 = copy.deepcopy(m1)                 # for check 8; copied before any forward pass leaves tensors on the model
    start1 = copy.deepcopy(m1.state_dict())                       # the arm as built, for the gain's checks
    check("3. the tag carries 'atspec' for 'untied'", g1['_variant_tag'] == want == tag(SR2NP).replace('_untied_', '_atspec_'))
    check('3. Cell 0 and Cell 5 print their [tables] lines',
          "[tables] ANALYTIC_TABLES='spectral'" in out1 and '[tables] FROZEN spectral tables' in out1
          and f'{N_SR2NP:,} -> {N_ARM:,} parameters' in out1)
    print('      ' + '\n      '.join(l.strip() for l in out1.splitlines() if '[tables]' in l))
    p0 = {n: tuple(p.shape) for n, p in m0.named_parameters()}
    p1 = {n: tuple(p.shape) for n, p in m1.named_parameters()}
    fixed0 = {n: p.numel() for n, p in m0.named_parameters() if not p.requires_grad}
    fixed1 = {n: p.numel() for n, p in m1.named_parameters() if not p.requires_grad}
    check('4. parameters, as Cell 5 counts them', m1.num_params() == N_ARM and fixed0 == fixed1,
          f"{m1.num_params():,}; of these, fixed in both models: {sum(fixed1.values())} ({', '.join(fixed1) or 'none'})")
    check('4. only the two tables change names',
          set(p0) - set(p1) == {'E.weight', 'lm_head.weight'} and set(p1) - set(p0) == {'E.map', 'lm_head.map'}
          and all(p0[n] == p1[n] for n in set(p0) & set(p1)) and p1['E.map'] == p1['lm_head.map'] == (384, 384))
    z = np.load(Path(g1['ANALYTIC_TABLES_FILE']))
    sd = m1.state_dict()
    check("5. the tables are the file's, as buffers outside the state dict",
          isinstance(m1.E, SpectralEmbedding) and isinstance(m1.lm_head, SpectralHead)
          and torch.equal(m1.E.table, torch.from_numpy(z['input'])) and torch.equal(m1.lm_head.table, torch.from_numpy(z['output']))
          and not m1.E.table.requires_grad and not m1.lm_head.table.requires_grad
          and not any('table' in k for k in sd) and {'E.map', 'lm_head.map'} <= set(sd)
          and torch.equal(m1.E.map, torch.eye(384)) and torch.equal(m1.lm_head.map, torch.eye(384)))

    # 6. the same function as trained tables holding E0 A and W0 B
    twin = copy.deepcopy(m0)
    r = twin.load_state_dict({k: v for k, v in sd.items() if not k.endswith('.map')}, strict=False)
    assert set(r.missing_keys) == {'E.weight', 'lm_head.weight'} and not r.unexpected_keys, r
    gen = torch.Generator().manual_seed(20261226)
    worst = {}
    for label, noise in (('identity', 0.0), ('random', 0.05)):
        with torch.no_grad():
            m1.E.map.copy_(torch.eye(384) + noise * torch.randn(384, 384, generator=gen))
            m1.lm_head.map.copy_(torch.eye(384) + noise * torch.randn(384, 384, generator=gen))
            twin.E.weight.copy_(m1.E.table @ m1.E.map)
            twin.lm_head.weight.copy_(m1.lm_head.table @ m1.lm_head.map)
        worst[label] = (logits(m1, xs) - logits(twin, xs)).abs().max().item()
    check('6. the arm is SR2-NP with tables E0 A and W0 B', worst['identity'] < 1e-5 and worst['random'] < 2e-3,
          f"largest logit difference {worst['identity']:.1e} at the identity, {worst['random']:.1e} at random maps")
    with torch.no_grad():
        m1.E.map.copy_(torch.eye(384)); m1.lm_head.map.copy_(torch.eye(384))

    # 7. gradients and optimizer groups
    m1.train(); torch.manual_seed(7)
    m1(x[:2], y[:2])[1].backward()
    ge, gw = m1.E.map.grad, m1.lm_head.map.grad
    c6 = next(s for s in (''.join(c['source']) for c in json.load(open(G.NB))['cells']) if s.startswith('# == Cell 6:'))
    blk = c6[c6.index('GRAD_CLIP_OVERRIDES = {'):]
    keys = re.findall(r"^\s+'([^']+)':", blk[:blk.index('\n}')], flags=re.M) + re.findall(r"GRAD_CLIP_OVERRIDES\['([^']+)'\]", c6)
    assert len(keys) >= 10, keys                # Cell 6's overrides, matched as substrings of a parameter's name
    cfg = GradClipConfig(default_clip=1.0, overrides={k: 0.3 for k in keys})
    check('7. both maps receive a gradient, in the clip groups E and lm_head',
          ge is not None and gw is not None and ge.norm() > 0 and gw.norm() > 0
          and assign_clip_group('E.map', cfg)[0] == 'E' and assign_clip_group('lm_head.map', cfg)[0] == 'lm_head'
          and m1.E.map.ndim == m1.lm_head.map.ndim == 2 and m1.E.table.grad is None,
          f'gradient norms {ge.norm():.2f} and {gw.norm():.2f} on two windows')
    m1.zero_grad(set_to_none=True)

    # 8. save and load
    with torch.no_grad():
        m1.E.map.add_(0.05 * torch.randn(384, 384, generator=gen)); m1.lm_head.map.add_(0.05 * torch.randn(384, 384, generator=gen))
    f = G.OUT / 'arm_state.pt'
    torch.save({'model_state_dict': m1.state_dict()}, f)
    with torch.no_grad():
        m2.E.map.zero_(); m2.lm_head.map.zero_()
    m2.load_state_dict(torch.load(f, map_location='cpu')['model_state_dict'], strict=True)
    mb = f.stat().st_size / 1e6
    check('8. a saved state dict restores the arm', torch.equal(logits(m1, xs), logits(m2, xs)),
          f'{mb:.0f} MB on disk; the tables are not in it')
    f.unlink()
    with torch.no_grad():
        m1.E.map.copy_(torch.eye(384)); m1.lm_head.map.copy_(torch.eye(384))

    # 9. refusals
    base = tag_repl(SR2NP)[0]
    on = (("ANALYTIC_TABLES        = 'none'", "ANALYTIC_TABLES        = 'spectral'"),)
    sums = g1['ANALYTIC_TABLES_SHA256']
    bad_sum = tuple(r_ for r_ in repl) + ((f"'input':  '{sums['input']}'", "'input':  '" + '0' * 64 + "'"),)
    check('9. Cell 5 refuses a table with another checksum', refuses(bad_sum, RuntimeError, 'SHA-256'))
    check('9. Cell 5 refuses a missing file', refuses(
        base + on + (("ANALYTIC_TABLES_FILE   = 'spectral_tables_owt_a1_r384.npz'", "ANALYTIC_TABLES_FILE   = 'no_such_tables.npz'"),),
        FileNotFoundError, 'not found'))
    check('9. Cell 0 refuses tied embeddings', refuses(
        base + on + (('TIE_EMBEDDINGS  = False', 'TIE_EMBEDDINGS  = True'),), ValueError, 'untied head', cell0_only=True))
    check('9. Cell 0 refuses an unknown value', refuses(
        base + (("ANALYTIC_TABLES        = 'none'", "ANALYTIC_TABLES        = 'random'"),), ValueError,
        "'none', 'spectral' or 'spectral_gain'", cell0_only=True))

    l0, l1 = loss(m0, x, y), loss(m1, x, y)
    print(f'loss before any step, {x.numel():,} validation targets: SR2-NP {l0:.3f}, the arm {l1:.3f} nats')

    # 10. the clip report
    off = clip_report_code(m0, cfg, 'none')
    ns = clip_report_code(m1, cfg, 'spectral')
    check('10. the clip report is on for the arm and off for SR2-NP by default', ns['_CLIP_REPORT'] and not off['_CLIP_REPORT']
          and ns['_CLIP_REP_THR'] == {'E': 1.0, 'lm_head': 1.0, 'P': 1.0} and sorted(ns['_CLIP_REP_KEY'].values()) == ['E', 'P'])
    seen = train_steps(m1, ns, cfg, x, y)
    rec, lines = ns['_clip_report'](m1)
    cr, same = rec['clip_report'], []
    for key, vals in seen.items():
        nrm = np.array([v for v, _ in vals]); cap = vals[0][1]
        same.append(cr[key]['n'] == len(vals) and cr[key]['cap'] == cap and abs(cr[key]['mean'] - nrm.mean()) < 2e-5
                    and abs(cr[key]['max'] - nrm.max()) < 2e-5 and abs(cr[key]['clipped'] - (nrm > cap).mean()) < 1e-4
                    and abs(cr[key]['kept'] - np.minimum(1, cap / nrm).mean()) < 1e-4)
    check("10. its readings equal the clips' own norms", set(cr) == set(seen) and all(same) and cr['E/microbatch']['n'] == 6
          and cr['lm_head/step']['n'] == 3)
    mp = rec['maps']
    check('10. the maps are reported, and have moved', set(mp) == {'E.map', 'lm_head.map'} and len(lines) == 2 and 'gain' not in rec
          and all(v['moved'] > 0 and v['step'] is None and 0 < v['sv_min'] <= v['sv_median'] <= v['sv_max'] and v['cond'] >= 1
                  for v in mp.values()))
    for l in lines:
        print('    ' + l)
    rec2, lines2 = ns['_clip_report'](m1)
    check('10. a report clears the readings', 'clip_report' not in rec2 and all(v['step'] == 0 for v in rec2['maps'].values()))
    forced = clip_report_code(m0, cfg, 'none', force=True)
    train_steps(m0, forced, cfg, x, y, steps=1)
    rec0, lines0 = forced['_clip_report'](m0)
    check('10. forced on for SR2-NP: the clips, no maps', forced['_CLIP_REPORT'] and 'maps' not in rec0 and len(lines0) == 1
          and {'E/microbatch', 'P/microbatch', 'E/step', 'lm_head/step', 'P/step'} == set(rec0['clip_report']))
    print('    ' + lines0[0])

    print("GAIN (ANALYTIC_TABLES = 'spectral_gain')")
    with torch.no_grad():                  # the arm back to its start: check 10 trained it for three steps
        m1.load_state_dict(start1, strict=True)
    repl3, want3 = tag_repl(SR2NP_GAIN)
    g3, out3 = run_cells(repl3)
    m3 = g3['model']
    m4 = copy.deepcopy(m3)                 # for check 15
    check("11. the tag carries 'atgain' for 'untied'", g3['_variant_tag'] == want3 == tag(SR2NP).replace('_untied_', '_atgain_'))
    check('11. Cell 0 and Cell 5 print their [tables] lines, with the gain',
          "[tables] ANALYTIC_TABLES='spectral_gain'" in out3 and '[tables]   plus lm_head.gain' in out3
          and '[tables] FROZEN spectral tables' in out3 and f'{N_SR2NP:,} -> {N_GAIN:,} parameters' in out3
          and f'[tables]   trained: lm_head.gain ({VOCAB},), at 1' in out3 and 'lm_head.gain' not in out1)
    print('      ' + '\n      '.join(l.strip() for l in out3.splitlines() if '[tables]' in l))
    p3 = {n: tuple(p.shape) for n, p in m3.named_parameters()}
    sd3 = m3.state_dict()
    check('12. the parameters are the arm\'s and lm_head.gain', m3.num_params() == N_GAIN == N_ARM + VOCAB
          and set(p3) - set(p1) == {'lm_head.gain'} and not set(p1) - set(p3) and all(p3[n] == p1[n] for n in p1)
          and p3['lm_head.gain'] == (VOCAB,) and torch.equal(m3.lm_head.gain, torch.ones(VOCAB))
          and 'lm_head.gain' in sd3 and not any('table' in k for k in sd3)
          and m1.lm_head.gain is None and 'lm_head.gain' not in m1.state_dict(), f'{m3.num_params():,} parameters')

    # 13. the function
    r3 = m3.load_state_dict(m1.state_dict(), strict=False)
    assert r3.missing_keys == ['lm_head.gain'] and not r3.unexpected_keys, r3
    same1 = torch.equal(logits(m3, xs), logits(m1, xs))
    with torch.no_grad():
        for m in (m1, m3):
            m.E.map.copy_(torch.eye(384) + 0.05 * torch.randn(384, 384, generator=torch.Generator().manual_seed(11)))
            m.lm_head.map.copy_(torch.eye(384) + 0.05 * torch.randn(384, 384, generator=torch.Generator().manual_seed(12)))
        m3.lm_head.gain.copy_(1 + 0.3 * torch.randn(VOCAB, generator=torch.Generator().manual_seed(13)))
        twin.E.weight.copy_(m3.E.weight); twin.lm_head.weight.copy_(m3.lm_head.weight)
    b = m3.out_bias.detach()
    z1, z3 = logits(m1, xs), logits(m3, xs)
    d_formula = (z3 - (m3.lm_head.gain.detach() * (z1 - b) + b)).abs().max().item()
    d_twin = (z3 - logits(twin, xs)).abs().max().item()
    check('13. at gain 1 the logits are the arm\'s; at random gains they are g (z - b) + b and SR2-NP\'s with the head diag(g) W0 B',
          same1 and d_formula < 2e-3 and d_twin < 2e-3 and (z3 - z1).abs().max().item() > 0.1,
          f'bit for bit at 1: {same1}; largest difference from the formula {d_formula:.1e}, from SR2-NP with those tables {d_twin:.1e}')
    with torch.no_grad():
        for m in (m1, m3):
            m.E.map.copy_(torch.eye(384)); m.lm_head.map.copy_(torch.eye(384))
        m3.lm_head.gain.fill_(1.0)

    # 14. gradient, clip group, weight decay
    m3.train(); torch.manual_seed(7)
    m3(x[:2], y[:2])[1].backward()
    gg, gb = m3.lm_head.gain.grad, m3.lm_head.map.grad
    sdp = {}
    exec(compile(c6[c6.index('def split_decay_params(mdl):'):c6.index('\n\n\ndef _remap_optim_state(')], 'Cell6:split_decay_params', 'exec'), sdp)
    dec, nodec = ({id(p) for p in grp} for grp in sdp['split_decay_params'](m3))
    check('14. the gain receives a gradient, in the clip group lm_head, out of weight decay; the maps stay in',
          gg is not None and gg.norm() > 0 and torch.isfinite(gg).all() and assign_clip_group('lm_head.gain', cfg)[0] == 'lm_head'
          and assign_clip_group('lm_head.gain', cfg)[1] == assign_clip_group('lm_head.map', cfg)[1]
          and id(m3.lm_head.gain) in nodec and {id(m3.lm_head.map), id(m3.E.map)} <= dec and id(m3.out_bias) in nodec,
          f'gradient norms on two windows: gain {gg.norm():.3f}, head map {gb.norm():.3f}; '
          f'{int((gg != 0).sum()):,} of {VOCAB:,} gain entries receive one')
    grad_gain = {'gain': float(gg.norm()), 'lm_head.map': float(gb.norm()), 'E.map': float(m3.E.map.grad.norm())}
    m3.zero_grad(set_to_none=True)

    # 15. save and load
    with torch.no_grad():
        m3.lm_head.gain.add_(0.2 * torch.randn(VOCAB, generator=gen)); m3.lm_head.map.add_(0.05 * torch.randn(384, 384, generator=gen))
    f = G.OUT / 'gain_state.pt'
    torch.save({'model_state_dict': m3.state_dict()}, f)
    with torch.no_grad():
        m4.lm_head.gain.zero_(); m4.lm_head.map.zero_()
    m4.load_state_dict(torch.load(f, map_location='cpu')['model_state_dict'], strict=True)
    f.unlink()

    def strict_fails(model, state, key):
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as e:
            return key in str(e)
        return False
    check('15. a saved state dict restores the model; the arm\'s state and its own are not interchangeable',
          torch.equal(logits(m3, xs), logits(m4, xs)) and strict_fails(m4, m1.state_dict(), 'lm_head.gain')
          and strict_fails(m2, m3.state_dict(), 'lm_head.gain'))        # m2: the arm's second model, of check 8
    with torch.no_grad():
        m3.lm_head.gain.fill_(1.0); m3.lm_head.map.copy_(torch.eye(384))
    l3 = loss(m3, x, y)
    print(f'loss before any step, {x.numel():,} validation targets: the arm with the gain {l3:.3f} nats')

    # 16. the clip report's gain line
    ns3 = clip_report_code(m3, cfg, 'spectral_gain')
    rec3a, lines3a = ns3['_clip_report'](m3)
    train_steps(m3, ns3, cfg, x, y)
    rec3, lines3 = ns3['_clip_report'](m3)
    gr0, gr = rec3a['gain']['lm_head.gain'], rec3['gain']['lm_head.gain']
    check('16. the clip report adds the gain\'s line: at 1 before a step, moved after three',
          ns3['_CLIP_REPORT'] and len(lines3) == 3 and lines3[2].startswith('  [gain] lm_head.gain:') and set(rec3['maps']) == {'E.map', 'lm_head.map'}
          and gr0['moved'] == 0 and gr0['step'] is None and gr0['corr_bias'] is None and gr0['min'] == gr0['max'] == 1
          and gr['moved'] > 0 and gr['step'] > 0 and gr['min'] <= gr['q05'] <= gr['median'] <= gr['q95'] <= gr['max']
          and gr['corr_bias'] is not None and -1 <= gr['corr_bias'] <= 1)
    for l in lines3:
        print('    ' + l)
    (G.OUT / 'verify_analytic_tables_switch.json').write_text(json.dumps(
        {'checks': len(OK), 'passed': int(sum(OK)), 'loss_step0': {'SR2-NP': l0, 'arm': l1, 'arm with gain': l3},
         'logit_difference': {**worst, 'gain_formula': d_formula, 'gain_twin': d_twin}, 'grad_norms_gain_arm': grad_gain,
         'clip_report_cpu': {'arm': rec, 'SR2-NP': rec0, 'arm with gain': rec3}}, indent=1))
    for p in res.iterdir():                # Cell 1 makes an empty folder per new tag when it runs outside Colab
        if p.name not in had and p.is_dir() and not [q for q in p.rglob('*') if q.is_file()]:
            shutil.rmtree(p)
    print(f"{'ALL PASS' if all(OK) else 'FAILURES'}: {sum(OK)} of {len(OK)}")
    sys.exit(0 if all(OK) else 1)
