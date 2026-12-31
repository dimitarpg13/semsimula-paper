#!/usr/bin/env python3
"""Depth smoothness of a GPT-2 (2026-12-01): the transformer side of calls DSM1 to DSM4 and DSM6 in
companion_notes/transformer/Depth_Smoothness_GPT2_vs_Conservative.md. The conservative side (SR2-NP-L8) is read by
template_depth_test.py (flowonly=1 mapchange=1) and refinement_flow_confirmation.py (kind owt).

    python3 depth_smoothness.py OUTDIR {ff14|gpt2small} [threads=6] [nbatch=12] [ckpt=PATH name=LABEL] [val=PATH]

  ff14       the parameter-matched GPT-2 (semsimula_matched_gpt2_L8_h6_untied_ff5376, best checkpoint), built by the matched
             GPT-2 notebook's own model class (its Cells 0 and 3) with the checkpoint's config
  ckpt=      (with ff14; 2026-12-31) another checkpoint of the matched GPT-2 notebook, read the same way: FF14-2B's, or one
             of a model trained at several step counts (FF14-VS). name= labels the output files
             (depth_smoothness_LABEL.json); it is required with ckpt=, so that FF14's own files are not overwritten.
             The checkpoint is loaded with weights_only=True.
  val=       the validation file (default: the ladder's file in its usual folder under ~/Downloads)
  gpt2small  OpenAI's GPT-2 small from the Hugging Face cache (12 layers, d = 768), for reference: no calls

Block l is pre-LN: h <- h + A_l(h), then h <- h + F_l(h), with A_l the attention sub-block and F_l the feed-forward
sub-block, each reading through its own LayerNorm. One substep of size e applies h <- h + e A_l(h), then h <- h + e F_l(h);
at e = 1 it is the block, bit for bit.

  1. path (DSM1): the residual stream h_l entering each block, on template_depth_test.py's ordinary text (16 windows of 160
     OpenWebText validation tokens from position 300,000, read at positions 32 to 159). D_l = h_{l+1} - h_l; per layer the
     median cos(D_l, D_{l+1}) and median |D_l| / |h_l|.
  2. flow gap (DSM2): block l from the trained h_l in k = 1, 2, 4, 8, 16 substeps of 1/k, the whole sequence moved together;
     g_k = median |h_k - h_16| / |h_16 - h_l|. g_1 is how far the trained block lies from the flow it samples.
  3. map change (DSM3): r_l = median |Phi_{l+1}(h_l) - Phi_l(h_l)| / |Phi_l(h_l) - h_l|, Phi_l the trained block. Also the
     weight ratios |W_{l+1} - W_l|_F / |W_l|_F per matrix (not permutation-invariant; reported, not called).
  4. refinement (DSM4, DSM6): N = f L steps of size L / N over the same depth, f in (1, 1.5, 2, 3, 4, 6, 8); step i sits at
     depth tau = i L / N and belongs to block floor(tau) (at N = 1.5 L the even blocks take two steps, the odd ones one, as
     the conservative models' hold walk). Two walks: 'piecewise' uses block floor(tau)'s sub-blocks; 'interpolated' uses
     (1 - s) times block l's plus s times block l + 1's, s = tau - l, the last block held (Sander et al. 2022, Definition 1:
     the residual functions interpolated, not the weights). Loss on Cell 6b-7's 12 batches of 4 x 512 at its seed
     20260920, the mean of the batch means; penalty ln(PPL_N / PPL_L) in nats.

Checks first, all exact (torch.equal): the walk at N = L reproduces the model's own logits under both walks, and the
hand-run blocks reproduce the model's per-block states."""
import json, math, sys, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F

OUT = Path(sys.argv[1]).resolve(); WHICH = sys.argv[2]
OPTS = dict(a.split('=', 1) for a in sys.argv[3:] if '=' in a)
torch.set_num_threads(int(OPTS.get('threads', 6))); torch.manual_seed(0)
N_BATCH = int(OPTS.get('nbatch', 12)); BATCH, BLOCK = 4, 512
FACTORS = (1, 1.5, 2, 3, 4, 6, 8)
VAL = Path(OPTS['val']).expanduser() if 'val' in OPTS else (
    Path.home() / 'Downloads/semsimula_fock_gamma_sweep_aniso_gaussian_fockreg_d384/data/openwebtext_val_2M.npy')
CKPT = Path(OPTS['ckpt']).expanduser() if 'ckpt' in OPTS else None
assert CKPT is None or (WHICH == 'ff14' and OPTS.get('name', '').replace('_', '').replace('-', '').isalnum()), \
    'ckpt= goes with ff14 and needs name=LABEL (letters, digits, - and _)'
NAME = OPTS['name'] if CKPT is not None else WHICH
DBG = Path(__file__).resolve().parent
sys.path.insert(0, str(DBG.parents[1]))
from data_module import get_batch
assert WHICH in ('ff14', 'gpt2small'), WHICH
OUT.mkdir(parents=True, exist_ok=True)


def build():
    """(embed, blocks, A, F_, head, own): embed(x) -> h_0; A[l](h), F_[l](h) the sub-blocks with their LayerNorms;
    head(h_L) -> logits; own(x) -> (the model's own logits, its per-block states)."""
    if WHICH == 'ff14':
        import contextlib, io
        nb = DBG.parent / 'colab_matched_gpt2_baseline_openwebtext.ipynb'
        cells = [''.join(c['source']) for c in json.load(open(nb))['cells']]
        ck = torch.load(CKPT or Path.home() / 'Downloads/semsimula_matched_gpt2_L8_h6_untied_ff5376/checkpoints/gpt2_baseline_best.pt',
                        map_location='cpu', weights_only=True)
        g = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec('import math, torch, torch.nn as nn, torch.nn.functional as F, numpy as np', g)
            exec(cells[4], g)                     # Cell 3, the model definition
        c = ck['config']
        m = g['GPT2'](vocab_size=c['vocab_size'], d=c['d'], n_layers=c['n_layers'], n_heads=c['n_heads'], d_ff=c['d_ff'],
                      max_len=c['max_len'], dropout=0.0, tie_embeddings=c['tie_embeddings'])
        m.load_state_dict(ck['model_state_dict']); m.eval()
        what = (f"{NAME if CKPT is not None else 'FF14'} {CKPT.name if CKPT is not None else 'gpt2_baseline_best.pt'} "
                f"(step {ck['step']}, val {ck['val_ppl']:.3f}, config {c})")
        blocks = list(m.blocks)

        def embed(x):
            return m.tok_emb(x) + m.pos_emb(torch.arange(x.shape[1]).unsqueeze(0))
        A = [lambda h, b=b: b.attn(b.ln1(h)) for b in blocks]
        F_ = [lambda h, b=b: b.mlp(b.ln2(h)) for b in blocks]

        def head(h):
            h = m.ln_f(h)
            return h @ m.tok_emb.weight.T if m.tie_embeddings else m.lm_head(h)

        def own(x):
            st = []
            hk = [b.register_forward_pre_hook(lambda mod, a: st.append(a[0])) for b in blocks]
            try:
                lo = m(x)[0]
            finally:
                for k_ in hk:
                    k_.remove()
            return lo, st
        mats = {'attn.qkv': [b.attn.qkv.weight for b in blocks], 'attn.proj': [b.attn.proj.weight for b in blocks],
                'mlp.fc1': [b.mlp.fc1.weight for b in blocks], 'mlp.fc2': [b.mlp.fc2.weight for b in blocks]}
    else:
        from transformers import GPT2LMHeadModel
        m = GPT2LMHeadModel.from_pretrained('gpt2', local_files_only=True, attn_implementation='eager'); m.eval()
        what = f"GPT-2 small (Hugging Face 'gpt2', {m.config.n_layer} layers, d = {m.config.n_embd})"
        tr = m.transformer; blocks = list(tr.h)

        def embed(x):
            return tr.wte(x) + tr.wpe(torch.arange(x.shape[1]).unsqueeze(0))
        A = [lambda h, b=b: b.attn(b.ln_1(h))[0] for b in blocks]
        F_ = [lambda h, b=b: b.mlp(b.ln_2(h)) for b in blocks]

        def head(h):
            return m.lm_head(tr.ln_f(h))

        def own(x):
            st = []
            hk = [b.register_forward_pre_hook(lambda mod, a, kw: st.append(a[0] if a else kw['hidden_states']),
                                              with_kwargs=True) for b in blocks]
            try:
                lo = m(x).logits
            finally:
                for k_ in hk:
                    k_.remove()
            return lo, st
        mats = {'attn.c_attn': [b.attn.c_attn.weight for b in blocks], 'attn.c_proj': [b.attn.c_proj.weight for b in blocks],
                'mlp.c_fc': [b.mlp.c_fc.weight for b in blocks], 'mlp.c_proj': [b.mlp.c_proj.weight for b in blocks]}
    for p in m.parameters():
        p.requires_grad_(False)
    return embed, blocks, A, F_, head, own, mats, what


embed, blocks, A, F_, head, own, mats, WHAT = build()
L = len(blocks)
lines = [f'DEPTH SMOOTHNESS, transformer side: {WHAT}', f'   L = {L}; threads {torch.get_num_threads()}']
say = lambda t: (lines.append(t), print(t, flush=True))


def substep(l, h, e):
    h = h + A[l](h) * e
    return h + F_[l](h) * e


def walk(h, n, interp):
    """n steps of size L / n over depth L from h_0; returns h_L."""
    e = L / n
    for i in range(n):
        tau = i * L / n; l = min(int(math.floor(tau + 1e-9)), L - 1); s = tau - l
        if interp and s > 1e-9 and l < L - 1:
            a = A[l](h) * (1 - s) + A[l + 1](h) * s
            h = h + a * e
            f = F_[l](h) * (1 - s) + F_[l + 1](h) * s
            h = h + f * e
        else:
            h = substep(l, h, e)
    return h


val = np.load(VAL).astype(np.int64)
t0 = time.time()
ok = True
with torch.no_grad():
    # ---- checks ----
    x = torch.from_numpy(val[300_000:300_000 + 160]).unsqueeze(0)
    lo, st = own(x)
    h = embed(x); mine = [h]
    for l in range(L):
        h = substep(l, h, 1.0); mine.append(h)
    e_st = all(torch.equal(a, b) for a, b in zip(st, mine[:L]))
    e_lo = {w: torch.equal(head(walk(embed(x), L, w)), lo) for w in (False, True)}
    ok = e_st and all(e_lo.values())
    say(f'CHECK  hand-run blocks = the model\'s per-block states: {e_st};  walk at N = L = the model\'s logits: '
        f'piecewise {e_lo[False]}, interpolated {e_lo[True]}')
    if not ok:
        Path(OUT / f'depth_smoothness_{NAME}_output.txt').write_text('\n'.join(lines) + '\nCHECKS FAILED\n')
        sys.exit('checks failed')

    # ---- 1-3: path, flow gap, map change on the ordinary text ----
    ws = torch.tensor(np.stack([val[300_000 + 700 * i:300_000 + 700 * i + 160] for i in range(16)]))
    H = [embed(ws)]
    for l in range(L):
        H.append(substep(l, H[-1], 1.0))
    sl = (slice(None), slice(32, 160))
    tok = lambda v: v[sl].reshape(-1, v.shape[-1])
    nrm = lambda v: v.norm(dim=1)
    D = [tok(H[l + 1] - H[l]) for l in range(L)]
    cos_succ = [float(((D[l] * D[l + 1]).sum(1) / (nrm(D[l]) * nrm(D[l + 1]))).median()) for l in range(L - 1)]
    rel_step = [float((nrm(D[l]) / nrm(tok(H[l]))).median()) for l in range(L)]
    flow = []
    for l in range(L):
        ends = {}
        for k in (1, 2, 4, 8, 16):
            h = H[l]
            for _ in range(k):
                h = substep(l, h, 1.0 / k)
            ends[k] = tok(h)
        ref, h0 = ends[16], tok(H[l])
        flow.append({k: float((nrm(ends[k] - ref) / nrm(ref - h0)).median()) for k in (1, 2, 4, 8)})
        assert torch.equal(ends[1], tok(H[l + 1]))
    mapch = []
    for l in range(L - 1):
        own_ = H[l + 1]; nxt = substep(l + 1, H[l], 1.0)
        mapch.append(float((nrm(tok(nxt - own_)) / nrm(tok(own_ - H[l]))).median()))
    wratio = {k: [float((v[l + 1] - v[l]).norm() / v[l].norm()) for l in range(L - 1)] for k, v in mats.items()}
    say(f'\n1. PATH on 16 x 128 ordinary-text tokens ({time.time() - t0:.0f}s)')
    say('   cos(D_l, D_l+1), l = 0..L-2: ' + ' '.join(f'{c:+.3f}' for c in cos_succ))
    say('   |D_l| / |h_l|,   l = 0..L-1: ' + ' '.join(f'{c:.3f}' for c in rel_step))
    say('\n2. FLOW GAP g_k = |h_k - h_16| / |h_16 - h_l|, median over tokens')
    for l, r in enumerate(flow):
        say(f'   block {l}: ' + '  '.join(f'g_{k} {v:.3f}' for k, v in r.items()))
    say('\n3. MAP CHANGE r_l = |Phi_l+1(h_l) - Phi_l(h_l)| / |Phi_l(h_l) - h_l|, l = 0..L-2: ' + ' '.join(f'{c:.3f}' for c in mapch))
    for k, v in wratio.items():
        say(f'   weight ratio |W_l+1 - W_l|_F / |W_l|_F  {k:<12}' + ' '.join(f'{c:.3f}' for c in v))

    # ---- 4: refinement on Cell 6b-7's batches ----
    rng = np.random.default_rng(20260920)
    batches = [get_batch(val, BATCH, BLOCK, rng) for _ in range(12)][:N_BATCH]
    NS = [int(round(f * L)) for f in FACTORS]
    say(f'\n4. REFINEMENT: {N_BATCH} x {BATCH} x {BLOCK} tokens (Cell 6b-7\'s batches, seed 20260920); N = ' + ', '.join(map(str, NS)))
    ref_loss = []
    for xb, yb in batches:
        lo = own(torch.from_numpy(xb))[0]
        ref_loss.append(float(F.cross_entropy(lo.reshape(-1, lo.shape[-1]), torch.from_numpy(yb).reshape(-1))))
    gate3 = {}
    for name, interp in (('piecewise', False), ('interpolated', True)):
        loss = {}
        for n in NS:
            tot = []
            for xb, yb in batches:
                lo = head(walk(embed(torch.from_numpy(xb)), n, interp))
                tot.append(float(F.cross_entropy(lo.reshape(-1, lo.shape[-1]), torch.from_numpy(yb).reshape(-1))))
            loss[n] = float(np.mean(tot))
            if n == L:
                assert abs(loss[n] - float(np.mean(ref_loss))) == 0.0, (loss[n], np.mean(ref_loss))
            print(f'      {name} N={n}: PPL {math.exp(loss[n]):.3f}  ({time.time() - t0:.0f}s)', flush=True)
        gate3[name] = loss
        say(f'   {name:<13} PPL ' + '  '.join(f'N={n}:{math.exp(loss[n]):.2f}' for n in NS))
        say(f'   {"":<13} pen ' + '  '.join(f'N={n}:{loss[n] - loss[L]:+.3f}' for n in NS if n != L))

out = dict(model=WHAT, L=L, cos_succ=cos_succ, rel_step=rel_step, flow_gap=flow, mapchange=mapch, weight_ratio=wratio,
           gate3={k: {str(n): v for n, v in d.items()} for k, d in gate3.items()}, seconds=time.time() - t0)
(OUT / f'depth_smoothness_{NAME}.json').write_text(json.dumps(out, indent=1))
(OUT / f'depth_smoothness_{NAME}_output.txt').write_text('\n'.join(lines) + '\n')
print(f'\nwrote {OUT}/depth_smoothness_{NAME}_output.txt  ({time.time() - t0:.0f}s)')
