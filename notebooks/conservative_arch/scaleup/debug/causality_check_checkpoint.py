"""Independent causality check of a trained ladder checkpoint, before publication.

Complements the in-flight SCAF monitor with three direct tests on the final
weights, in eval mode (the mode every reported PPL uses), on the model built
through the ladder notebook's own Cells 0-5b:

  1. future perturbation: for several cut points p, replace tokens > p with
     random tokens (several draws); logits at positions <= p must be
     bit-identical
  2. batch independence: replace one sequence of the batch entirely; the
     other sequences' logits must be bit-identical
  3. prefix-only ("honest") scoring: at sampled positions t, feed only
     x[:t+1] and compare the logit at t with the full-sequence logit at t;
     report max |d logit| and the leak tax in nats (float noise expected,
     since the sequence length changes the reduction order)

plus validation PPL on the local cache, as a load check.

Usage: python3 causality_check_checkpoint.py OUT_DIR FOLDER [REVERSE_CHANNEL VPHI XI [MECH RELAX_GRAD [rfqk] [pm<K>] [pmclip<thr>]]]
  e.g. ... OUT semsimula_..._norc_vplive_xilive_..._noattn False live live
       python3 causality_check_checkpoint.py OUT FOLDER bytag [allcuts]
  bytag (2026-12-20): rebuild the run from its folder's tag (copy_split.tag_repl, as code_arm.py does) instead of the
       positional switches; a code run is checked on the code validation tokens. Needed for the code arms and for the
       router-free pair force (vfmix), whose switch the positional form does not carry.
  allcuts (2026-12-20): the extended check, for a field that sums over every earlier token (vfmix): test 1 also at
       every cut point p = 0..510 (one draw each, beside the three draws at the five standard points), and test 3
       at every position 0..511.
"""
import math, sys
from pathlib import Path

import numpy as np
import torch

BYTAG = 'bytag' in sys.argv[3:]
ALLCUTS = 'allcuts' in sys.argv[3:]
sys.argv = [a for i, a in enumerate(sys.argv) if i < 3 or a not in ('bytag', 'allcuts')]
sys.path.insert(0, str(Path(__file__).parent))
import gradcheck_vphi_xi_paths as G
from verify_vphi_xi_grad_path import build

FOLDER = sys.argv[2]
RC = (sys.argv[3] == 'True') if len(sys.argv) > 3 else True
VP = sys.argv[4] if len(sys.argv) > 4 else 'default'
XI = sys.argv[5] if len(sys.argv) > 5 else 'default'
MECH = sys.argv[6] if len(sys.argv) > 6 else 'none'
RG = sys.argv[7] if len(sys.argv) > 7 else 'default'
# Optional trailing arguments, any order, after RELAX_GRAD:
#   'rfqk'          G3' (protocol SS5.10), the hardened exchange field --
#                   RELAX_ATTN_QK_NORM = True and RELAX_FIELD_CLIP = 0.3 in Cell 0
#   'pm<K>'         PM1 (protocol SS5.15), POISSON_MODES = K      (2026-10-07)
#   'pmclip<thr>'   POISSON_MODE_CLIP = thr, e.g. pmclip1 (only the tag reads it)
#   'pmcap<c>'      POISSON_DEPTH_CAP = c, e.g. pmcap0p3 (PM1-cap, 2026-10-08)
#   'sr2'           LOWRANK_DAMPED_FLOW = True (SR2, protocol SS5.19, 2026-10-08)
#   'nophi'         PAIR_POTENTIAL = 'none' (SR2-NP, 2026-11-21)
#   'tied'          TIE_EMBEDDINGS = True (SR2-NP-T, 2026-11-22)
#   'fob'           FIRST_ORDER_OVERDAMPED = True (FO-b-PMX-K16-NP, 2026-11-24)
#   'bb<m>', 'afree' VTHETA_B_BOTTLENECK = m, VTHETA_A_CONTEXT_FREE = True (twin PB, 2026-11-22)
#   'L<n>'          LADDER_L = n, e.g. L8 (SR2-NP-L8, 2026-11-28)
#   'ln0ro'         LN_AFTER_STEP_LAYERS = (0,) and LN_READOUT = True (the plain arm SR2-NP-L8-LN0, 2026-12-10)
#   'pmx<M>'        POISSON_WELLS_EXACT = True, POISSON_WELLS_EXACT_MODES = M (PMX, 2026-10-11);
#                   with pm64 and sr2, e.g. ... pm64 sr2 pmx16
#   e.g. PM1:  ... OUT semsimula_..._pm64_L2probe_..._noattn False live live none default pm64
import re as _re
for _extra in sys.argv[8:]:
    if _extra == 'rfqk':
        _subs = (("RELAX_ATTN_QK_NORM          = False", "RELAX_ATTN_QK_NORM          = True"),
                 ("RELAX_FIELD_CLIP            = None", "RELAX_FIELD_CLIP            = 0.3"))
    elif _re.fullmatch(r'pm\d+', _extra):
        _subs = (("POISSON_MODES        = 0", f"POISSON_MODES        = {int(_extra[2:])}"),)
    elif _re.fullmatch(r'pmclip[\d.p]+', _extra):
        _subs = (("POISSON_MODE_CLIP    = 0.3", f"POISSON_MODE_CLIP    = {float(_extra[6:].replace('p', '.'))}"),)
    elif _re.fullmatch(r'pmcap[\d.p]+', _extra):
        _subs = (("POISSON_DEPTH_CAP    = None", f"POISSON_DEPTH_CAP    = {float(_extra[5:].replace('p', '.'))}"),)
    elif _extra == 'sr2':
        _subs = (("LOWRANK_DAMPED_FLOW  = False", "LOWRANK_DAMPED_FLOW  = True"),)
    elif _extra == 'nophi':                    # SR2-NP (2026-11-21): no pair force; pass VPHI = default
        _subs = (("PAIR_POTENTIAL  = 'sparse_topk'", "PAIR_POTENTIAL  = 'none'"),)
    elif _extra == 'fob':                      # FO-b (2026-11-24, FO-b-PMX-K16-NP): first-order overdamped flow
        _subs = (("FIRST_ORDER_OVERDAMPED = False", "FIRST_ORDER_OVERDAMPED = True"),)
    elif _re.fullmatch(r'L\d+', _extra):      # SR2-NP-L8 (2026-11-28): number of layers
        _subs = (("LADDER_L         = 2            #", f"LADDER_L         = {int(_extra[1:])}            #"),)
    elif _extra == 'ln0ro':                    # SR2-NP-L8-LN0 (2026-12-10): projection after layer 0 only, LayerNorm before the head
        _subs = (("LN_AFTER_STEP_LAYERS      = None", "LN_AFTER_STEP_LAYERS      = (0,)"),
                 ("LN_READOUT                = False", "LN_READOUT                = True"))
    elif _extra == 'tied':                     # SR2-NP-T (2026-11-22): input embedding and output head tied
        _subs = (("TIE_EMBEDDINGS  = False", "TIE_EMBEDDINGS  = True"),)
    elif _re.fullmatch(r'bb\d+', _extra):      # twin PB (2026-11-22): B_proj through a bottleneck
        _subs = (("VTHETA_B_BOTTLENECK         = 0", f"VTHETA_B_BOTTLENECK         = {int(_extra[2:])}"),)
    elif _extra == 'afree':                    # twin PA/PB: context-free diagonal precision
        _subs = (("VTHETA_A_CONTEXT_FREE       = False", "VTHETA_A_CONTEXT_FREE       = True"),)
    elif _re.fullmatch(r'pmx\d+', _extra):
        _subs = (("POISSON_WELLS_EXACT  = False", "POISSON_WELLS_EXACT  = True"),
                 ("POISSON_WELLS_EXACT_MODES = 16", f"POISSON_WELLS_EXACT_MODES = {int(_extra[3:])}"))
    else:
        raise SystemExit(f'unknown option {_extra!r} (expected rfqk, pm<K>, pmclip<thr>, pmcap<c>, sr2, nophi, tied, fob, bb<m>, afree, pmx<M>, ln0ro)')
    for _old, _new in _subs:
        assert G.cells['Cell 0:'].count(_old) == 1, _old
        G.cells['Cell 0:'] = G.cells['Cell 0:'].replace(_old, _new)


def logits_of(model, x):
    with torch.enable_grad():          # the force needs autograd.grad even in eval
        lo, _ = model(x)
    return lo.detach()


if __name__ == '__main__':
    torch.manual_seed(0)
    if BYTAG:
        import code_arm
        model, g_, ck_ = code_arm.build(FOLDER, G.OUT, code_val='_code_' in FOLDER)
        tag, val = g_['_variant_tag'], g_['val_ids']
        print(f"checkpoint {ck_}; field {getattr(model.cfg, 'vphi_field', 'routed')!r}; "
              f"{'code' if '_code_' in FOLDER else 'OpenWebText'} validation tokens")
    else:
        model, tag, _ = build(RC, FOLDER, VP, XI, MECH, RG)
        val = np.load(G.VAL)
    model.eval()
    V = model.cfg.vocab_size
    rng = np.random.default_rng(20261002)
    starts = rng.integers(0, len(val) - 513, size=3)
    x = torch.from_numpy(np.stack([val[s:s + 512] for s in starts]).astype(np.int64))
    base = logits_of(model, x)
    print(f"model: ...{tag[tag.find('cgqk'):]}\n")

    print("1. FUTURE PERTURBATION  (max |d logit| at positions <= p; must be exactly 0)")
    worst = 0.0
    g = torch.Generator().manual_seed(1)
    for p in (31, 127, 255, 383, 500):
        for draw in range(3):
            xc = x.clone()
            xc[:, p + 1:] = torch.randint(0, V, xc[:, p + 1:].shape, generator=g)
            d = (logits_of(model, xc)[:, :p + 1] - base[:, :p + 1]).abs().max().item()
            worst = max(worst, d)
        print(f"   cut p={p:>3}: max |d| over 3 draws = {d:.3e}")
    print(f"   -> {'CLEAN' if worst == 0.0 else 'LEAK'} (worst {worst:.3e})\n")
    if ALLCUTS:
        print("1b. FUTURE PERTURBATION AT EVERY CUT POINT p = 0..510  (one draw each; must be exactly 0)")
        worst_b, bad = 0.0, []
        for p in range(511):
            xc = x.clone()
            xc[:, p + 1:] = torch.randint(0, V, xc[:, p + 1:].shape, generator=g)
            d = (logits_of(model, xc)[:, :p + 1] - base[:, :p + 1]).abs().max().item()
            worst_b = max(worst_b, d)
            if d != 0.0:
                bad.append((p, d))
        print(f"   511 cut points: worst {worst_b:.3e}; cut points with any change: {len(bad)}"
              + (f", first {bad[:5]}" if bad else ''))
        print(f"   -> {'CLEAN' if worst_b == 0.0 else 'LEAK'}\n")

    print("2. BATCH INDEPENDENCE  (replace sequence 2 entirely; sequences 0,1 must not move)")
    xc = x.clone()
    xc[2] = torch.randint(0, V, (512,), generator=g)
    d = (logits_of(model, xc)[:2] - base[:2]).abs().max().item()
    print(f"   max |d| on the untouched sequences = {d:.3e}  -> {'CLEAN' if d == 0.0 else 'CROSS-SEQUENCE LEAK'}\n")

    print("3. PREFIX-ONLY SCORING  (feed x[:t+1] only; compare the logit at t)")
    y = torch.from_numpy(np.stack([val[s + 1:s + 513] for s in starts]).astype(np.int64))
    lp_full = torch.log_softmax(base.double(), -1)
    nll_full, nll_hon, dmax = [], [], 0.0
    for t in (range(512) if ALLCUTS else (0, 7, 63, 128, 200, 311, 400, 511)):
        hon = logits_of(model, x[:, :t + 1])[:, t]
        dmax = max(dmax, (hon - base[:, t]).abs().max().item())
        lp_h = torch.log_softmax(hon.double(), -1)
        nll_full += (-lp_full[torch.arange(3), t, y[:, t]]).tolist()
        nll_hon += (-lp_h[torch.arange(3), y[:, t]]).tolist()
    tax = float(np.mean(nll_hon) - np.mean(nll_full))
    print(f"   positions 0..511 ({'all 512' if ALLCUTS else '8 sampled'} x 3 seqs): max |d logit| = {dmax:.3e}, "
          f"leak tax = {tax:+.2e} nats  -> {'CLEAN' if abs(tax) < 1e-3 else 'CHECK'}\n")

    print("4. VALIDATION PPL on the local cache  (load check; 12 batches x 4 x 512)")
    r2 = np.random.default_rng(7)
    tot, n = 0.0, 0
    for _ in range(12):
        st = r2.integers(0, len(val) - 513, size=4)
        xb = torch.from_numpy(np.stack([val[s:s + 512] for s in st]).astype(np.int64))
        yb = torch.from_numpy(np.stack([val[s + 1:s + 513] for s in st]).astype(np.int64))
        with torch.enable_grad():
            _, loss = model(xb, yb)
        tot += loss.item(); n += 1
    print(f"   val loss {tot/n:.4f}  PPL {math.exp(tot/n):.2f}")
