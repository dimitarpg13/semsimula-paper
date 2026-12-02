#!/usr/bin/env python3
"""Well-gap tests for book §27: the corpus-side pre-check (Channel B of the theory), no model (2026-12-01).
    python3 well_gap_corpus.py RESULTS_DIR [tokens=131072] [pcs=256]
For each corpus (OpenWebText, TinyStories, Python code; all three use the GPT-2 tokenizer), 131,072 validation tokens from offset
300,000 are embedded with one fixed embedding, GPT-2 small's token matrix (Hugging Face cache), centred, and reduced to their top 256
principal components (computed per corpus). Then:
  C(tau)   the autocorrelation of the embedded stream, mean over t of <e_t, e_t+tau> divided by the mean |e_t|^2, at tau = 1 to 1024
  eta      the power-law exponent of C on 8 <= tau <= 512 (least squares on log C against log tau, where C > 0)
  G        the 5 x 5 correlation matrix of five exponential-moving-average channels y_c(t) = beta_c y_c(t-1) + (1 - beta_c) e_t with
           beta = (0.50, 0.75, 0.95, 0.99, 0.995), the context channels' initial decays; its condition number and participation
           ratio. A corpus whose correlations decay slowly makes the slow channels alike, so G is worse conditioned (theory §8.2).
Writes RESULTS_DIR/well_gap_corpus.json and well_gap_corpus_output.txt."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
RD = Path(sys.argv[1]); OPTS = dict(a.split('=', 1) for a in sys.argv[2:]); N = int(OPTS.get('tokens', 131072)); PC = int(OPTS.get('pcs', 256))
DL = Path.home() / 'Downloads'
VALS = {'owt': DL / 'semsimula_fock_gamma_sweep_aniso_gaussian_fockreg_d384/data/openwebtext_val_2M.npy',
        'ts': DL / ('semsimula_fock_cfc_baoab_ts_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_sr2_st16250_'
                    'L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn/data/tinystories_val_2M.npy'),
        'code': DL / 'semsimula_code_gpt2/data/code_val_2M.npy'}
from transformers import GPT2Model                                                       # noqa: E402
E = GPT2Model.from_pretrained('gpt2', local_files_only=True).wte.weight.detach().numpy().astype(np.float32)
TAUS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]; BETA = np.array([0.50, 0.75, 0.95, 0.99, 0.995]); out, lines = {}, []
for c, p in VALS.items():
    ids = np.load(p)[300_000:300_000 + N].astype(np.int64); X = E[ids]; X -= X.mean(0)
    _, s, Vt = np.linalg.svd(X[::8], full_matrices=False); X = X @ Vt[:PC].T; den = (X * X).sum(1).mean()
    C = {t: float((X[:-t] * X[t:]).sum(1).mean() / den) for t in TAUS}
    ft = [t for t in TAUS if 8 <= t <= 512 and C[t] > 0]; eta = float(-np.polyfit(np.log(ft), np.log([C[t] for t in ft]), 1)[0]) if len(ft) >= 3 else None
    Y = [lfilter([1 - b], [1, -b], X, axis=0)[1024:] for b in BETA]                       # drop the start-up transient
    G = np.array([[(Y[i] * Y[j]).sum(1).mean() for j in range(5)] for i in range(5)]); dg = np.sqrt(np.diag(G)); G = G / np.outer(dg, dg)
    e = np.linalg.eigvalsh(G); out[c] = dict(tokens=N, pcs=PC, C=C, eta=eta, G=G.tolist(), kappa_G=float(e.max() / e.min()), participation_G=float(e.sum() ** 2 / (e ** 2).sum()))
    s_ = f"{c:5s} C(1) {C[1]:.3f} C(64) {C[64]:.3f} C(64)/C(1) {C[64] / C[1]:.3f}  eta {eta if eta is None else round(eta, 3)}  kappa(G) {out[c]['kappa_G']:.4g}  participation(G) {out[c]['participation_G']:.3f}"
    print(s_, flush=True); lines.append(s_)
(RD / 'well_gap_corpus.json').write_text(json.dumps(out, indent=1)); (RD / 'well_gap_corpus_output.txt').write_text('\n'.join(lines) + '\n')
