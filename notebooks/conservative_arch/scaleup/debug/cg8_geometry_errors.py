"""CG8: does the geometry of the trajectory predict the model's own errors beyond the output distribution? (2026-12-04)

    python3 cg8_geometry_errors.py OUT FOLDER signals name=<stem> [ckpt=<file>] [batches=8] [threads=6]
    python3 cg8_geometry_errors.py OUT - score <stem> [<stem> ...]
    python3 cg8_geometry_errors.py OUT - describe <stem> [<stem> ...]

Registered 2026-10-03 (protocol section 5.12, summarised in companion_notes/depth_ladder/Side_Probes_CG8_DP_F0_RF_MT_BF.md)
as a token-level stand-in for the energy-dissipation hallucination detector of book section 18d (Experiment G2). Run here
on the Gen 3 models at eight layers (SR2-NP-L8, L8-PMX-K16-NP), whose step is exactly conservative per token.

The two modes keep the reading blind. 'signals' runs the model and writes every per-token quantity to <stem>_signals.npz
with no score; 'score' computes the scores from those files, and is run only once the calls are confirmed.
'describe' (descriptive, after scoring) gives each signal's AUROC on its own for a top-1 error and its rank correlation
with the entropy and with the loss, into cg8_describe.json.

Data: 8 batches of 4 x 512 OpenWebText validation tokens (the harness's get_batch, numpy default_rng(20261003), the
registration date; the same tokens for every arm). Event: the top-1 prediction at token t is wrong (secondary: its loss
is above the arm's median).

Per token and layer l, with the layer's own landscape held fixed (its context xi_l, its wells' parameters from xi_l, and
for exact Poisson-mode wells the occupations phi from the layer's input states):
  V_l(h)    V_theta(xi_l, h) plus the wells' potential -sum_v phi_v a_v exp(-kappa_v^2 |h - mu_v|^2) where present (the
            models read here have no pair potential)
  H_in      0.5 m |v_in|^2 + V_l(h_in), with v_in = (h_in - h_prev) / dt, the velocity the step decodes
  H_out     0.5 m |v_out|^2 + V_l(h_out), with h_out the step's position BEFORE the LayerNorm projection and v_out the
            velocity it hands on (the projection moves the position only; it and the next layer's landscape are outside
            the step's energy balance)
Signals (summed over layers):
  s_E       the registered energy anomaly | |H_out - H_in| - gamma |v_in|^2 dt |
  s_Em      the energy-consistent form, | (H_out - H_in) + gamma m (|v_in|^2 + |v_out|^2) dt / 2 |: friction removes
            gamma m |v|^2 per unit time, and the registered form leaves out the mass (descriptive)
  s_G       the registered deflection of the full step from the damped V_theta step, |h_full - h_arm| / |h_full - h_in|
            after the projection (as in Cell 6b-12). On a model with no pair potential and no wells it is identically
            zero, the full step being that step; on a model with exact wells the arm replays the layer with the wells'
            depths set to zero, so s_G is the wells' deflection (Cell 6b-12's 'conservative w/o PM1 + LN')
  s_K       the stiffest mode's omega^2 = kappa_max / m of the layer's exact flow (descriptive; the curvature the
            integrator already computes)
  s_W       the landscape work across the layer boundary, V_{l+1}(h at layer l+1's input) - V_l(h_out) (descriptive)
Reference: the softmax entropy at t (and, descriptive, the top probability).

Score (registered): Delta AUROC(s) = AUROC(logistic on [entropy, s]) - AUROC(logistic on [entropy]), five-fold
cross-validation over sequences, a 1,000-sample bootstrap over sequences for the interval. Each signal enters as
log(s + 1e-12), standardised within the training folds.

Checks before any signal is kept: the hooks leave the logits bit for bit unchanged; -grad V_l from autograd equals the
model's own force on the layer's input (V_theta's closed form, plus the wells' force with phi held), so V_l is the
potential the step descends.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

DBG = Path(__file__).resolve().parent
PARF = DBG.parent.parent / 'parf'
for p in (str(PARF), str(DBG)):
    if p not in sys.path:
        sys.path.insert(0, p)
import cfc_baoab as CB

SUBSTEPS = ('lowrank_damped_substep', 'lowrank_iso_damped_substep')
ORIG = {n: getattr(CB, n) for n in SUBSTEPS}
_MISSING = object()


def rebind(name, fn):
    """Point every module that holds cfc_baoab's ``name`` at ``fn`` (as eigensolve_routes.rebind)."""
    known = {id(ORIG[name]), id(getattr(CB, name))}
    for mod in list(sys.modules.values()):
        d = getattr(mod, '__dict__', None)
        if d is not None and id(d.get(name)) in known:
            d[name] = fn


def build(out, folder, ckpt):
    sys.argv = [sys.argv[0], str(Path(out) / 'harness')]
    import code_arm
    model, g, ckpt = code_arm.build(folder, out, ckpt, code_val=False)
    model.to('cpu')
    model.cfg.use_layer_checkpoint = False
    return model, g, ckpt


class Probe:
    """Wraps the model's layer step: captures each layer's energy terms, the stiffest mode and the wells' deflection."""

    def __init__(self, model):
        self.m = model
        self.pmx = bool(getattr(model.cfg, 'poisson_wells_exact', False)) and getattr(model, 'pm_mu', None) is not None
        self.on = False
        self.rows = []                   # one dict per layer of the current forward
        self._want_kappa = False
        self._kappa = None
        self._saved = []

    # -- the potential the layer step descends, landscape held at the layer's entry --
    def wells_phi(self, h_in, layer):
        m = self.m
        if getattr(m.cfg, 'poisson_match_rank', 0):
            return m.poisson_mode_occupation(h_in, layer)[1]
        return m.poisson_mode_occupation(h_in)[1]

    def wells_V(self, h, layer, phi):
        m = self.m
        with torch.autocast(device_type=h.device.type, enabled=False):
            if getattr(m.cfg, 'poisson_match_rank', 0):
                E = m._pm_match(h, layer)[0]
            else:
                hf, mu = h.float(), m.pm_mu.float()
                k2 = m.pm_log_kappa2.float().exp()
                d2 = ((hf * hf).sum(-1, keepdim=True) + (mu * mu).sum(-1) - 2.0 * hf @ mu.t()).clamp_min(0.0)
                E = torch.exp(-k2 * d2)
            return -(phi * m.pm_effective_depth(layer).float() * E).sum(-1)          # (B, T)

    def V(self, xis, comps, h, layer, phi):
        v = self.m.V_theta(xis, h, comps=comps).squeeze(-1).float()
        return v + self.wells_V(h, layer, phi) if self.pmx else v

    # -- hooks --
    def _sub(self, name):
        def f(*a, **kw):
            if self._want_kappa:
                kappa = a[3]
                if name == 'lowrank_iso_damped_substep':
                    kappa = kappa + a[4].unsqueeze(-1) if a[4].dim() == kappa.dim() - 1 else kappa + a[4]
                self._kappa = (kappa.detach().float().amax(-1), (a[6] if name == 'lowrank_iso_damped_substep' else a[5]))
                self._want_kappa = False
            return ORIG[name](*a, **kw)
        return f

    def install(self):
        m = self.m
        self._core = m._layer_step_langevin_core
        prev = m.__dict__.get('_layer_step_langevin_core', _MISSING)
        self._saved.append((m, '_layer_step_langevin_core', prev))
        m._layer_step_langevin_core = self._wrapped
        for n in SUBSTEPS:
            rebind(n, self._sub(n))

    def remove(self):
        for obj, attr, prev in reversed(self._saved):
            if prev is _MISSING:
                obj.__dict__.pop(attr, None)
            else:
                setattr(obj, attr, prev)
        self._saved = []
        for n in SUBSTEPS:
            rebind(n, ORIG[n])

    def _wrapped(self, h, h_prev, m_b, gamma, dt, layer_idx, xis, vtheta_comps, flow_ctx, use_cfc, use_lowrank):
        m = self.m
        if not self.on:
            return self._core(h, h_prev, m_b, gamma, dt, layer_idx, xis, vtheta_comps, flow_ctx, use_cfc, use_lowrank)
        pre = {}
        proj = m.__dict__.get('_project', _MISSING)
        cls_proj = type(m)._project

        def spy(x):
            pre['h'] = x.detach()
            return cls_proj(m, x)
        m._project = spy
        self._want_kappa = True
        try:
            h_new, h_prev_out = self._core(h, h_prev, m_b, gamma, dt, layer_idx, xis, vtheta_comps, flow_ctx,
                                           use_cfc, use_lowrank)
        finally:
            self._want_kappa = False
            if proj is _MISSING:
                m.__dict__.pop('_project', None)
            else:
                m._project = proj
        with torch.no_grad():
            hi, hp, hn, hpo = h.detach().float(), h_prev.detach().float(), h_new.detach().float(), h_prev_out.detach().float()
            mb = (m_b.detach().float() if torch.is_tensor(m_b) else torch.tensor(float(m_b))).expand_as(hi[..., :1]).squeeze(-1)
            g = float(gamma.detach().float().mean()) if torch.is_tensor(gamma) else float(gamma)
            v_in, v_out = (hi - hp) / dt, (hn - hpo) / dt
            phi = self.wells_phi(hi, layer_idx).detach() if self.pmx else None
            V_in = self.V(xis, vtheta_comps, hi, layer_idx, phi)
            V_out = self.V(xis, vtheta_comps, pre['h'].float(), layer_idx, phi)
            k_in, k_out = (v_in * v_in).sum(-1), (v_out * v_out).sum(-1)
            row = dict(H_in=0.5 * mb * k_in + V_in, H_out=0.5 * mb * k_out + V_out, k_in=k_in, k_out=k_out, m=mb,
                       V_in=V_in, gamma=g, dt=float(dt))
            if self._kappa is not None:
                kmax, kmass = self._kappa
                kmass = (kmass.detach().float() if torch.is_tensor(kmass) else torch.tensor(float(kmass)))
                row['omega2'] = kmax / kmass.expand_as(kmax[..., None]).squeeze(-1)
                self._kappa = None
        if self.pmx:                     # the wells' deflection: the same layer replayed with their depths at zero
            dep = m.__dict__.get('pm_effective_depth', _MISSING)
            orig_dep = type(m).pm_effective_depth
            m.pm_effective_depth = lambda li: torch.zeros_like(orig_dep(m, li))
            self.on = False
            try:
                h_arm, _ = self._core(h, h_prev, m_b, gamma, dt, layer_idx, xis, vtheta_comps, flow_ctx,
                                      use_cfc, use_lowrank)
            finally:
                self.on = True
                if dep is _MISSING:
                    m.__dict__.pop('pm_effective_depth', None)
                else:
                    m.pm_effective_depth = dep
            with torch.no_grad():
                row['s_G'] = ((hn - h_arm.detach().float()).norm(dim=-1)
                              / (hn - hi).norm(dim=-1).clamp_min(1e-12))
        self.rows.append({k: (v.cpu().numpy() if torch.is_tensor(v) else v) for k, v in row.items()})
        return h_new, h_prev_out


def check_potential(probe, x):
    """-grad V_l at each layer's input against the model's own force there (V_theta closed form + wells, phi held)."""
    m = probe.m
    worst = 0.0
    core = probe._core

    def chk(h, h_prev, m_b, gamma, dt, layer_idx, xis, vtheta_comps, flow_ctx, use_cfc, use_lowrank):
        nonlocal worst
        hi = h.detach().float().clone().requires_grad_(True)
        with torch.enable_grad():
            phi = probe.wells_phi(hi.detach(), layer_idx).detach() if probe.pmx else None
            V = probe.V(xis, vtheta_comps, hi, layer_idx, phi).sum()     # the forward runs under no_grad: only hi carries a graph
            g, = torch.autograd.grad(V, hi)
        with torch.no_grad():
            f = -m.V_theta.analytical_grad(xis, h.detach(), comps=vtheta_comps).float()
            if probe.pmx:
                f = f + m.poisson_mode_force(h.detach(), layer_idx).float()
            worst = max(worst, float((-g - f).abs().max() / f.abs().max().clamp_min(1e-12)))
        return core(h, h_prev, m_b, gamma, dt, layer_idx, xis, vtheta_comps, flow_ctx, use_cfc, use_lowrank)
    prev = m.__dict__.get('_layer_step_langevin_core', _MISSING)
    m._layer_step_langevin_core = chk
    try:
        with torch.no_grad():
            m(x)
    finally:
        if prev is _MISSING:
            m.__dict__.pop('_layer_step_langevin_core', None)
        else:
            m._layer_step_langevin_core = prev
    return worst


def signals(out, folder, ckpt):
    torch.set_num_threads(int(next((a[8:] for a in sys.argv[4:] if a.startswith('threads=')), 6)))
    NB = int(next((a[8:] for a in sys.argv[4:] if a.startswith('batches=')), 8))
    name = next(a[5:] for a in sys.argv[4:] if a.startswith('name='))
    argv = list(sys.argv)
    model, g, ckpt = build(out, folder, ckpt)
    sys.argv = argv
    model.eval()
    probe = Probe(model)
    rng = np.random.default_rng(20261003)
    batches = [g['get_batch'](g['val_ids'], 4, 512, rng) for _ in range(NB)]
    print(f'CG8 signals  {name}  ({ckpt}); L = {model.cfg.L}, dt = {model.cfg.dt:g}, exact wells: {probe.pmx}; '
          f'{NB} x 4 x 512 tokens (batch seed 20261003)', flush=True)
    x0 = torch.from_numpy(batches[0][0])
    with torch.no_grad():
        ref = model(x0)[0].detach().clone()
    probe.install()
    try:
        probe.on = True
        with torch.no_grad():
            lo = model(x0)[0]
        probe.rows = []
        d_logit = float((lo - ref).abs().max())
        print(f'CHECK  hooks leave the logits unchanged: max |d logit| {d_logit:.1e}', flush=True)
        assert d_logit == 0.0, 'the probe changed the forward'
        probe.on = False
        worst = check_potential(probe, x0)
        print(f'CHECK  -grad V at each layer input vs the model force: max relative difference {worst:.1e}', flush=True)
        assert worst < 1e-4, 'V is not the potential the step descends'
        probe.on = True
        keep = {k: [] for k in ('s_E', 's_Em', 's_G', 's_K', 's_W', 'entropy', 'pmax', 'correct', 'loss', 'seq', 'm')}
        per_layer = {k: [] for k in ('dH', 'k_in', 'k_out', 'omega2', 's_G', 'W')}
        for bi, (xb, yb) in enumerate(batches):
            x, y = torch.from_numpy(xb), torch.from_numpy(yb)
            probe.rows = []
            with torch.no_grad():
                lo = model(x)[0].float()
            R = probe.rows
            assert len(R) == model.cfg.L, (len(R), model.cfg.L)
            dH = np.stack([r['H_out'] - r['H_in'] for r in R])                          # (L, B, T)
            exp_reg = np.stack([r['gamma'] * r['k_in'] * r['dt'] for r in R])
            exp_m = np.stack([r['gamma'] * r['m'] * (r['k_in'] + r['k_out']) * r['dt'] / 2 for r in R])
            keep['s_E'].append(np.abs(np.abs(dH) - exp_reg).sum(0))
            keep['s_Em'].append(np.abs(dH + exp_m).sum(0))
            keep['s_G'].append(np.stack([r['s_G'] for r in R]).sum(0) if probe.pmx else np.zeros_like(dH[0]))
            keep['s_K'].append(np.stack([r['omega2'] for r in R]).sum(0))
            Vout = np.stack([r['H_out'] - 0.5 * r['m'] * r['k_out'] for r in R])
            Vin_next = np.stack([r['V_in'] for r in R[1:]])
            keep['s_W'].append(np.abs(Vin_next - Vout[:-1]).sum(0))
            p = torch.softmax(lo, -1)
            keep['entropy'].append((-(p * torch.log(p.clamp_min(1e-30))).sum(-1)).numpy())
            keep['pmax'].append(p.max(-1).values.numpy())
            keep['correct'].append((lo.argmax(-1) == y).numpy())
            keep['loss'].append(torch.nn.functional.cross_entropy(lo.reshape(-1, lo.shape[-1]), y.reshape(-1),
                                                                  reduction='none').reshape(y.shape).numpy())
            keep['seq'].append(np.repeat(np.arange(bi * 4, bi * 4 + 4)[:, None], y.shape[1], 1))
            keep['m'].append(R[0]['m'])
            per_layer['dH'].append(dH); per_layer['k_in'].append(np.stack([r['k_in'] for r in R]))
            per_layer['k_out'].append(np.stack([r['k_out'] for r in R])); per_layer['W'].append(Vin_next - Vout[:-1])
            per_layer['omega2'].append(np.stack([r['omega2'] for r in R]))
            if probe.pmx:
                per_layer['s_G'].append(np.stack([r['s_G'] for r in R]))
            print(f'   [batch {bi + 1} of {NB} done]', flush=True)
    finally:
        probe.remove()
    arr = {k: np.concatenate([a.reshape(-1) for a in v]) for k, v in keep.items()}
    arr.update({f'layer_{k}': np.concatenate(v, axis=1).reshape(len(v[0]), -1) for k, v in per_layer.items() if v})
    np.savez_compressed(Path(out) / f'{name}_signals.npz', **arr)
    meta = {'folder': folder, 'ckpt': ckpt, 'name': name, 'L': int(model.cfg.L), 'dt': float(model.cfg.dt),
            'exact_wells': probe.pmx, 'batches': NB, 'batch_seed': 20261003, 'tokens': int(arr['seq'].size),
            'checks': {'logit_change': d_logit, 'potential_vs_force_rel': worst}}
    (Path(out) / f'{name}_signals.json').write_text(json.dumps(meta, indent=1))
    print(f'wrote {name}_signals.npz ({arr["seq"].size} tokens); no score computed (score mode)', flush=True)


def score(out, stems):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    def cv_pred(X, y, seq):
        folds = np.unique(seq) % 5
        pred = np.zeros(len(y))
        for f in range(5):
            te = folds[seq] == f
            mu, sd = X[~te].mean(0), X[~te].std(0) + 1e-12
            clf = LogisticRegression(max_iter=1000).fit((X[~te] - mu) / sd, y[~te])
            pred[te] = clf.predict_proba((X[te] - mu) / sd)[:, 1]
        return pred

    res = {}
    for stem in stems:
        d = np.load(Path(out) / f'{stem}_signals.npz')
        seq = d['seq'].astype(int)
        rng = np.random.default_rng(0)
        out_s = {}
        for ev_name, ev in (('top1_wrong', ~d['correct'].astype(bool)), ('loss_above_median', d['loss'] > np.median(d['loss']))):
            y = ev.astype(int)
            base = cv_pred(d['entropy'][:, None], y, seq)
            uniq = np.unique(seq)
            out_s[ev_name] = {'base_auroc': float(roc_auc_score(y, base)), 'event_rate': float(y.mean())}
            for s in ('s_E', 's_Em', 's_G', 's_K', 's_W', 'pmax'):
                v = d[s]
                if np.allclose(v, 0):
                    out_s[ev_name][s] = 'identically zero'
                    continue
                f = v if s == 'pmax' else np.log(v + 1e-12)
                pred = cv_pred(np.stack([d['entropy'], f], 1), y, seq)
                gain = roc_auc_score(y, pred) - roc_auc_score(y, base)
                bs = []
                for _ in range(1000):
                    pick = rng.choice(uniq, len(uniq))
                    idx = np.concatenate([np.flatnonzero(seq == q) for q in pick])
                    bs.append(roc_auc_score(y[idx], pred[idx]) - roc_auc_score(y[idx], base[idx]))
                out_s[ev_name][s] = {'gain': float(gain), 'ci95': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
        res[stem] = out_s
        print(json.dumps({stem: out_s}, indent=1))
    (Path(out) / 'cg8_scores.json').write_text(json.dumps(res, indent=1))


def describe(out, stems):
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    res = {}
    for stem in stems:
        d = np.load(Path(out) / f'{stem}_signals.npz')
        y = (~d['correct'].astype(bool)).astype(int)
        out_s = {'m_median': float(np.median(d['m']))}
        for s in ('entropy', 'pmax', 's_E', 's_Em', 's_G', 's_K', 's_W'):
            v = d[s]
            if np.allclose(v, 0):
                out_s[s] = 'identically zero'
                continue
            f = v if s in ('entropy', 'pmax') else np.log(v + 1e-12)
            out_s[s] = {'auroc_alone': float(roc_auc_score(y, f)),
                        'rho_entropy': float(spearmanr(f, d['entropy']).statistic),
                        'rho_loss': float(spearmanr(f, d['loss']).statistic)}
        out_s['rho_sE_sEm'] = float(spearmanr(d['s_E'], d['s_Em']).statistic)
        res[stem] = out_s
        print(json.dumps({stem: out_s}, indent=1))
    (Path(out) / 'cg8_describe.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    OUT, FOLDER, MODE = sys.argv[1], sys.argv[2], sys.argv[3]
    Path(OUT).mkdir(parents=True, exist_ok=True)
    if MODE == 'signals':
        signals(OUT, FOLDER, next((a[5:] for a in sys.argv[4:] if a.startswith('ckpt=')), None))
    elif MODE == 'score':
        score(OUT, sys.argv[4:])
    elif MODE == 'describe':
        describe(OUT, sys.argv[4:])
    else:
        raise SystemExit(f'unknown mode {MODE}')
