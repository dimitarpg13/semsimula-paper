"""Recheck of Arms 2 and 5 of the Riemannian diagnostic battery (June 2026), on CPU.

The battery (``colab_riemannian_diagnostic.ipynb``, report in
``results/semsimula_riemannian_diagnostic/``) ran five arms on three TinyStories
checkpoints (multi-xi SPLM, Fock v2.1 PARFLM, Fock Attention PARFLM; d = 256,
L = 8).  This script reloads the same checkpoints and the same three batches
(TinyStories validation, first 2,000 stories, ``default_rng(42)``) and

1. reproduces the June Arm 2 and Arm 5 readings, as a check that the models and
   data are the same;

2. reads Arm 2 again in layer time.  With ``u`` the step into layer ``l``
   (``h_l - h_{l-1}``), ``a`` the observed second difference
   (``h_{l+1} - 2 h_l + h_{l-1}``), ``f`` the model's conservative force at
   ``h_l`` and ``m`` its mass, all three models' layer step before any
   projection or non-conservative increment is

       a_step = (dt^2 f / m - gamma dt u) / (1 + gamma dt)

   (semi-implicit damped Euler for the SPLM, damped position Verlet for the
   PARF models).  June's "undamped" prediction,
   ``(2 u <grad V, u> - |u|^2 grad V) / (2T)`` with ``2T = m |u|^2``, equals
   ``(2 P_u grad V - grad V) / m``: the same component normal to ``u`` as the
   force ``-grad V / m``, the opposite sign along ``u``.  It is the geodesic
   equation of the Jacobi metric in that metric's own parameter, not in layer
   time.  For each prediction the script reports the token-mean cosine and the
   magnitude compliance ``1 - mean |a - p|^2 / mean |a|^2`` (June's
   definitions), plus the cosine of the parts normal to ``u`` (the bending,
   which does not depend on how time is parametrised) and the correlation of
   the parts along ``u``.  Replay checks confirm that the trajectory and inputs
   reproduce the model's own step;

3. reads Arm 5 again out of sample.  June fitted ``Delta h = M h + b`` on all
   512 tokens of a batch, in sample, with 257 coefficients per output
   dimension; a fit of pure noise of that shape scores R^2 = 0.50 and an
   asymmetry ratio ``|M - M^T| / |M|`` of 1.41.  Here each batch is held out in
   turn, the fit uses the other two (1,024 tokens), and the held-out R^2 is set
   against pure-noise and shuffled-pairing baselines of the same shape.  The
   agreement of maps fitted on different batches (cosine of the matrices)
   tells whether ``M`` is signal or noise, and a split-half estimate of the
   asymmetry ratio, ``<A1, A2> / <M1, M2>`` with ``A = M - M^T``, removes the
   noise that is independent between batches.  A fit of ``Delta h`` on
   ``(h_l, u)`` shows how much the incoming step explains.

Memory: under 3 GB (three 3-6M-parameter models, one at a time; trajectories of
3 x 4 x 128 tokens).  Runtime: a few minutes after the checkpoint download.

Usage (from anywhere)::

    python3 riemannian_battery_recheck.py            # all three models
    python3 riemannian_battery_recheck.py --models splm

Writes ``results/semsimula_riemannian_diagnostic/recheck/riemannian_battery_recheck.json``.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import fields as dc_fields
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SCALEUP = HERE.parent
ARCH = SCALEUP.parent
for _p in (SCALEUP, ARCH / "sarf_mass_variant", ARCH / "energetic_minima",
           ARCH / "parf", ARCH / "multixi", ARCH):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

RES = SCALEUP / "results" / "semsimula_riemannian_diagnostic"
OUT = RES / "recheck"
JUNE = RES / "riemannian_diagnostic_report.json"
LOGFREQ = SCALEUP / "results" / "logfreq_surprisal_tinystories.npy"

HF_CKPTS = {
    "Multi-Xi SPLM": ("dimitarpg13/semsimula-splm-multixi", "checkpoint/model_16k.pt"),
    "Fock v2.1": ("dimitarpg13/semsimula-fock-parflm", "checkpoint/model.pt"),
    "Fock Attention": ("dimitarpg13/semsimula-fock-attention", "checkpoint/model.pt"),
}
SHORT = {"splm": "Multi-Xi SPLM", "fock_v21": "Fock v2.1", "fock_attn": "Fock Attention"}

N_BATCHES, BATCH_SIZE, BLOCK_SIZE = 3, 4, 128


# ----------------------------------------------------------------------------
# Models and data, as in the notebook (cells 2 and 3)
# ----------------------------------------------------------------------------
def registry():
    from model_multixi import ScalarPotentialLMSARFMassLNMultiXi, SPLMSARFMassLNMultiXiConfig
    from model_fock_parf_multixi import FockMultiXiPARFLM, FockMultiXiPARFConfig
    from model_fock_attention import FockAttentionPARFLM, FockAttentionConfig
    return {
        "Multi-Xi SPLM": (SPLMSARFMassLNMultiXiConfig, ScalarPotentialLMSARFMassLNMultiXi, True),
        "Fock v2.1": (FockMultiXiPARFConfig, FockMultiXiPARFLM, False),
        "Fock Attention": (FockAttentionConfig, FockAttentionPARFLM, False),
    }


def load_model(name):
    from huggingface_hub import hf_hub_download
    Cfg, Model, is_splm = registry()[name]
    repo, fname = HF_CKPTS[name]
    path = hf_hub_download(repo_id=repo, filename=fname)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg_dict = ck.get("config") or ck.get("model_cfg") or ck.get("cfg", {})
    dropped = []
    if isinstance(cfg_dict, dict):
        known = {f.name for f in dc_fields(Cfg)}
        dropped = sorted(k for k in cfg_dict if k not in known)
        cfg = Cfg(**{k: v for k, v in cfg_dict.items() if k in known})
    else:
        cfg = cfg_dict
    if hasattr(cfg, "logfreq_path"):
        cfg.logfreq_path = str(LOGFREQ)
    model = Model(cfg)
    sd = ck.get("model_state_dict") or ck.get("state_dict") or ck
    res = model.load_state_dict(sd, strict=False)
    model.eval()
    info = {
        "checkpoint": f"{repo}/{fname}",
        "missing_keys": list(res.missing_keys),
        "unexpected_keys": list(res.unexpected_keys),
        "config_keys_dropped": dropped,
        "n_params": int(sum(p.numel() for p in model.parameters())),
    }
    del ck, sd
    return model, is_splm, info


def load_batches():
    import pyarrow.parquet as pq
    import data_module as dm
    vp = Path(dm.DATA_DIR) / "tinystories_val.parquet"
    texts = pq.read_table(vp, columns=["text"])["text"].to_pylist()
    ids = dm._gpt2_tokenize("\n\n".join(texts[:min(len(texts), 2000)]))
    rng = np.random.default_rng(42)
    return [torch.tensor(dm.get_batch(ids, BATCH_SIZE, BLOCK_SIZE, rng)[0]) for _ in range(N_BATCHES)]


def get_mass(model, x, is_splm):
    with torch.no_grad():
        if is_splm:
            m = model.compute_mass(x, model._embed(x))
        else:
            m = model.compute_mass(x)
    if isinstance(m, torch.Tensor):
        m = m.detach()
        if m.dim() == 2:
            m = m.unsqueeze(-1)
        return m                                   # (B, T, 1) or broadcastable
    return torch.tensor(float(m))


def trajectory(model, x, is_splm):
    with torch.enable_grad():
        if is_splm:
            out = model(x, targets=None, return_trajectory=True, return_xi_trajectory=False)
        else:
            out = model(x, targets=None, return_trajectory=True)
    return [h.detach().float() for h in out[2]]


def scalar(v):
    return float(v.item()) if isinstance(v, torch.Tensor) else float(v)


# ----------------------------------------------------------------------------
# Forces
# ----------------------------------------------------------------------------
def grad_vtheta(model, h):
    """June's gradient: d V_theta(xi(h_detached), h) / dh (cell 5, compute_grad_V)."""
    with torch.enable_grad():
        h_in = h.detach().clone().requires_grad_(True)
        xis = model.xi_module(h_in.detach())
        V = model.V_theta(xis, h_in)
        g = torch.autograd.grad(V.sum(), h_in)[0]
    return g.detach()


def conservative_force(model, h, ell, is_splm):
    """The model's own conservative force at h: -grad V_theta for the SPLM,
    -grad (V_theta + V_phi) for the PARF models (``_layer_forces``)."""
    cfg = model.cfg
    with torch.enable_grad():
        h_in = h.detach().clone().requires_grad_(True)
        if is_splm:
            xi_in = h_in.detach() if getattr(cfg, "causal_force", True) else h_in
            xis = model.xi_module(xi_in)
            V = model.V_theta(xis, h_in).sum()
            f = -torch.autograd.grad(V, h_in)[0]
        else:
            xi_live = getattr(cfg, "xi_grad_path", "default") == "live"
            xi_in = h_in.detach() if (getattr(cfg, "causal_force", True) and not xi_live) else h_in
            xis = model.xi_module(xi_in)
            f = model._layer_forces(h_in, xis, ell)
    return f.detach()


# ----------------------------------------------------------------------------
# Arm 2 in layer time
# ----------------------------------------------------------------------------
def tok_cos(a, p):
    A, P = a.reshape(-1, a.shape[-1]), p.reshape(-1, p.shape[-1])
    return float(torch.nn.functional.cosine_similarity(A, P, dim=-1).mean())


def tok_r2(a, p):
    return float(1.0 - ((a - p) ** 2).sum(-1).mean() / ((a ** 2).sum(-1).mean()).clamp(min=1e-12))


def split_along(x, uhat):
    par = (x * uhat).sum(-1, keepdim=True)
    return par, x - par * uhat


def arm2(model, is_splm, batches):
    gamma, dt = scalar(model.gamma), float(getattr(model.cfg, "dt", 1.0))
    den = 1.0 + gamma * dt
    names = ["june_undamped", "june_damped", "step_equation", "step_equation_vtheta_only",
             "force_only", "friction_only"]
    acc = {k: {"cos": None, "r2": None} for k in names}
    extra = {"normal_cos_force": None, "along_corr_june_undamped": None,
             "along_corr_step_equation": None, "residual_share": None}
    replay = []
    for bi, x in enumerate(batches):
        traj = trajectory(model, x, is_splm)
        L = len(traj) - 1
        m = get_mass(model, x, is_splm)
        if acc["step_equation"]["cos"] is None:
            for k in names:
                acc[k] = {"cos": [[] for _ in range(L - 1)], "r2": [[] for _ in range(L - 1)]}
            for k in extra:
                extra[k] = [[] for _ in range(L - 1)]
        for ell in range(1, L):
            hp, h, hn = traj[ell - 1], traj[ell], traj[ell + 1]
            u, a = h - hp, hn - 2 * h + hp
            gV = grad_vtheta(model, h)
            f = conservative_force(model, h, ell, is_splm)
            un2 = (u ** 2).sum(-1, keepdim=True)
            twoT = (m * un2).clamp(min=1e-8)
            p_und = (2.0 * u * (gV * u).sum(-1, keepdim=True) - un2 * gV) / twoT
            preds = {
                "june_undamped": p_und,
                "june_damped": p_und - gamma * u,
                "step_equation": (dt * dt * f / m - gamma * dt * u) / den,
                "step_equation_vtheta_only": (dt * dt * (-gV) / m - gamma * dt * u) / den,
                "force_only": dt * dt * f / (m * den),
                "friction_only": -gamma * dt * u / den,
            }
            for k, p in preds.items():
                acc[k]["cos"][ell - 1].append(tok_cos(a, p))
                acc[k]["r2"][ell - 1].append(tok_r2(a, p))
            uhat = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            a_par, a_nrm = split_along(a, uhat)
            f_par, f_nrm = split_along(f / m, uhat)
            und_par, _ = split_along(p_und, uhat)
            st_par, _ = split_along(preds["step_equation"], uhat)
            extra["normal_cos_force"][ell - 1].append(tok_cos(a_nrm, f_nrm))
            extra["along_corr_june_undamped"][ell - 1].append(
                float(np.corrcoef(a_par.flatten().numpy(), und_par.flatten().numpy())[0, 1]))
            extra["along_corr_step_equation"][ell - 1].append(
                float(np.corrcoef(a_par.flatten().numpy(), st_par.flatten().numpy())[0, 1]))
            extra["residual_share"][ell - 1].append(1.0 - tok_r2(a, preds["step_equation"]))
        replay.append(replay_check(model, is_splm, x, traj, m, gamma, dt))
        del traj
        gc.collect()

    def summarise(per_layer):
        per = [float(np.mean(v)) for v in per_layer]
        return {"per_layer": per, "mean": float(np.mean(per))}

    out = {"gamma": gamma, "dt": dt,
           "predictions": {k: {"cos": summarise(v["cos"]), "r2": summarise(v["r2"])} for k, v in acc.items()},
           "bending_and_tangent": {k: summarise(v) for k, v in extra.items()},
           "replay": replay}
    return out


def replay_check(model, is_splm, x, traj, m, gamma, dt):
    """Rebuild each layer from the trajectory with the model's own step and
    report the largest difference from the stored next state, plus the shares
    of the step that the projection (and the exchange force) contribute."""
    cfg = model.cfg
    rep = {"max_abs_replay_error": None}
    with torch.enable_grad():
        if is_splm:
            # Walk the SPLM integrator, keeping its internal velocity.
            h = traj[0].clone()
            v = torch.zeros_like(h)
            errs, proj_share = [], []
            for ell in range(cfg.L):
                f = conservative_force(model, h, ell, True)
                v = (v + dt * f / m) / (1.0 + dt * gamma)
                pre = h + dt * v
                post = model._project(pre).detach() if getattr(cfg, "ln_after_step", False) else pre
                errs.append(float((post - traj[ell + 1]).abs().max()))
                step = traj[ell + 1] - traj[ell]
                proj_share.append(float(((post - pre) ** 2).sum(-1).mean() / (step ** 2).sum(-1).mean()))
                h = traj[ell + 1].clone()
            rep["max_abs_replay_error"] = max(errs)
            rep["projection_share_of_step_sq"] = proj_share
        elif hasattr(model, "_baseline_layer_step"):
            errs, ex_share = [], []
            for ell in range(cfg.L):
                h, hp = traj[ell], traj[ell - 1] if ell > 0 else traj[0]
                hn, _ = model._baseline_layer_step(h.clone(), hp.clone(), m, model.gamma, dt, ell)
                errs.append(float((hn.detach() - traj[ell + 1]).abs().max()))
                h_v = type(model).__mro__[1]._layer_step(model, h.clone(), hp.clone(), m, model.gamma, dt, layer_idx=ell)
                inc = (dt * dt / (m * (1.0 + dt * gamma))) * torch.tanh(model.exchange_scale) * model.exchange_force(h_v)
                step = traj[ell + 1] - traj[ell]
                ex_share.append(float((inc.detach() ** 2).sum(-1).mean() / (step ** 2).sum(-1).mean()))
            rep["max_abs_replay_error"] = max(errs)
            rep["exchange_share_of_step_sq"] = ex_share
        else:
            rep["note"] = "no single-layer replay (register state); see residual_share"
    return rep


# ----------------------------------------------------------------------------
# Arm 5 out of sample
# ----------------------------------------------------------------------------
def fit_ols(X, Y, intercept=True):
    if intercept:
        Xa = np.hstack([X, np.ones((len(X), 1), X.dtype)])
        W, *_ = np.linalg.lstsq(Xa, Y, rcond=None)
        return W[:-1].T, W[-1]                       # M (out, in), b
    W, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return W.T, np.zeros(Y.shape[1], X.dtype)


def r2_uniform(Y, P):
    """sklearn's multi-output R^2 (uniform average over output dimensions)."""
    ss_res = ((Y - P) ** 2).sum(0)
    ss_tot = ((Y - Y.mean(0)) ** 2).sum(0)
    return float(np.mean(1.0 - ss_res / np.maximum(ss_tot, 1e-12)))


def r2_pooled(Y, P):
    return float(1.0 - ((Y - P) ** 2).sum() / max(((Y - Y.mean(0)) ** 2).sum(), 1e-12))


def fit_ridge(X, Y, lam):
    """Ridge with intercept: centre, then M = Yc^T Xc (Xc^T Xc + lam I)^-1."""
    xm, ym = X.mean(0), Y.mean(0)
    Xc, Yc = X - xm, Y - ym
    G = Xc.T @ Xc
    M = np.linalg.solve(G + lam * np.eye(G.shape[0]), Xc.T @ Yc).T
    return M, ym - xm @ M.T


def asym(M):
    return float(np.linalg.norm(M - M.T) / max(np.linalg.norm(M), 1e-12))


def mat_cos(A, B):
    return float((A * B).sum() / max(np.linalg.norm(A) * np.linalg.norm(B), 1e-12))


def split_half_asym(M1, M2):
    A1, A2 = M1 - M1.T, M2 - M2.T
    num, den = float((A1 * A2).sum()), float((M1 * M2).sum())
    return float(np.sqrt(num / den)) if den > 0 and num > 0 else None


def arm5_layer(Xs, Ys, Us, rng):
    """Xs, Ys, Us: per batch, (512, d) float64 arrays (Us: incoming step or None)."""
    from sklearn.linear_model import LinearRegression
    nb, d = len(Xs), Xs[0].shape[1]
    r = {}
    # June: in sample, one batch, float32, sklearn.
    r["june_insample_r2_full"] = float(np.mean([
        LinearRegression().fit(X.astype(np.float32), Y.astype(np.float32)).score(X.astype(np.float32), Y.astype(np.float32))
        for X, Y in zip(Xs, Ys)]))
    r["june_asymmetry"] = float(np.mean([
        asym(LinearRegression(fit_intercept=False).fit(X.astype(np.float32), Y.astype(np.float32)).coef_)
        for X, Y in zip(Xs, Ys)]))
    ho_full, ho_sym, ho_noise, ho_shuf, ho_hu, ho_h_same, asy_1024 = [], [], [], [], [], [], []
    for t in range(nb):
        tr = [i for i in range(nb) if i != t]
        Xtr, Ytr = np.vstack([Xs[i] for i in tr]), np.vstack([Ys[i] for i in tr])
        Xte, Yte = Xs[t], Ys[t]
        M, b = fit_ols(Xtr, Ytr, True)
        ho_full.append(r2_uniform(Yte, Xte @ M.T + b))
        M0, _ = fit_ols(Xtr, Ytr, False)
        asy_1024.append(asym(M0))
        ho_sym.append(r2_pooled(Yte, Xte @ ((M0 + M0.T) / 2).T))
        # shuffled pairing: inputs and outputs from different tokens
        Ms, bs = fit_ols(Xtr, Ytr[rng.permutation(len(Ytr))], True)
        ho_shuf.append(r2_uniform(Yte[rng.permutation(len(Yte))], Xte @ Ms.T + bs))
        # pure noise of the same shape
        Gx, Gy = rng.standard_normal(Xtr.shape), rng.standard_normal(Ytr.shape)
        Mn, bn = fit_ols(Gx, Gy, True)
        Gxt, Gyt = rng.standard_normal(Xte.shape), rng.standard_normal(Yte.shape)
        ho_noise.append(r2_uniform(Gyt, Gxt @ Mn.T + bn))
        if Us is not None:
            Ztr = np.hstack([Xtr, np.vstack([Us[i] for i in tr])])
            Zte = np.hstack([Xte, Us[t]])
            Mz, bz = fit_ols(Ztr, Ytr, True)
            ho_hu.append(r2_uniform(Yte, Zte @ Mz.T + bz))
            ho_h_same.append(ho_full[-1])
    r["heldout_r2_full"] = float(np.mean(ho_full))
    if ho_h_same:
        r["heldout_r2_full_same_layers"] = float(np.mean(ho_h_same))
    # conditioning of the inputs (centred, all three batches)
    Xall = np.vstack(Xs)
    sv = np.linalg.svd(Xall - Xall.mean(0), compute_uv=False)
    r["input_condition_number"] = float(sv[0] / max(sv[-1], 1e-300))
    r["input_rank_1e-6"] = int((sv > 1e-6 * sv[0]).sum())
    # ridge: choose lambda by held-out R^2 over the three folds
    scale = float(np.trace((Xall - Xall.mean(0)).T @ (Xall - Xall.mean(0)))) / d / len(Xall) * 1024
    grid = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
    scores = []
    for g in grid:
        sc = []
        for t in range(nb):
            tr = [i for i in range(nb) if i != t]
            M, b = fit_ridge(np.vstack([Xs[i] for i in tr]), np.vstack([Ys[i] for i in tr]), g * scale)
            sc.append(r2_uniform(Ys[t], Xs[t] @ M.T + b))
        scores.append(float(np.mean(sc)))
    gbest = grid[int(np.argmax(scores))]
    lam = gbest * scale * len(Xs[0]) / 1024
    r["ridge_lambda_factor"] = gbest
    r["ridge_heldout_r2"] = float(max(scores))
    Mr = [fit_ridge(X, Y, lam)[0] for X, Y in zip(Xs, Ys)]
    r["ridge_map_cosine_between_batches"] = float(np.mean([mat_cos(Mr[i], Mr[j]) for i, j in [(0, 1), (0, 2), (1, 2)]]))
    Mall, ball = fit_ridge(Xall, np.vstack(Ys), lam * len(Xall) / len(Xs[0]))
    r["ridge_asymmetry"] = asym(Mall)
    ho_sym_r = []
    for t in range(nb):
        tr = [i for i in range(nb) if i != t]
        Xtr, Ytr = np.vstack([Xs[i] for i in tr]), np.vstack([Ys[i] for i in tr])
        M, _ = fit_ridge(Xtr, Ytr, lam * len(Xtr) / len(Xs[0]))
        Ms_ = (M + M.T) / 2
        ho_sym_r.append(r2_uniform(Ys[t], (Xs[t] - Xtr.mean(0)) @ Ms_.T + Ytr.mean(0)))
    r["ridge_heldout_r2_sym"] = float(np.mean(ho_sym_r))
    Gn = [fit_ridge(rng.standard_normal(X.shape), rng.standard_normal(Y.shape), float(len(X)) * gbest)[0] for X, Y in zip(Xs, Ys)]
    r["ridge_map_cosine_between_batches_noise"] = float(np.mean([mat_cos(Gn[i], Gn[j]) for i, j in [(0, 1), (0, 2), (1, 2)]]))
    r["ridge_asymmetry_noise"] = float(np.mean([asym(G) for G in Gn]))
    r["heldout_r2_sym"] = float(np.mean(ho_sym))
    r["heldout_r2_noise"] = float(np.mean(ho_noise))
    r["heldout_r2_shuffled"] = float(np.mean(ho_shuf))
    r["asymmetry_fit_1024"] = float(np.mean(asy_1024))
    if ho_hu:
        r["heldout_r2_h_and_step"] = float(np.mean(ho_hu))
    # agreement of maps fitted on different batches, and split-half asymmetry
    Ms_ = [fit_ols(X, Y, False)[0] for X, Y in zip(Xs, Ys)]
    pairs = [(0, 1), (0, 2), (1, 2)]
    r["map_cosine_between_batches"] = float(np.mean([mat_cos(Ms_[i], Ms_[j]) for i, j in pairs]))
    sh = [split_half_asym(Ms_[i], Ms_[j]) for i, j in pairs]
    r["split_half_asymmetry"] = (float(np.mean([s for s in sh if s is not None]))
                                 if any(s is not None for s in sh) else None)
    Gs = [fit_ols(rng.standard_normal(X.shape), rng.standard_normal(Y.shape), False)[0] for X, Y in zip(Xs, Ys)]
    r["map_cosine_between_batches_noise"] = float(np.mean([mat_cos(Gs[i], Gs[j]) for i, j in pairs]))
    return r


def arm5(model, is_splm, batches, seed=0):
    rng = np.random.default_rng(seed)
    trajs = [trajectory(model, x, is_splm) for x in batches]
    L, d = len(trajs[0]) - 1, trajs[0][0].shape[-1]
    per = []
    for ell in range(L):
        Xs = [t[ell].reshape(-1, d).double().numpy() for t in trajs]
        Ys = [(t[ell + 1] - t[ell]).reshape(-1, d).double().numpy() for t in trajs]
        Us = None if ell == 0 else [(t[ell] - t[ell - 1]).reshape(-1, d).double().numpy() for t in trajs]
        per.append(arm5_layer(Xs, Ys, Us, rng))
    keys = list(dict.fromkeys(k for p in per for k in p))
    mean = {}
    for k in keys:
        vals = [p[k] for p in per if p.get(k) is not None]
        mean[k] = float(np.mean(vals)) if vals else None
    return {"per_layer": per, "mean": mean}


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="splm,fock_v21,fock_attn")
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    names = [SHORT[s] for s in args.models.split(",")]
    june = json.load(open(JUNE))
    t0 = time.time()
    batches = load_batches()
    print(f"batches: {[tuple(b.shape) for b in batches]}  ({time.time() - t0:.0f} s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / "riemannian_battery_recheck.json"
    report = json.load(open(out_path)) if out_path.exists() else {}
    report.setdefault("models", {})
    report["setup"] = {"batches": N_BATCHES, "batch_size": BATCH_SIZE, "block_size": BLOCK_SIZE,
                       "data": "TinyStories validation, first 2,000 stories, default_rng(42)",
                       "device": "cpu", "dtype": "float32 models; float64 regressions for the held-out fits"}
    for name in names:
        t1 = time.time()
        model, is_splm, info = load_model(name)
        cfg = model.cfg
        info.update({"gamma": scalar(model.gamma), "dt": float(getattr(cfg, "dt", 1.0)),
                     "L": int(cfg.L), "d": int(cfg.d),
                     "causal_force": bool(getattr(cfg, "causal_force", True)),
                     "ln_after_step": bool(getattr(cfg, "ln_after_step", False)),
                     "integrator": str(getattr(cfg, "integrator", "semi-implicit Euler" if is_splm else "verlet"))})
        print(f"\n== {name}: {info['n_params']:,} params, missing {len(info['missing_keys'])}, "
              f"unexpected {len(info['unexpected_keys'])}, gamma {info['gamma']:.4f}, dt {info['dt']}", flush=True)
        a2 = arm2(model, is_splm, batches)
        j2 = june["arm2_geodesic_compliance_damped_vs_undamped"][name]
        a2["june_report"] = {"cos_undamped": j2["mean_cosine_undamped"], "cos_damped": j2["mean_cosine_damped"],
                             "r2_undamped": j2["mean_compliance_undamped"], "r2_damped": j2["mean_compliance_damped"]}
        a5 = arm5(model, is_splm, batches)
        j5 = june["arm5_conservativity_damping_separator"][name]
        a5["june_report"] = {"r2_full": j5["mean_r2_full"], "r2_sym": j5["mean_r2_sym"], "asymmetry": j5["mean_asymmetry"]}
        report["models"][name] = {"load": info, "arm2": a2, "arm5": a5}
        P = a2["predictions"]
        print(f"  Arm 2 reproduction: cos und {P['june_undamped']['cos']['mean']:.3f} (June {j2['mean_cosine_undamped']:.3f}), "
              f"dmp {P['june_damped']['cos']['mean']:.3f} (June {j2['mean_cosine_damped']:.3f})", flush=True)
        for k in P:
            print(f"    {k:28s} cos {P[k]['cos']['mean']:+.3f}   R2 {P[k]['r2']['mean']:+.3f}")
        bt = a2["bending_and_tangent"]
        print(f"    normal-part cosine (force) {bt['normal_cos_force']['mean']:+.3f}; along-u corr: June und "
              f"{bt['along_corr_june_undamped']['mean']:+.3f}, step eq {bt['along_corr_step_equation']['mean']:+.3f}")
        print(f"    replay: {a2['replay'][0]}")
        M5 = a5["mean"]
        print(f"  Arm 5 reproduction: in-sample R2 {M5['june_insample_r2_full']:.3f} (June {j5['mean_r2_full']:.3f}), "
              f"asymmetry {M5['june_asymmetry']:.3f} (June {j5['mean_asymmetry']:.3f})")
        print(f"    held-out R2 full {M5['heldout_r2_full']:+.3f} | noise {M5['heldout_r2_noise']:+.3f} | shuffled "
              f"{M5['heldout_r2_shuffled']:+.3f} | layers 1-on: h only {M5.get('heldout_r2_full_same_layers')}, with incoming step {M5.get('heldout_r2_h_and_step')}")
        print(f"    inputs: condition number {M5['input_condition_number']:.3g}, rank {M5['input_rank_1e-6']}; ridge: held-out R2 "
              f"{M5['ridge_heldout_r2']:+.3f}, map cosine {M5['ridge_map_cosine_between_batches']:.3f} (noise "
              f"{M5['ridge_map_cosine_between_batches_noise']:.3f}), asymmetry {M5['ridge_asymmetry']:.3f} (noise "
              f"{M5['ridge_asymmetry_noise']:.3f}), held-out R2 sym {M5['ridge_heldout_r2_sym']:+.3f}")
        print(f"    held-out R2 sym {M5['heldout_r2_sym']:+.3f}; asymmetry (1,024 fit) {M5['asymmetry_fit_1024']:.3f}; "
              f"map cosine between batches {M5['map_cosine_between_batches']:.3f} (noise {M5['map_cosine_between_batches_noise']:.3f}); "
              f"split-half asymmetry {M5['split_half_asymmetry']}")
        print(f"  ({time.time() - t1:.0f} s)", flush=True)
        with open(out_path, "w") as fh:
            json.dump(report, fh, indent=1)
        del model
        gc.collect()
    print(f"\nwrote {out_path}  (total {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
