"""CG8 sensitivity: is the null a property of the signals or of the test? (2026-12-07, descriptive, no calls)

    python3 cg8_sensitivity.py OUT checks <stem> [<stem> ...]
    python3 cg8_sensitivity.py OUT reference <stem> <folder>
    python3 cg8_sensitivity.py OUT headroom <stem> [<stem> ...]

OUT is the CG8 results folder (results/cg8); everything is written into OUT/sensitivity/. All three modes read the
per-token data CG8 already scored, so nothing here is blind: the readings describe the test, they decide no call.

'checks' re-scores the saved signals of cg8_geometry_errors.py under four variations of the registered score:
  every per-layer reading at once (per layer: log |anomaly| and its sign, log speed^2, log stiffest omega^2, the
  boundary work, and the wells' deflection where present), by logistic regression and by boosted trees;
  against the entropy and the top probability together (the whole output summary) instead of the entropy alone;
  on confident tokens only (top probability above 0.3, 0.5, 0.7);
  within deciles of the entropy (the mass-consistent anomaly's AUROC on its own at fixed entropy).
'reference' rebuilds the same 16,384 tokens (the harness's get_batch, default_rng(20261003)), checks that the
  model reproduces the stored entropy and correctness exactly, and reads GPT-2 small (same BPE, 0.7 nats better on
  these tokens) on the same 512-token windows: its probability of the model's top-1 token, of the true token, and
  its entropy. Writes <stem>_reference.npz.
'headroom' scores GPT-2's readings with CG8's own protocol: information from outside the model's output, so its gain
  says how much room the event leaves for any signal the output does not hold.

Score: as cg8_geometry_errors.score (logistic regression, features standardised within the training folds, five
folds by sequence, a 1,000-sample bootstrap over sequences for the 95% interval).
"""
import json
import sys
from pathlib import Path

import numpy as np

DBG = Path(__file__).resolve().parent


def cv_pred(X, y, seq, kind='lr'):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    folds = np.unique(seq) % 5
    pred = np.zeros(len(y))
    for f in range(5):
        te = folds[seq] == f
        mu, sd = X[~te].mean(0), X[~te].std(0) + 1e-12
        if kind == 'lr':
            clf = LogisticRegression(max_iter=2000).fit((X[~te] - mu) / sd, y[~te])
            pred[te] = clf.predict_proba((X[te] - mu) / sd)[:, 1]
        else:
            clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                 l2_regularization=1.0, random_state=0).fit(X[~te], y[~te])
            pred[te] = clf.predict_proba(X[te])[:, 1]
    return pred


def gain(y, pred, base, seq, rng, n=1000):
    from sklearn.metrics import roc_auc_score
    uniq = np.unique(seq)
    idx_of = {q: np.flatnonzero(seq == q) for q in uniq}
    bs = []
    for _ in range(n):
        idx = np.concatenate([idx_of[q] for q in rng.choice(uniq, len(uniq))])
        bs.append(roc_auc_score(y[idx], pred[idx]) - roc_auc_score(y[idx], base[idx]))
    return [float(roc_auc_score(y, pred) - roc_auc_score(y, base)), float(np.percentile(bs, 2.5)),
            float(np.percentile(bs, 97.5))]


def lg(v):
    return np.log(np.abs(v) + 1e-12)


def load(out, stem):
    d = np.load(Path(out) / f'{stem}_signals.npz')
    return d, d['seq'].astype(int), (~d['correct'].astype(bool)).astype(int)


def layer_readings(d):
    """Every per-layer reading as one feature row per token (gamma 0.1, dt 1 as in both models)."""
    anom = d['layer_dH'] + 0.1 * d['m'][None, :] * (d['layer_k_in'] + d['layer_k_out']) / 2
    parts = [lg(anom), np.sign(anom), lg(d['layer_k_in']), lg(d['layer_omega2']), d['layer_W']]
    if 'layer_s_G' in d.files:
        parts.append(lg(d['layer_s_G']))
    return np.concatenate(parts, 0).T


def checks(out, stems):
    from sklearn.metrics import roc_auc_score
    res = {}
    for stem in stems:
        d, seq, y = load(out, stem)
        rng = np.random.default_rng(0)
        H, P, Em = d['entropy'], d['pmax'], lg(d['s_Em'])
        A = layer_readings(d)
        bH = cv_pred(H[:, None], y, seq)
        bHP = cv_pred(np.stack([H, P], 1), y, seq)
        r = {'auroc_H': float(roc_auc_score(y, bH)), 'auroc_HP': float(roc_auc_score(y, bHP)),
             'n_layer_features': int(A.shape[1])}
        r['sEm_over_HP'] = gain(y, cv_pred(np.stack([H, P, Em], 1), y, seq), bHP, seq, rng)
        r['layers_lr_over_H'] = gain(y, cv_pred(np.column_stack([H, A]), y, seq), bH, seq, rng)
        r['layers_lr_over_HP'] = gain(y, cv_pred(np.column_stack([H, P, A]), y, seq), bHP, seq, rng)
        gHP = cv_pred(np.stack([H, P], 1), y, seq, 'gb')
        r['gb_auroc_HP'] = float(roc_auc_score(y, gHP))
        r['layers_gb_over_HP'] = gain(y, cv_pred(np.column_stack([H, P, A]), y, seq, 'gb'), gHP, seq, rng)
        conf = {}
        for cut in (0.3, 0.5, 0.7):
            c = P > cut
            yc, sc, Hc, Pc = y[c], seq[c], H[c], P[c]
            cH, cHP = cv_pred(Hc[:, None], yc, sc), cv_pred(np.stack([Hc, Pc], 1), yc, sc)
            row = {'tokens': int(c.sum()), 'errors': int(yc.sum()), 'auroc_H': float(roc_auc_score(yc, cH))}
            for s in ('s_E', 's_Em', 's_K', 's_W') + (('s_G',) if 'layer_s_G' in d.files else ()):
                f = lg(d[s][c])
                row[s] = {'over_H': gain(yc, cv_pred(np.stack([Hc, f], 1), yc, sc), cH, sc, rng),
                          'over_HP': gain(yc, cv_pred(np.stack([Hc, Pc, f], 1), yc, sc), cHP, sc, rng)}
            conf[f'pmax>{cut}'] = row
        r['confident'] = conf
        q = np.quantile(H, np.linspace(0, 1, 11))
        dec = np.clip(np.searchsorted(q, H, side='right') - 1, 0, 9)
        r['entropy_deciles'] = {'error_rate': [float(y[dec == k].mean()) for k in range(10)],
                                'sEm_auroc_alone': [float(roc_auc_score(y[dec == k], Em[dec == k])) for k in range(10)]}
        res[stem] = r
        print(json.dumps({stem: r}, indent=1), flush=True)
    (Path(out) / 'sensitivity' / 'cg8_sensitivity_checks.json').write_text(json.dumps(res, indent=1))


def reference(out, stem, folder):
    import torch
    from transformers import GPT2LMHeadModel
    import cg8_geometry_errors as C
    torch.set_num_threads(4)
    d, _, _ = load(out, stem)
    argv = list(sys.argv)
    model, g, ckpt = C.build(out, folder, None)
    sys.argv = argv
    model.eval()
    rng = np.random.default_rng(20261003)
    batches = [g['get_batch'](g['val_ids'], 4, 512, rng) for _ in range(8)]
    ref = GPT2LMHeadModel.from_pretrained('gpt2', local_files_only=True).eval()
    keep = {k: [] for k in ('x', 'y', 'argmax', 'H_model', 'ref_p_top', 'ref_p_true', 'ref_H')}
    for bi, (xb, yb) in enumerate(batches):
        x, y = torch.from_numpy(xb).long(), torch.from_numpy(yb).long()
        with torch.no_grad():
            lo = model(x)[0].float()
            p = torch.softmax(lo, -1)
            keep['H_model'].append((-(p * torch.log(p.clamp_min(1e-30))).sum(-1)).numpy())
            am = lo.argmax(-1)
            del lo, p
            q = torch.softmax(ref(x).logits.float(), -1)
            keep['ref_p_top'].append(q.gather(-1, am[..., None]).squeeze(-1).numpy())
            keep['ref_p_true'].append(q.gather(-1, y[..., None]).squeeze(-1).numpy())
            keep['ref_H'].append((-(q * torch.log(q.clamp_min(1e-30))).sum(-1)).numpy())
            del q
        keep['x'].append(xb); keep['y'].append(yb); keep['argmax'].append(am.numpy())
        print(f'   [batch {bi + 1} of 8 done]', flush=True)
    arr = {k: np.concatenate([a.reshape(-1) for a in v]) for k, v in keep.items()}
    dH = float(np.abs(arr['H_model'] - d['entropy']).max())
    dc = float(((arr['argmax'] == arr['y']) != d['correct'].astype(bool)).mean())
    print(f'CHECK  the tokens reproduce the CG8 run: max |d entropy| {dH:.1e}, correctness mismatch {dc:.1e}', flush=True)
    assert dH < 1e-3 and dc == 0.0, 'not the CG8 tokens'
    ref_loss = float(-np.log(arr['ref_p_true'] + 1e-30).mean())
    print(f'GPT-2 loss on these tokens {ref_loss:.3f} nats, the model {float(d["loss"].mean()):.3f}', flush=True)
    np.savez_compressed(Path(out) / 'sensitivity' / f'{stem}_reference.npz', **arr)
    meta = {'stem': stem, 'ckpt': ckpt, 'reference': 'gpt2 (124M)', 'ref_loss': ref_loss,
            'model_loss': float(d['loss'].mean()), 'checks': {'entropy': dH, 'correctness': dc}}
    (Path(out) / 'sensitivity' / f'{stem}_reference.json').write_text(json.dumps(meta, indent=1))


def headroom(out, stems):
    from sklearn.metrics import roc_auc_score
    res = {}
    for stem in stems:
        d, seq, y = load(out, stem)
        h = np.load(Path(out) / 'sensitivity' / f'{stem}_reference.npz')
        rng = np.random.default_rng(0)
        H, P = d['entropy'], d['pmax']
        sigs = {'ref_p_top': lg(h['ref_p_top']), 'ref_H': h['ref_H'], 'pmax': P, 's_Em': lg(d['s_Em'])}
        r = {}
        for sub, c in (('all', np.ones(len(y), bool)), ('pmax>0.5', P > 0.5)):
            yc, sc, Hc, Pc = y[c], seq[c], H[c], P[c]
            cH, cHP = cv_pred(Hc[:, None], yc, sc), cv_pred(np.stack([Hc, Pc], 1), yc, sc)
            row = {'tokens': int(c.sum()), 'auroc_H': float(roc_auc_score(yc, cH)),
                   'auroc_HP': float(roc_auc_score(yc, cHP))}
            for k, f in sigs.items():
                f = f[c]
                row[k] = {'auroc_alone': float(roc_auc_score(yc, -f if k in ('ref_p_top', 'pmax') else f)),
                          'over_H': gain(yc, cv_pred(np.stack([Hc, f], 1), yc, sc), cH, sc, rng)}
                if k != 'pmax':
                    row[k]['over_HP'] = gain(yc, cv_pred(np.stack([Hc, Pc, f], 1), yc, sc), cHP, sc, rng)
            r[sub] = row
        res[stem] = r
        print(json.dumps({stem: r}, indent=1), flush=True)
    (Path(out) / 'sensitivity' / 'cg8_headroom.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    OUT, MODE = sys.argv[1], sys.argv[2]
    (Path(OUT) / 'sensitivity').mkdir(parents=True, exist_ok=True)
    if MODE == 'checks':
        checks(OUT, sys.argv[3:])
    elif MODE == 'reference':
        sys.path.insert(0, str(DBG))
        reference(OUT, sys.argv[3], sys.argv[4])
    elif MODE == 'headroom':
        headroom(OUT, sys.argv[3:])
    else:
        raise SystemExit(f'unknown mode {MODE}')
