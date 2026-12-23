#!/usr/bin/env python3
"""template_depth_test.py with the particles' state vectors kept (2026-11-26), for template_metric_fit.py.
    python3 template_vectors_extract.py OUT FOLDER name=<stem> [threads=8]
Runs template_depth_test.py unchanged and adds, per premise, the whitened vector of every particle for each state h0 ... hL
(float16, whitened by ordinary text as the stored cosines are). Writes OUT/depth_<stem>.pkl with a 'vec' entry per premise.
Since 2026-12-23 (test XD of companion_notes/semantic_templates/Template_Hosts_Time_Flow_and_Energy.md) the pkl also holds
'white': kind -> (mu, M), the whitening of each state h0 ... hL, z = (x - mu) @ M with M = U / sqrt(e + 0.1 mean e) from the
eigenvectors U and eigenvalues e of the kind's ordinary-text covariance. The columns of U come in each layer's own eigenvalue order
and with arbitrary signs, so the stored z of two layers are not in common coordinates; z @ U.T (U = M with unit columns) is the
same whitening with the state's own axes kept."""
from pathlib import Path
DBG = Path(__file__).resolve().parent
src = (DBG / 'template_depth_test.py').read_text()
old = "res[i] = dict(roles=ro_, st=st)"
assert src.count(old) == 1
src = src.replace(old, "res[i] = dict(roles=ro_, st=st, vec={k: Z[k][a:e_].astype(np.float16) for k in KINDS if k[0] == 'h'})")
old = "pickle.dump(dict(meta=meta, res=res, L=L_, kinds=KINDS),"
assert src.count(old) == 1
src = src.replace(old, "pickle.dump(dict(meta=meta, res=res, L=L_, kinds=KINDS, white={k: W[k] for k in KINDS if k[0] == 'h'}),")
exec(compile(src, str(DBG / 'template_depth_test.py'), 'exec'), {'__name__': '__main__', '__file__': str(DBG / 'template_depth_test.py')})
