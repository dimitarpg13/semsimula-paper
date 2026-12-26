"""Test WV-b: an analysis of why the well misses (written 2026-12-26, after the score; descriptive, nothing here is called, no
model is run). Reads the saved files of debug/template_well_decision.py only.

Inputs, in the working folder WORK of template_well_decision.py after its test stage:
  cap_<stem>.npz/.json   per form T: the well's coordinate map A_T (raw state -> 7 coordinates), Bt, the centre mu_T, the valid
                         mean hbar, the uniform direction u; the development premises' states entering every layer at t*, the
                         valid premises' margins m0 without a push; the chosen layer
  dev_<stem>.json        every development reading of the strength search (pilot: every fifth valid premise; full: all)
  test_<stem>/MT_*.npz   per premise on the MT test premises: the margin and the state entering layer l* + 1 at t*, without a
                         push and with each arm at its operating strength
  meta_<stem>.json       in the capture's source folder: the clause (content) of every premise
Writes OUT/template_well_decision_analysis.json.

Notation, per model and form: Y(h) = h A (the seven coordinates, the last one the margin coordinate), C the covariance of Y over
the valid development premises, ybar their mean, y the centre (the mean over the top third by margin), s_j = sqrt(C_jj).
The pull field P(h) = exp(-q(h)/2) (mu - h) Bt Bt^T, q(h) = |(h - mu) Bt|^2: the basin kick's displacement per unit of kappa and
the well's force per unit of depth; P(hbar) is the uniform arms' direction (u = P(hbar)/|P(hbar)|). Its effect on the
coordinates is dY = P A = exp(-q/2) (y - Y) C^-1 A^T A / 4.

Readings, per model and form:
  1 geometry      (y - ybar)_j / s_j; the Mahalanobis length of y - ybar; the median Mahalanobis distance of the premises from
                  ybar and from y; the share of valid premises above the centre on the margin coordinate; the twins' mean
                  offset from the centre, (ybar_twin - y)_j / s_j
  2 clauses       the share of the variance between clauses (the variance of the clause means, premises weighted equally, over
                  the total) of the margin and of every coordinate; the top third's composition (clauses touched, share of its
                  members whose clause has at least half of its wordings in it)
  3 pull field    over the valid premises (and the twins): the common share |mean dY|^2 / mean |dY|^2 in the metric C^-1; the
                  ratio |mean P| / |P(hbar)| and their cosine; the root mean square of |dY| over |dY(hbar)| in the metric C^-1
                  (how far the typical premise is moved against the valid mean state, at the same strength); the share of the
                  centre's offset, in squared cloud standard deviations, on the margin coordinate; the share of premises pulled down on the margin coordinate; the
                  median cosine in the metric C^-1 between dY and y - Y (does the field move the coordinates toward the centre);
                  the stiffness ratio (A^T A)_jj / C_jj per coordinate over its mean (a raw-space push moves coordinate j, in
                  cloud standard deviations, in proportion to its square root); the share of the push at the valid mean, in
                  squared cloud standard deviations, per coordinate; the layer's own mean move from l* to l* + 1 without a push;
                  GPT-2: the kick's exact narrowing per coordinate at unit strength at its own block, -cov(dY_j, Y_j) / var(Y_j)
  4 linear read   the least-squares regression of m0 on Y (in sample, as the design fitted it): coefficients gamma and R^2;
                  the margin change it predicts at unit strength, sum_j gamma_j dY_j, for the uniform direction and for the pull
                  field (GPT-2: in nats, at the kick's and steering's units, on the pilot premises; SR2-NP-L8: only the ratio
                  of the well's prediction to the tilt's, since a force is not a displacement); GPT-2: also the part of the
                  prediction carried by the margin coordinate alone
  5 strength      every development reading by strength over the unit, 2^(k/2); the doubling ratios dm(2)/dm(1) and
                  dm(4)/dm(2) from the pilot (a linear response gives 2, a quadratic one 4, a saturated one 1)
  6 MT test       for every arm read on MT: dY = (h_next(arm) - h_next(base)) A on the state entering layer l* + 1; the share
                  of |dh|^2 in the span of A; the mean dY_j / s_j for valid premises and twins; the mean move of the margin
                  coordinate over the centre's offset on it (the share of the gap covered); the common share; the least-
                  squares fit of dm on dY (R^2 with all seven, slope and R^2 on the margin coordinate alone), valid and twins
                  apart; the narrowing fraction per coordinate, pi_j = -cov(dY_j, Y'_j) / cov(Y_j, Y'_j) with Y' = h_next(base)
                  A, calibrated on the development premises' states at l* and l* + 1 (pi = 0 for a uniform shift, 1 for a pull
                  that removes every premise's deviation from the centre)
Usage, from notebooks/conservative_arch/scaleup:
  python3 debug/template_well_decision_analysis.py WORK results/template_matcher
"""
import json
import sys
from pathlib import Path

import numpy as np

WORK, OUT = Path(sys.argv[1]), Path(sys.argv[2])
FORMS = (("MP", "AC"), ("MT", "DA"), ("DS1", "P"), ("DS2", "Q"))
ARMS = {"l8": ("well", "tilt"), "w2": ("kick", "steer")}
MC = 6  # index of the margin coordinate


def mah(X, Ci):
    X = np.atleast_2d(X); return np.sqrt(np.einsum("ni,ij,nj->n", X, Ci, X))


def between_share(x, g):
    cm = {c: x[g == c].mean() for c in np.unique(g)}; xm = np.array([cm[c] for c in g])
    return float(xm.var() / x.var())


def cos_c(a, b, Ci):
    return np.einsum("ni,ij,nj->n", a, Ci, b) / (mah(a, Ci) * mah(b, Ci))


def ols(X, y):
    X1 = np.c_[X, np.ones(len(X))]; c = np.linalg.lstsq(X1, y, rcond=None)[0]; r = y - X1 @ c
    return c[:-1], float(1 - (r ** 2).sum() / ((y - y.mean()) ** 2).sum())


res = {}
for stem in ("l8", "w2"):
    cj = json.loads((WORK / f"cap_{stem}.json").read_text()); cz = np.load(WORK / f"cap_{stem}.npz")
    src = Path(cj["src"]); src = src if src.is_absolute() else WORK.parent / src
    meta = json.loads((src / f"meta_{stem}.json").read_text()); gm = np.array([x["content"] for x in meta]); km = np.array([x["kind"] for x in meta])
    L = cj["layer"]; dv = json.loads((WORK / f"dev_{stem}.json").read_text()); R = res[stem] = dict(layer=L, forms={})
    for v, t in FORMS:
        A, Bt, mu, hbar = (cz[f"{v}_{k}"] for k in ("A", "Bt", "mu", "hbar"))
        hv, ht = cz[f"h_{v}_{L}"].astype(np.float64), cz[f"h_{t}_{L}"].astype(np.float64); m0 = cz[f"m0_{v}"]
        gv, gt = gm[cz[f"rows_{v}"]], gm[cz[f"rows_{t}"]]
        Y, Yt = hv @ A, ht @ A; yb = Y.mean(0); C = np.cov(Y.T); Ci = np.linalg.inv(C); s = np.sqrt(np.diag(C))
        n3 = len(hv) // 3; top = np.argsort(m0)[-n3:]; y = Y[top].mean(0)
        assert np.allclose(mu @ A, y, atol=1e-8 * np.abs(y).max() + 1e-9)
        o = R["forms"][v] = {}
        # 1 geometry
        o["geometry"] = dict(
            centre_offset_sd=((y - yb) / s).tolist(), centre_offset_mahalanobis=float(mah(y - yb, Ci)[0]),
            premise_from_mean_mahalanobis_median=float(np.median(mah(Y - yb, Ci))),
            premise_from_centre_mahalanobis_median=float(np.median(mah(Y - y, Ci))),
            valid_above_centre_on_margin_coordinate=float((Y[:, MC] > y[MC]).mean()),
            twin_mean_offset_from_centre_sd=((Yt.mean(0) - y) / s).tolist(),
            twin_from_centre_mahalanobis_median=float(np.median(mah(Yt - y, Ci))),
            corr_margin_with_margin_coordinate=float(np.corrcoef(m0, Y[:, MC])[0, 1]))
        # 2 clauses
        cnt = {c: (gv[top] == c).sum() for c in np.unique(gv)}; nw = {c: (gv == c).sum() for c in np.unique(gv)}
        o["clauses"] = dict(
            between_share_margin=between_share(m0, gv), between_share_coordinates=[between_share(Y[:, j], gv) for j in range(Y.shape[1])],
            n_clauses=int(len(nw)), top_clauses_touched=int(sum(1 for c in cnt if cnt[c] > 0)),
            top_members_in_clauses_with_half_or_more_in_top=float(sum(cnt[c] for c in cnt if cnt[c] >= nw[c] / 2) / n3))
        # 3 pull field
        def field(H):
            q = (((H - mu) @ Bt) ** 2).sum(1); return np.exp(-.5 * q)[:, None] * ((mu - H) @ Bt @ Bt.T)
        P, Pt = field(hv), field(ht); P0 = field(hbar[None])[0]; dY, dYt, dY0 = P @ A, Pt @ A, P0 @ A
        def common(d): mm = d.mean(0); return float(mah(mm, Ci)[0] ** 2 / (mah(d, Ci) ** 2).mean())
        o["pull"] = dict(
            common_share_valid=common(dY), common_share_twin=common(dYt),
            mean_over_at_mean=float(np.linalg.norm(P.mean(0)) / np.linalg.norm(P0)),
            rms_over_at_mean=float(np.sqrt((mah(dY, Ci) ** 2).mean()) / mah(dY0, Ci)[0]),
            gap_share_on_margin_coordinate=float(((y - yb)[MC] / s[MC]) ** 2 / (((y - yb) / s) ** 2).sum()),
            cos_mean_at_mean=float(P.mean(0) @ P0 / np.linalg.norm(P.mean(0)) / np.linalg.norm(P0)),
            valid_pulled_down_on_margin_coordinate=float((dY[:, MC] < 0).mean()),
            twin_pulled_down_on_margin_coordinate=float((dYt[:, MC] < 0).mean()),
            mean_dY_sd_valid=(dY.mean(0) / s).tolist(), mean_dY_sd_twin=(dYt.mean(0) / s).tolist(), dY_sd_at_mean=(dY0 / s).tolist(),
            cos_dY_with_gap_median=float(np.median(cos_c(dY, y - Y, Ci))), cos_dY_with_gap_at_mean=float(cos_c(dY0[None], (y - yb)[None], Ci)[0]),
            gram_diag_over_mean=(np.diag(A.T @ A) / np.diag(A.T @ A).mean()).tolist(),
            stiffness_ratio_rel=((np.diag(A.T @ A) / np.diag(C)) / (np.diag(A.T @ A) / np.diag(C)).mean()).tolist(),
            share_at_mean_by_coordinate=((dY0 / s) ** 2 / ((dY0 / s) ** 2).sum()).tolist(),
            layer_flow_sd=((cz[f"h_{v}_{L + 1}"].astype(np.float64) @ A - Y).mean(0) / s).tolist())
        if stem == "w2":  # the kick is a displacement at its own block: its narrowing there is exact
            K_ = dY * cj["forms"][v]["kick_unit"]
            o["pull"]["kick_unit_narrowing_exact"] = [float(-np.cov(K_[:, j], Y[:, j])[0, 1] / Y[:, j].var(ddof=1)) for j in range(7)]
            o["pull"]["kick_unit_mean_dY_sd"] = (K_.mean(0) / s).tolist()
        # 4 linear read
        gam, r2 = ols(Y, m0); o["read"] = dict(gamma=gam.tolist(), R2_in_sample=r2)
        pil = np.arange(len(hv))[::5]
        if stem == "w2":
            f = cj["forms"][v]; pk = dY[pil] * f["kick_unit"]; ps = (P0 / np.linalg.norm(P0)) @ A * f["steer_unit"]
            o["read"].update(pred_unit_kick=float((pk @ gam).mean()), pred_unit_steer=float(ps @ gam),
                             pred_unit_kick_margin_coordinate=float((pk[:, MC] * gam[MC]).mean()), pred_unit_steer_margin_coordinate=float(ps[MC] * gam[MC]),
                             meas_unit_kick=dv["arms"]["kick"][v]["pilot"]["0"], meas_unit_steer=dv["arms"]["steer"][v]["pilot"]["0"])
        else:
            o["read"].update(pred_ratio_well_over_tilt=float((dY[pil] @ gam).mean() / (dY0 @ gam)),
                             meas_unit_well=dv["arms"]["well"][v]["pilot"]["0"], meas_unit_tilt=dv["arms"]["tilt"][v]["pilot"]["0"])
        # 5 strength
        o["strength"] = {}
        for arm in ARMS[stem]:
            a = dv["arms"][arm][v]; pl = {int(k): x for k, x in a["pilot"].items()}; fu = {int(k): x for k, x in a["full"].items()}
            rr = lambda k1, k2: float(pl[k2] / pl[k1]) if k1 in pl and k2 in pl else None
            o["strength"][arm] = dict(pilot={f"{2 ** (k / 2):.3g}": x for k, x in sorted(pl.items())},
                                      full={f"{2 ** (k / 2):.3g}": x for k, x in sorted(fu.items())},
                                      ratio_2_over_1=rr(0, 2), ratio_4_over_2=rr(2, 4))
        # 6 MT test
        T = WORK / f"test_{stem}"
        if v != "MT" or not (T / "MT_base.npz").exists(): continue
        base = dict(np.load(T / "MT_base.npz")); val = km[base["rows"]] == v
        h3, h4 = cz[f"h_{v}_{L}"].astype(np.float64) @ A, cz[f"h_{v}_{L + 1}"].astype(np.float64) @ A
        kap = np.array([np.cov(h3[:, j], h4[:, j])[0, 1] / h4[:, j].var(ddof=1) for j in range(7)])  # cov(Y, Y') / var(Y')
        corr34 = [float(np.corrcoef(h3[:, j], h4[:, j])[0, 1]) for j in range(7)]
        Q, _ = np.linalg.qr(A); Yb4 = base["h_next"].astype(np.float64) @ A; o["test"] = dict(dev_corr_Y_next_layer=corr34, arms={})
        for f in sorted(T.glob("MT_*.npz")):
            if f.name == "MT_base.npz": continue
            r = dict(np.load(f)); n = len(r["m"]); assert (r["rows"] == base["rows"][:n]).all()
            dm = r["m"] - base["m"][:n]; dh = r["h_next"].astype(np.float64) - base["h_next"][:n].astype(np.float64); d = dh @ A; vv = val[:n]
            p = dict(n=n, in_span_share=float(((dh @ Q) ** 2).sum() / (dh ** 2).sum()) if (dh ** 2).sum() > 0 else None)
            for nm, sel in (("valid", vv), ("twin", ~vv)):
                if not sel.any(): continue
                dd, mm_ = d[sel], dm[sel]
                q_ = dict(dm=float(mm_.mean()), mean_dY_sd=(dd.mean(0) / s).tolist(), margin_shift_over_gap=float(dd[:, MC].mean() / (y - yb)[MC]),
                          common_share=common(dd) if (dd ** 2).sum() > 0 else None)
                if (dd ** 2).sum() > 1e-20:
                    _, r2all = ols(dd, mm_); sl, r21 = ols(dd[:, [MC]], mm_)
                    pi = [float(-np.cov(dd[:, j], Yb4[:n][sel][:, j])[0, 1] / Yb4[:n][sel][:, j].var(ddof=1) / kap[j]) for j in range(7)]
                    q_.update(R2_dm_on_dY=r2all, slope_dm_on_dY_margin=float(sl[0]), R2_dm_on_dY_margin=r21, narrowing=pi,
                              dm_per_mean_dY_margin_sd=float(mm_.mean() / (dd[:, MC].mean() / s[MC])))
                p[nm] = q_
            o["test"]["arms"][f.stem.split("_", 1)[1]] = p
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "template_well_decision_analysis.json").write_text(json.dumps(res, indent=1))
r3 = lambda x: [round(z, 3) for z in x] if isinstance(x, list) else (round(x, 4) if isinstance(x, float) else x)
for stem, d in res.items():
    print("=" * 20, stem, "layer", d["layer"])
    for v, o in d["forms"].items():
        print("--", v)
        for sec, dd in o.items():
            if sec == "strength":
                for arm, a in dd.items(): print("   strength", arm, {k: r3(x) if not isinstance(x, dict) else {kk: round(z, 3) for kk, z in x.items()} for k, x in a.items()})
            elif sec == "test":
                print("   test corr", r3(dd["dev_corr_Y_next_layer"]))
                for arm, a in dd["arms"].items():
                    print("   test", arm, "n", a["n"], "in span", r3(a["in_span_share"]))
                    for nm in ("valid", "twin"):
                        if nm in a: print("      ", nm, {k: r3(x) for k, x in a[nm].items()})
            else:
                print("  ", sec, {k: r3(x) for k, x in dd.items()})
