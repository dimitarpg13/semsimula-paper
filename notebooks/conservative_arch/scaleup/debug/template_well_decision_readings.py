"""Descriptive readings of test WV-b beyond its scoring (written 2026-12-26, after the score; nothing here is called).

Reads the working folder WORK of debug/template_well_decision.py after its test stage, test_<stem>/ (one file per reading: the
rows read, the margin m per premise, the state entering layer l* + 1 at t*, and the perplexity windows' mean nll) and
test_<stem>/nll0.npy (the windows without a push), and the metadata of the extraction named in cap_<stem>.json. Writes
template_well_decision_readings.json into OUT.

Per model, form and reading on the test premises:
  base_valid, base_twin    the mean margin without a push, valid premises and twins, read on the valid conclusion
  dm_valid, dm_twin        the mean change of the margin (as in the score, here premises weighted equally)
  twin_gains_more          the share of the 60 test clauses whose mean twin change exceeds their mean valid change
  slope_dm_on_base         the least-squares slope of the valid premises' change on their margin without a push
  cost, cost_interval      exp(mean nll with push) / exp(mean nll without) - 1 on the 64 windows, and its 95% interval
                           from 4,000 resamples of the windows (seed 37, as in the score)
  shift_next_rel           the median length of the change of the state entering layer l* + 1 at t*, over the median length
                           of that state without a push (valid premises and twins together)
Usage, from notebooks/conservative_arch/scaleup:
  python3 debug/template_well_decision_readings.py WORK results/template_matcher
"""
import json
import sys
from pathlib import Path

import numpy as np

WORK, OUT = Path(sys.argv[1]), Path(sys.argv[2])
NB = 4000
res = {}
for stem in ("l8", "w2"):
    cap = json.loads((WORK / f"cap_{stem}.json").read_text())
    meta = json.loads((WORK.parent / cap["src"] / f"meta_{stem}.json").read_text()) if not Path(cap["src"]).is_absolute() \
        else json.loads((Path(cap["src"]) / f"meta_{stem}.json").read_text())
    kind = np.array([x["kind"] for x in meta]); g = np.array([x["content"] for x in meta])
    T = WORK / f"test_{stem}"; nll0 = np.load(T / "nll0.npy")
    W_ = np.random.default_rng(37).integers(len(nll0), size=(NB, len(nll0)))
    res[stem] = {"layer": cap["layer"]}
    for f in sorted(T.glob("*_base.npz")):
        v = f.name.split("_")[0]; base = dict(np.load(f)); val = kind[base["rows"]] == v; gr = g[base["rows"]]
        cont = np.unique(gr); o = res[stem][v] = dict(base_valid=float(base["m"][val].mean()), base_twin=float(base["m"][~val].mean()),
                                                      n_valid=int(val.sum()), n_twin=int((~val).sum()), readings={})
        hn0 = np.median(np.linalg.norm(base["h_next"], axis=1))
        for r_ in sorted(T.glob(f"{v}_*.npz")):
            if r_.name.endswith("_base.npz"): continue
            r = dict(np.load(r_)); n = len(r["m"]); dm = r["m"] - base["m"][:n]; vv = val[:n]; gg = gr[:n]
            p = dict(dm_valid=float(dm[vv].mean()), shift_next_rel=float(np.median(np.linalg.norm(r["h_next"] - base["h_next"][:n], axis=1)) / hn0))
            A = np.vstack([base["m"][:n][vv], np.ones(vv.sum())]).T; p["slope_dm_on_base"] = float(np.linalg.lstsq(A, dm[vv], rcond=None)[0][0])
            if (~vv).any():
                cv = np.array([dm[vv & (gg == c)].mean() for c in cont]); ct = np.array([dm[~vv & (gg == c)].mean() for c in cont])
                p.update(dm_twin=float(dm[~vv].mean()), twin_gains_more=float((ct > cv).mean()))
            if len(r["nll"]):
                b = np.exp(r["nll"][W_].mean(1) - nll0[W_].mean(1)) - 1
                p.update(cost=float(np.exp(r["nll"].mean() - nll0.mean()) - 1), cost_interval=[float(q) for q in np.percentile(b, [2.5, 97.5])])
            o["readings"][r_.stem.split("_", 1)[1]] = p
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "template_well_decision_readings.json").write_text(json.dumps(res, indent=1))
for stem, d in res.items():
    for v, o in d.items():
        if v == "layer": continue
        print(stem, v, f"base valid {o['base_valid']:+.3f} twin {o['base_twin']:+.3f} (n {o['n_valid']}, {o['n_twin']})")
        for nm, p in o["readings"].items():
            print("  ", nm, {k: (round(x, 5) if isinstance(x, float) else [round(y, 5) for y in x]) for k, x in p.items()})
