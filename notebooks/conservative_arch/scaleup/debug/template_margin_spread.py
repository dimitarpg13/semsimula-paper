"""The spread of the valid conclusion's margin over the development premises of test WV, and how much of it is the clause.

Reads the working folder of debug/template_well_steering.py (its prep and dev stages): meta_<stem>.json, the premise
metadata of the extraction, and dev_<stem>.npz, which holds per form the rows of the valid development premises and
their margin m0 = log p(c_T | x) - log p(c̄_T | x) without a push. Writes template_margin_spread.json into OUT.

Per model and form:
  n, mean, sd           of the valid development margins
  top_third_threshold   the margin above which a premise is in the top third
  top_third_gap         the mean margin of the top third minus the mean of all (the gap a well centred on the top third
                        could close at most, if the margin were a linear function of the well's coordinates)
  share_clause          the variance of the clause means (premises weighted equally) over the total variance
  share_within_clause   the mean squared deviation from the clause mean over the total (share_clause + this = 1)
  share_wording         the variance of the wording means over the total (a main effect, not additive with the others)
  m0, content, wording  the per-premise values, for the figures

Usage, from notebooks/conservative_arch/scaleup:
  python3 debug/template_margin_spread.py WORK results/template_matcher
"""
import json
import sys
from pathlib import Path

import numpy as np

FORMS = ("MP", "MT", "DS1", "DS2")


def shares(m, groups):
    mean_of = {g: m[groups == g].mean() for g in np.unique(groups)}
    fitted = np.array([mean_of[g] for g in groups])
    return float(np.var(fitted) / np.var(m)), float(np.mean((m - fitted) ** 2) / np.var(m))


def main():
    work, out = Path(sys.argv[1]), Path(sys.argv[2])
    res = {}
    for stem in ("l8", "w2"):
        meta = json.load(open(work / f"meta_{stem}.json"))
        dev = np.load(work / f"dev_{stem}.npz")
        res[stem] = {}
        for v in FORMS:
            rows, m = dev[f"{v}_rows"], dev[f"{v}_m0"].astype(float)
            content = np.array([meta[i]["content"] for i in rows])
            wording = np.array([meta[i]["wording"] for i in rows])
            assert all(meta[i]["split"] == "dev" for i in rows)
            k = len(m) // 3
            thr = float(np.sort(m)[-k])
            s_clause, s_within = shares(m, content)
            s_wording, _ = shares(m, wording)
            res[stem][v] = dict(
                n=int(len(m)), mean=float(m.mean()), sd=float(m.std()), top_third_threshold=thr,
                top_third_gap=float(np.sort(m)[-k:].mean() - m.mean()), share_clause=s_clause,
                share_within_clause=s_within, share_wording=s_wording, n_clauses=int(len(np.unique(content))),
                n_wordings=int(len(np.unique(wording))), m0=[round(float(x), 5) for x in m],
                content=[int(c) for c in content], wording=[str(w) for w in wording])
            r = res[stem][v]
            print(f"{stem} {v}: n {r['n']}, mean {r['mean']:.2f}, sd {r['sd']:.2f}, top-third gap {r['top_third_gap']:.2f}; "
                  f"variance shares clause {s_clause:.3f}, within clause {s_within:.3f}, wording {s_wording:.3f}")
    (out / "template_margin_spread.json").write_text(json.dumps(res, indent=1))
    print("wrote", out / "template_margin_spread.json")


if __name__ == "__main__":
    main()
