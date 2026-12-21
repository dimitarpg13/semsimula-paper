"""Figures for depth_ladder/The_Per_Layer_Flow_Test.md (FLOW-C) and depth_ladder/The_Per_Layer_Flow_Test_on_Fresh_Batches.md
(FLOW-R), 2026-12-02.

Reads every refinement_flow_confirmation_*.json under notebooks/ (debug/refinement_flow_confirmation.py: FLOW-C on Cell
6b-7's batches when the file has no seed, FLOW-R with seed=20261009). For a model with exact wells a run with the wells
live replaces the frozen run of the same batch set (FLOW-C note, section 3.7). Writes into figures/per_layer_flow_test/:
  plf_walks.png       one layer's share under the trained step, the as-trained walk and the per-layer flow at k = 4: where
                      the context and quadratic are computed, where the kicks fall, where LayerNorm acts; right, the depth
                      time each layer receives under the 'hold' policy at N = 1.5L against N = 2L (L = 8)
  plf_flowc.png       the FLOW-C readings: penalty against substeps per layer, per-layer flow and as-trained walk
  plf_flowr_gaps.png  every FLOW-R reading: the gap at eight substeps per layer, filled when the convergence criterion holds
  plf_cauchy.png      the order-2 geometry of the convergence criterion: penalty against 1/k^2, and |P8 - P6| against |P6 - P4|
  plf_fine.png        the two-layer models with exact wells, wells live, from 4 to 16 substeps per layer: the penalty, and
                      the change between successive step counts against the criterion's tolerances
"""
import glob
import json
import re
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
GREEN, BLUE, RED, PURPLE, GREY, ORANGE = "#22C55E", "#3B82F6", "#EF4444", "#8B5CF6", "#9CA3AF", "#F59E0B"
INK, MUTED, GRID = "#1F2937", "#6B7280", "#E5E7EB"
HERE = Path(__file__).resolve().parent
OUT = HERE / "per_layer_flow_test"; OUT.mkdir(exist_ok=True)
NB = HERE.parents[1] / "notebooks"


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white"); plt.close(fig); print("wrote", name)


def style(ax, grid=True):
    if grid:
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)


def label(stem, folder):
    """The experiment index's name for the arm behind one output."""
    pm = next((t for t in ("pm64", "pm16", "pm2") if f"_{t}_" in folder), None)
    names = {"sr2": "SR2", "f31": "F3.1", "pm1": "PM1", "fob": "FO-b-OWT", "gzh": "D2", "sr3": "SR3-crit",
             "sr2-ts": "SO-TS", "fo-ts": "FO-TS", "fob-pmx-np": "FO-b-PMX-K16-NP", "sr2-np-l8": "SR2-NP-L8",
             "l8-pmx-k16-np": "L8-PMX-K16-NP", "so-code": "SO-CODE", "l4-code": "L4-CODE", "l8-code": "L8-CODE",
             "k2-l8-code": "K2-L8-CODE", "k2-l8-r6-code": "K2-L8-R6-CODE", "k2-l8-r6-vs-code": "K2-L8-R6-VS-CODE",
             "sr4a-code": "SR4a-CODE", "pm2-code": "PM2-CODE", "fob-pm2-code": "FO-b-PM2-CODE",
             "f31mix": "F3.1-mix", "fob-pm2-code-mix": "FO-b-PM2-CODE-mix", "fob-pm2-code-np": "FO-b-PM2-CODE-NP",
             "vf0": "VF0", "sr2mix": "SR2-mix"}
    if stem == "pmx":
        return {"pm64": "PMX", "pm16": "PMX-K16", "pm2": "PM2-PMX16"}[pm]
    if stem == "fob-pmx":
        return {"pm64": "FO-b-PMX", "pm16": "FO-b-PMX-K16", "pm2": "FO-b-PM2-PMX16"}[pm]
    m = re.match(r"sr2-2b(?:-step(\d+))?$", stem)
    if m:
        return "SR2-2B" if m.group(1) is None else f"SR2-2B step {int(m.group(1)):,}"
    return names.get(stem, stem)


def load():
    rows = []
    for f in sorted(glob.glob(str(NB / "**/refinement_flow_confirmation_*.json"), recursive=True)):
        f = Path(f)
        stem = f.stem[len("refinement_flow_confirmation_"):]
        seed = re.search(r"_seed(\d+)", stem)
        stem = re.sub(r"_seed\d+.*$", "", stem)
        folder = f.parent.name if "/results/" in str(f) else str(f)
        fine = stem.endswith("-wellslive-fine")
        stem = re.sub(r"-wellslive(-fine)?$", "", stem)
        if "-topkfrozen" in stem:       # the FS test's switch variants (mixture note section 7.3): not models of their own
            continue
        d = json.load(open(f))
        # the exactly integrated wells (a pmx16 tag): the outputs before 2026-12-02 froze them and record no options
        wells = d.get("options", {}).get("wells", "frozen") if "_pmx16_" in folder or stem == "pm1" else None
        g3 = d.get("gate3", {})
        flow, trained = g3.get("per-layer flow", {}), g3.get("as trained", {})
        if not flow:
            continue
        out = f.with_name(f.stem + "_output.txt")
        head = open(out).read(400) if out.exists() else ""
        m = re.search(r"\(L = (\d+), dt", head)
        L = int(m.group(1)) if m else 2                     # the early outputs (L = 2) do not print L
        base = flow[str(L)]
        pen = {int(n) / L: v - base for n, v in flow.items() if int(n) != L}
        if not fine and not all(k in pen for k in (4, 6, 8)):    # partial readings (factors=1,2,4: flow retention, the LN0 arm), read in their own notes
            continue
        tpen = {int(n) / L: v - trained[str(L)] for n, v in trained.items() if int(n) != L} if trained else {}
        corpus = "code" if folder.startswith("code_") or "_code_" in folder else ("TinyStories" if folder.startswith(("ts_", "cfc_baoab_ts_")) else "OpenWebText")
        if folder.startswith("cfc_baoab_code"):
            corpus = "code"
        kick = [v["h_share_median"] for _, v in sorted(d.get("kick_share", {}).items(), key=lambda x: int(x[0]))]
        # PM1's registered reading (C5) stays; its reading with the occupation live is a row of its own beside it
        rows.append(dict(label=label(stem, folder) + (", occupation live" if stem == "pm1" and wells == "live" else ""), test="FLOW-R" if seed else "FLOW-C", L=L, corpus=corpus, pen=pen,
                         tpen=tpen, ppl=float(np.exp(base)), kick=kick, wells=wells, fine=fine,
                         file=str(f.relative_to(NB.parent))))
    # the finer refinements of the two-layer models with exact wells (factors=1,8,12,16: 8, 12 and 16 substeps per
    # layer, FLOW-R note section 6.1) extend the live reading of the same model and batch set below
    fine = [r for r in rows if r["fine"]]
    rows = [r for r in rows if not r["fine"]]
    # for the exact wells the per-layer flow takes them live (FLOW-C note, section 3.7): a live reading replaces the
    # frozen one of the same model and batch set; the as-trained walk does not depend on it and is kept from the
    # frozen run when the live run did not walk it
    live = {(r["label"], r["test"]): r for r in rows if r["wells"] == "live"}
    for r in rows:
        lr = live.get((r["label"], r["test"]))
        if r["wells"] == "frozen" and lr is not None and not lr["tpen"]:
            lr["tpen"] = r["tpen"]
    for r in fine:
        lr = live[(r["label"], r["test"])]
        assert abs(r["pen"][8] - lr["pen"][8]) < 1e-4, r["file"]     # the shared step count reproduces the live run
        lr["pen"].update({k: v for k, v in r["pen"].items() if k > 8}); lr["fine"] = True
    return [r for r in rows if not (r["wells"] == "frozen" and (r["label"], r["test"]) in live)]


def converged(p):
    return abs(p[8] - p[6]) <= 0.01 and abs(p[6] - p[4]) <= 0.02


def converged_fine(p):
    """The same tolerances one refinement further: 8, 12 and 16 substeps per layer in place of 4, 6 and 8."""
    return abs(p[16] - p[12]) <= 0.01 and abs(p[12] - p[8]) <= 0.02


ROWS = load()
for r in ROWS:
    print(f"{r['test']} {r['label']:22s} L={r['L']} {r['corpus']:11s} gap8={r['pen'][8]:.3f} conv={converged(r['pen'])}")
for r in ROWS:
    if r["fine"]:
        p = r["pen"]
        print(f"fine {r['label']:18s} " + " ".join(f"k={k:g}:{p[k]:.4f}" for k in (4, 6, 8, 12, 16)) +
              f"  d(8,12)={p[12] - p[8]:+.4f} d(12,16)={p[16] - p[12]:+.4f} conv_fine={converged_fine(p)}")

# ---- the walks within one layer, and the hold policy's depth time ----
fig, axs = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.18})
ax = axs[0]
rows = [("the trained step (N = L)", 1, "trained"), ("as-trained walk, N = 4L", 4, "walk"), ("per-layer flow, k = 4", 4, "flow")]
for y, (name, k, kind) in zip((2, 1, 0), rows):
    ax.plot([0, 1], [y, y], color=GREY, lw=2, zorder=1)
    for j in range(k + 1):
        ax.plot([j / k] * 2, [y - 0.08, y + 0.08], color=GREY, lw=1, zorder=1)
    for j in range(k):
        a = j / k
        if kind != "flow" or j == 0:                    # context and quadratic computed at this substep
            ax.plot(a + 0.012, y + 0.2, marker="v", color=PURPLE, ms=9, zorder=3)
        ax.plot(a + 0.5 / k, y, "o", color=ORANGE, ms=8, mec="white", mew=1.5, zorder=3)   # the kick, mid-substep
        if kind == "walk" or (j == k - 1):              # LayerNorm projection at the end of this substep
            ax.plot([a + 1 / k] * 2, [y - 0.22, y + 0.22], color=BLUE, lw=3, zorder=2)
    ax.text(-0.03, y, name, ha="right", va="center", fontsize=10.5, color=INK)
ax.plot([], [], "v", color=PURPLE, ms=9, label="context and quadratic computed")
ax.plot([], [], "o", color=ORANGE, ms=8, label="kick at the live force")
ax.plot([], [], color=BLUE, lw=3, label="LayerNorm projection")
ax.set_xlim(-0.02, 1.04); ax.set_ylim(-0.6, 2.6); ax.set_yticks([]); ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
ax.set_xticklabels(["layer start", "", "", "", "layer end"]); style(ax, grid=False); ax.spines["left"].set_visible(False)
ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
ax.set_title("One layer's share of depth time, three ways")
ax = axs[1]
L = 8
for j, (n, c) in enumerate(((12, ORANGE), (16, BLUE))):
    li = [min(i * L // n, L - 1) for i in range(n)]
    time = np.array([li.count(l) for l in range(L)]) * L / n     # depth time per layer, the trained being 1
    ax.bar(np.arange(L) + (j - 0.5) * 0.38, time, width=0.36, color=c, label=f"N = {n} ({n / L:g} steps per layer)", zorder=3)
ax.axhline(1, color=INK, lw=1, ls=(0, (4, 3))); ax.text(7.6, 1.03, "trained", ha="right", va="bottom", fontsize=9, color=INK)
ax.set_xticks(range(L)); ax.set_xlabel("layer"); ax.set_ylabel("depth time the layer receives (trained = 1)")
ax.set_title("The hold policy at L = 8: N = 1.5L reshares time"); style(ax); ax.legend(frameon=False, fontsize=9, loc="upper right")
ax.set_ylim(0, 1.75)
save(fig, "plf_walks.png")

# ---- FLOW-C readings ----
col = {"SR2": BLUE, "F3.1": GREY, "PM1": RED, "SR2-NP-L8": GREEN, "L8-PMX-K16-NP": PURPLE}
C = [r for r in ROWS if r["test"] == "FLOW-C" and r["label"] not in ("F3.1-mix", "SR2-mix")]   # the mixture arms' FLOW-C readings are in their own note
fig, axs = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"wspace": 0.25})
for r in C:
    c = col.get(r["label"], ORANGE)
    ks = sorted(k for k in r["pen"] if k >= 2)
    for ax in axs:
        ax.plot(ks, [r["pen"][k] for k in ks], color=c, lw=2, marker="o", ms=7, mec="white", mew=1.5, zorder=3,
                label=f"{r['label']} (L = {r['L']})")
        if 1.5 in r["pen"]:
            ax.plot([1.5], [r["pen"][1.5]], "o", color="white", mec=c, mew=2, ms=7, zorder=4)
        if r["tpen"] and len(r["tpen"]) > 2:
            tk = sorted(k for k in r["tpen"] if k >= 2)
            ax.plot(tk, [r["tpen"][k] for k in tk], color=c, lw=1.2, ls=(0, (4, 3)), zorder=2)
axs[0].set_yscale("log"); axs[0].set_title("Penalty against substeps per layer (log)")
axs[1].set_ylim(0, 1.0); axs[1].set_title("The same, linear, below 1 nat")
for ax in axs:
    ax.set_xscale("log", base=2); ax.set_xticks([1.5, 2, 3, 4, 6, 8]); ax.set_xticklabels(["1.5", "2", "3", "4", "6", "8"])
    ax.set_xlabel("steps per trained layer, k = N / L"); ax.set_ylabel("penalty against the trained model, nats"); style(ax)
axs[0].plot([], [], color=MUTED, lw=1.2, ls=(0, (4, 3)), label="as-trained walk (dashed)")
axs[0].plot([], [], "o", color="white", mec=MUTED, mew=2, label="k = 1.5: time reshared, not refined")
fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4)
save(fig, "plf_flowc.png")

# ---- FLOW-R gaps ----
R = [r for r in ROWS if r["test"] == "FLOW-R" and not r["label"].startswith("SR2-2B step")]
order = {"OpenWebText": 0, "TinyStories": 1, "code": 2}
R.sort(key=lambda r: (order[r["corpus"]], r["pen"][8]))
ccol = {"OpenWebText": BLUE, "TinyStories": GREEN, "code": ORANGE}
fig, ax = plt.subplots(figsize=(9.5, 0.36 * len(R) + 1.4))
for i, r in enumerate(R):
    c = ccol[r["corpus"]]; ok = converged(r["pen"])
    ax.plot([0, r["pen"][8]], [i, i], color=GRID, lw=1, zorder=1)
    ax.plot(r["pen"][8], i, "o", ms=8, color=c if ok else "white", mec=c, mew=2, zorder=3)
    ax.text(r["pen"][8] + 0.03, i, f"{r['pen'][8]:.3f}", va="center", fontsize=8.5, color=INK)
ax.set_yticks(range(len(R))); ax.set_yticklabels([f"{r['label']} (L = {r['L']})" for r in R], fontsize=9)
ax.invert_yaxis(); ax.set_xlabel("gap of the per-layer flow at eight substeps per layer, nats"); style(ax)
for corpus, c in ccol.items():
    ax.plot([], [], "o", color=c, ms=8, label=corpus)
ax.plot([], [], "o", color="white", mec=MUTED, mew=2, ms=8, label="convergence criterion missed")
ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_xlim(0, max(r["pen"][8] for r in R) * 1.15)
ax.set_title("FLOW-R: every arm measured on the fresh batches")
save(fig, "plf_flowr_gaps.png")

# ---- the order-2 geometry of the criterion ----
fig, axs = plt.subplots(1, 2, figsize=(14, 5.0), gridspec_kw={"wspace": 0.28})
ax = axs[0]
pick = ["SR2", "SR2-2B", "L8-CODE", "K2-L8-R6-VS-CODE", "SO-TS", "PMX-K16", "FO-b-PMX-K16-NP"]
pc = [BLUE, RED, ORANGE, GREEN, PURPLE, GREY, INK]
for name, c in zip(pick, pc):
    r = next((r for r in ROWS if r["test"] == "FLOW-R" and r["label"] == name), None)
    if r is None:
        continue
    ks = [2, 3, 4, 6, 8]
    x = [1 / k ** 2 for k in ks]; y = [r["pen"][k] for k in ks]
    ax.plot(x, y, color=c, lw=1.8, marker="o", ms=7, mec="white", mew=1.5, label=f"{name} (L = {r['L']})", zorder=3)
ax.set_xlabel(r"$1/k^{2}$  (k = 8, 6, 4, 3, 2 from the left)"); ax.set_ylabel("penalty of the per-layer flow, nats")
ax.set_title(r"Penalty against $1/k^{2}$: a dip at k = 3, flat from k = 4 where it converges"); style(ax); ax.legend(frameon=False, fontsize=8.5, loc="upper right")
ax.set_xlim(0, 0.27)
ax = axs[1]
pts = [(abs(r["pen"][6] - r["pen"][4]), abs(r["pen"][8] - r["pen"][6]), r) for r in ROWS
       if all(k in r["pen"] for k in (4, 6, 8)) and not r["label"].startswith("SR2-2B step")]
for a, b, r in pts:
    c = ccol[r["corpus"]]
    ax.plot(max(a, 1e-5), max(b, 1e-5), "o" if r["test"] == "FLOW-R" else "s", ms=7, color=c, mec="white", mew=1, zorder=3)
xs = np.logspace(-5, 0.3, 50)
ax.plot(xs, xs * (1 / 36 - 1 / 64) / (1 / 16 - 1 / 36), color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
ax.text(0.5, 0.5 * 0.35 * 1.25, "order 2: ratio 0.35", fontsize=9, color=MUTED, ha="right", rotation=33)
ax.add_patch(plt.Rectangle((1e-5, 1e-5), 0.02 - 1e-5, 0.01 - 1e-5, color=GREEN, alpha=0.12, zorder=0))
ax.text(1.2e-5, 0.006, "criterion holds", fontsize=9, color=INK)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-5, 2); ax.set_ylim(1e-5, 2)
ax.set_xlabel(r"$\vert P_6 - P_4 \vert$, nats"); ax.set_ylabel(r"$\vert P_8 - P_6 \vert$, nats")
ax.set_title("The two differences the criterion bounds"); style(ax)
for corpus, c in ccol.items():
    ax.plot([], [], "o", color=c, ms=7, label=corpus)
ax.plot([], [], "s", color=MUTED, ms=7, label="FLOW-C (squares)")
ax.legend(frameon=False, fontsize=8.5, loc="lower right")
save(fig, "plf_cauchy.png")

# ---- the two-layer models with exact wells at finer substeps ----
KS = (4, 6, 8, 12, 16)
PAIRS = list(zip(KS[:-1], KS[1:]))
groups = [("Second order", [("PMX-K16", BLUE), ("PMX", PURPLE), ("PM2-PMX16", RED), ("PM2-CODE", ORANGE)]),
          ("First order", [("FO-b-PMX-K16", BLUE), ("FO-b-PMX", PURPLE), ("FO-b-PM2-PMX16", RED), ("FO-b-PM2-CODE", ORANGE),
                           ("FO-b-PMX-K16-NP", GREEN)])]
fig, axs = plt.subplots(2, 2, figsize=(14, 9.8), gridspec_kw={"wspace": 0.22, "hspace": 0.55})
for j, (title, members) in enumerate(groups):
    ends = []
    for name, c in members:
        r = next(r for r in ROWS if r["test"] == "FLOW-R" and r["label"] == name and r["fine"])
        p = r["pen"]
        ax = axs[0, j]
        ax.plot(KS, [p[k] for k in KS], color=c, lw=2, marker="o", ms=7, mec="white", mew=1.5, zorder=3, label=name)
        ends.append([p[16], f"{name}  {p[16]:.3f}"])
        ax = axs[1, j]
        d = [max(abs(p[b] - p[a]), 1e-4) for a, b in PAIRS]
        ax.plot(range(len(PAIRS)), d, color=c, lw=2, marker="o", ms=7, mec="white", mew=1.5, zorder=3, label=name)
    ax = axs[0, j]
    lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.1 * (hi - lo)); gap = 0.045 * (hi - lo)   # headroom; end labels this far apart
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    for y, text in ends:
        ax.text(17.2, y, text, va="center", fontsize=9, color=INK)
    ax.axvspan(4, 8, color=GRID, alpha=0.6, zorder=0)
    ax.text(5.66, 0.97, "the criterion reads 4, 6, 8", ha="center", va="top", fontsize=9, color=MUTED, transform=ax.get_xaxis_transform())
    ax.set_xscale("log", base=2); ax.set_xlim(3.6, 34); ax.set_xticks(KS); ax.set_xticklabels([str(k) for k in KS])
    ax.set_xlabel("substeps per layer, k"); ax.set_ylabel("penalty against the trained model, nats")
    ax.set_title(f"{title}: penalty of the per-layer flow, wells live"); style(ax)
    ax = axs[1, j]
    ax.axhspan(1e-4, 0.01, color=GREEN, alpha=0.10, zorder=0)
    ax.axhline(0.02, color=MUTED, lw=1, ls=(0, (4, 3))); ax.axhline(0.01, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(3.15, 0.021, "0.02", fontsize=8.5, color=MUTED, va="bottom", ha="right")
    ax.text(3.15, 0.0105, "0.01", fontsize=8.5, color=MUTED, va="bottom", ha="right")
    ax.set_yscale("log"); ax.set_ylim(8e-5, 0.3); ax.set_xlim(-0.2, 3.2)
    ax.set_xticks(range(len(PAIRS))); ax.set_xticklabels([f"{a} to {b}" for a, b in PAIRS])
    ax.set_xlabel("change between successive step counts, substeps per layer")
    ax.set_ylabel("absolute change of the penalty, nats (floor 1e-4)")
    ax.set_title(f"{title}: how much each refinement still moves it"); style(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
save(fig, "plf_fine.png")
