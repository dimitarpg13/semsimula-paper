"""Figures for layernorm/The_Plain_Arm_Readings.md (2026-12-10): SR2-NP-L8-LN0 against SR2-NP-L8, best checkpoints.

Read from notebooks/conservative_arch/scaleup/results/<tag>/layernorm/ of both arms, and from their Cell 6b-7 and
6b-13 outputs in the results folders. Writes into figures/layernorm/:
  plain_refinement.png  the penalty ln(PPL_N / PPL_8) in nats against the step count N over the same depth T = 8,
                        for the walk refined as trained (Gate 3, everything re-taken at every step, hold mapping;
                        Cell 6b-7, N = 4 to 32) and for the per-layer flow (context, V_theta's quadratic and the
                        projection held per layer share; FLOW-C, k = 2, 4, 8 substeps per layer, N = 8k), both models
  plain_layers.png      per layer: the share of omega*dt readings past the explicit integrator's limit 2 (Cell 6b-13)
                        and the kick share, the median over tokens of |h(no kick) - h| / |h - h_in| at the trained step
                        (refinement_flow_confirmation.py), both models
  plain_switches.png    the walk refined as trained with one per-step operation held per layer share (walks=lnonce,
                        quadfrozen, xifrozen; N = 12, 16, 24), beside the walk as trained (N = 12, 16, 24) and all three
                        held, the per-layer flow (N = 16, 32, 64): one panel per walk, both models
"""
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4df"
BLUE, ORANGE = "#2a78d6", "#eb6834"
HERE = Path(__file__).resolve().parent
OUT = HERE / "layernorm"
OUT.mkdir(exist_ok=True)
RES = HERE.parents[1] / "notebooks/conservative_arch/scaleup/results"
TAIL = "_L8probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_lr0p0012_noattn"
HEAD = "cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_nophi_xilive_sr2"
LN0 = RES / (HEAD + "_ln0_ro" + TAIL)
NP = RES / (HEAD + TAIL)
ARMS = (("SR2-NP-L8-LN0", LN0, BLUE, "_layernorm_on_layer0"), ("SR2-NP-L8", NP, ORANGE, ""))
# SR2-NP-L8's per-layer flow at k = 2, 4, 8 on Cell 6b-7's batches, best checkpoint (step 31,000):
# companion_notes/depth_ladder/Flow_Retention_Along_Training.md, the row at step 31,000.
NP_FLOW = {16: 0.312, 32: 0.202, 64: 0.200}


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK)


def cell_out(folder, cell, suffix):
    hits = [p for p in folder.glob(f"Cell-{cell}_*output.txt") if ("_layernorm_on_layer0" in p.name) == bool(suffix)]
    assert len(hits) == 1, (folder.name, cell, hits)
    return hits[0].read_text()


def gate3(folder, suffix):
    """Cell 6b-7's Gate 3 rows: N -> val_loss."""
    txt = cell_out(folder, "6b-7", suffix)
    block = txt[txt.index("GATE 3"):txt.index("N_i -> N_j")]
    rows = re.findall(r"^\s+(\d+)\s+[\d.]+\s+8\.000\s+([\d.]+)\s", block, re.M)
    return {int(n): float(v) for n, v in rows}


def over_wall(folder, suffix):
    txt = cell_out(folder, "6b-13", suffix)
    rows = re.findall(r"^\s+([0-7])\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+([\d.]+)%", txt, re.M)
    return [float(v) for _, v in sorted(rows, key=lambda r: int(r[0]))]


def kick(folder, stem):
    d = json.loads((folder / "layernorm" / f"refinement_flow_confirmation_{stem}.json").read_text())["kick_share"]
    return [d[k]["h_share_median"] for k in sorted(d, key=int)]


def refinement():
    flow = json.loads((LN0 / "layernorm" / "refinement_flow_confirmation_sr2-np-l8-ln0-best-flow.json").read_text())
    fl = {int(n): v for n, v in flow["gate3"]["per-layer flow"].items()}
    flows = {"SR2-NP-L8-LN0": {n: fl[n] - fl[8] for n in fl if n != 8}, "SR2-NP-L8": NP_FLOW}
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for name, folder, col, suf in ARMS:
        g = gate3(folder, suf)
        # two segments, below and above the trained count (the penalty is 0 at N = 8, off a log axis)
        for k, ns in enumerate(([n for n in sorted(g) if 4 <= n < 8], [n for n in sorted(g) if n > 8])):
            ax.plot(ns, [g[n] - g[8] for n in ns], "-o", color=col, lw=2, ms=7, mec="white", mew=1.2,
                    label=f"{name}, refined as trained" if k else None)
        f = flows[name]
        ax.plot(sorted(f), [f[n] for n in sorted(f)], "--s", color=col, lw=2, ms=7, mec="white", mew=1.2,
                label=f"{name}, per-layer flow")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([4, 6, 8, 12, 16, 24, 32, 64])
    ax.set_xticklabels(["4", "6", "8", "12", "16", "24", "32", "64"])
    ax.axvline(8, color=MUTED, lw=1, ls=":")
    ax.text(8.2, 2.9, "trained\nN = 8", color=MUTED, fontsize=9, va="top")
    ax.set_xlabel("steps N over the same depth (per-layer flow: N = 8k, k substeps per layer)")
    ax.set_ylabel("penalty ln(PPL_N / PPL_8), nats")
    ax.set_title("Two refinements of the same trained walk")
    style(ax)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    save(fig, "plain_refinement.png")


def layers():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.0))
    x = np.arange(8)
    w = 0.38
    for i, (name, folder, col, suf) in enumerate(ARMS):
        a.bar(x + (i - 0.5) * w, over_wall(folder, suf), w, color=col, edgecolor="white", linewidth=1.5, label=name)
        stem = "sr2-np-l8-ln0-best-g3" if folder == LN0 else "sr2-np-l8-0p5b-best-g3"
        b.bar(x + (i - 0.5) * w, kick(folder, stem), w, color=col, edgecolor="white", linewidth=1.5, label=name)
    a.set_ylabel("readings with omega dt > 2, %")
    a.set_title("Stiffness past the explicit limit, by layer")
    b.set_ylabel("kick share, median over tokens")
    b.set_title("Share of the step the explicit kick carries")
    for ax in (a, b):
        ax.set_xticks(x)
        ax.set_xlabel("layer")
        style(ax)
    a.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, "plain_layers.png")


def switches():
    """Small multiples: one panel per walk, the two models in their colours, the penalty against 8 steps."""
    def pen(d):
        return {int(n): v - d["8"] for n, v in d.items() if n != "8"}
    stems = {LN0: "sr2-np-l8-ln0-best", NP: "sr2-np-l8-0p5b-best"}
    ln0_flow = json.loads((LN0 / "layernorm" / "refinement_flow_confirmation_sr2-np-l8-ln0-best-flow.json").read_text())
    fl = {int(n): v for n, v in ln0_flow["gate3"]["per-layer flow"].items()}
    flows = {LN0: {n: fl[n] - fl[8] for n in fl if n != 8}, NP: NP_FLOW}
    panels = [("as trained", "nothing held (as trained)"), ("LayerNorm once", "the projection held"),
              ("quadratic frozen", "V_theta's quadratic held"), ("context frozen", "the context held"),
              (None, "all three held (per-layer flow)")]
    fig, axes = plt.subplots(1, 5, figsize=(15.5, 3.9), sharey=True)
    for ax, (key, title) in zip(axes, panels):
        for name, folder, col, _ in ARMS:
            if key is None:
                d = flows[folder]
            else:
                f = "g3" if key == "as trained" else "switches"
                g = json.loads((folder / "layernorm" / f"refinement_flow_confirmation_{stems[folder]}-{f}.json").read_text())["gate3"]
                d = pen(g[key])
            ns = sorted(d)
            ax.plot(ns, [d[n] for n in ns], "-o", color=col, lw=2, ms=7, mec="white", mew=1.2, label=name)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ticks = [16, 32, 64] if key is None else [12, 16, 24]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("steps N")
        style(ax)
    axes[0].set_ylabel("penalty ln(PPL_N / PPL_8), nats")
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "plain_switches.png")


if __name__ == "__main__":
    refinement()
    layers()
    switches()
