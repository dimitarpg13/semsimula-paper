"""Figure for depth_ladder/Convergence_Orders_With_the_Wells_Live.md (2026-12-12): how fast the per-layer flow of the
four trained two-layer well models converges as the substeps get finer.

Read from notebooks/conservative_arch/scaleup/results/<run folder>/: flow_convergence_order_trained_wells<live|frozen>_f64
.json, written by debug/flow_convergence_order.py (float64, substeps detached; four models with the wells live, the
16-well pair also with the wells frozen). Writes into figures/depth_ladder_orders/:
  convergence_orders.png  left: the successive difference d_k = ||y_k - y_2k|| / ||y_128 - y_1|| of the logits against
                          k, the substeps per layer, on log-log axes, with slopes 1 and 2 for reference; right: the
                          observed order log2(d_k / d_2k), which needs no reference solution.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4df"
BLUE, ORANGE = "#2a78d6", "#eb6834"
HERE = Path(__file__).resolve().parent
OUT = HERE / "depth_ladder_orders"
OUT.mkdir(exist_ok=True)
RES = HERE.parents[1] / "notebooks/conservative_arch/scaleup/results"
HEAD = "cfc_baoab_owt_xi5long_topk16_dt32da16_mh4_aniso_dcvt5x8_vtjoint_cgqk_norc_vplive_xilive_"
TAIL = "_L2probe_ob_untied_wsd_e5c_plgate_rep0.05_fockreg0.005_g0.1_baoab_cfc_lowrank_idt4_lr0p0012_noattn"
# label, folder token, wells, colour, marker, line style, filled
RUNS = (("PMX-K16, second order, wells live", "pm16_pmx16_sr2", "live", BLUE, "o", "-", True),
        ("PM2-PMX16, second order, wells live", "pm2_pmx16_sr2", "live", BLUE, "s", ":", True),
        ("PMX-K16, second order, wells frozen", "pm16_pmx16_sr2", "frozen", BLUE, "o", "--", False),
        ("FO-b-PMX-K16, first order, wells live", "pm16_pmx16_sr2_fob", "live", ORANGE, "o", "-", True),
        ("FO-b-PM2-PMX16, first order, wells live", "pm2_pmx16_sr2_fob", "live", ORANGE, "s", ":", True),
        ("FO-b-PMX-K16, first order, wells frozen", "pm16_pmx16_sr2_fob", "frozen", ORANGE, "o", "--", False))


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)


def main():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.9))
    for label, tok, wells, col, mk, ls, filled in RUNS:
        p = RES / (HEAD + tok + TAIL) / f"flow_convergence_order_trained_wells{wells}_f64.json"
        if not p.exists():
            print("missing", p.name, "for", label)
            continue
        r = json.loads(p.read_text())
        ks = [k for k in r["ks"] if str(k) in r["successive_difference"]]
        d = [r["successive_difference"][str(k)] for k in ks]
        o = [(k, r["order_successive"][str(k)]) for k in ks if r["order_successive"][str(k)] == r["order_successive"][str(k)]]
        kw = dict(color=col, marker=mk, ls=ls, lw=2, ms=6.5, mfc=col if filled else "white", mew=1.6, label=label)
        a1.plot(ks, d, **kw)
        a2.plot([k for k, _ in o], [q for _, q in o], **kw)
    for slope, y0, txt in ((1, 0.5, "slope 1"), (2, 0.5, "slope 2")):
        xs = [4, 64]
        a1.plot(xs, [y0 * (x / 4) ** -slope for x in xs], color=MUTED, lw=1, ls="-.")
        a1.text(64 * 1.08, y0 * 16 ** -slope, txt, color=MUTED, fontsize=9, va="center")
    a1.set_xscale("log", base=2)
    a1.set_yscale("log")
    a1.set_xlabel("substeps per layer, k")
    a1.set_ylabel("successive difference of the logits, d_k")
    a1.set_title("Refining the per-layer flow: change from k to 2k")
    a2.axhline(1, color=MUTED, lw=1, ls="-.")
    a2.axhline(2, color=MUTED, lw=1, ls="-.")
    a2.set_xscale("log", base=2)
    a2.set_xlabel("substeps per layer, k")
    a2.set_ylabel("observed order, log2(d_k / d_2k)")
    a2.set_title("Observed order, no reference solution")
    for a, top in ((a1, 64), (a2, 32)):
        ticks = [2 ** i for i in range(top.bit_length())]
        a.set_xticks(ticks)
        a.set_xticklabels([str(t) for t in ticks])
        style(a)
    a2.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "convergence_orders.png", bbox_inches="tight")
    print("wrote", OUT / "convergence_orders.png")


if __name__ == "__main__":
    main()
