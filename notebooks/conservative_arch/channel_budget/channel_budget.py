"""The resolving budget of a bank of moving-average context channels (exact, CPU, seconds).

A bank of H context channels whose weights depend on the distance alone is a linear map from the states of the
earlier tokens to H summaries, with a weight matrix W of H rows (channels) and one column per source. This module
computes, for any such bank,

  rho[s] = the share of source s's state that the best linear read of the H summaries recovers
         = the s-th diagonal entry of the projector onto the row space of W,

and checks the identity  sum_s rho[s] = rank(W) <= H  two ways: from the formula, and by fitting least-squares
decoders on simulated windows (Gaussian states, and states drawn from a codebook of random token vectors).

  python channel_budget.py            # writes results/budget.json and prints a summary

Used by companion_notes/pair_force_without_content/11_The_Budget_of_a_Moving_Average_Bank.md.
"""

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"

# Decays of the five channels of the models whose channels are moving averages, from the runs' training logs
# (xi_alphas): the common starting values, the two-layer arm at its last logged step (32,450), and the eight-layer arm
# at step 8,400 of 32,500, the last step logged when this was computed.
ALPHAS = {
    "at the start of training": (0.50, 0.75, 0.95, 0.99, 0.995),
    "SR2-NP-NC-XF, two layers, last step": (0.268447, 0.623865, 0.843955, 0.957876, 0.995438),
    "SR2-NP-NC-XF-L8, step 8,400": (0.369657, 0.691549, 0.895639, 0.981168, 0.999331),
}
BANKS = {name: [-1.0 / math.log(a) for a in alphas] for name, alphas in ALPHAS.items()}
WINDOW = 512


def bank_weights(decay_lengths, n_sources, include_self=True):
    """Weights of the last token's row. Rows: channels. Columns: distance 0 .. n_sources - 1 (0 = the token itself).

    w_j(k) = alpha_j^k / Z_j, alpha_j = exp(-1 / decay length), each row normalised over the sources of the window:
    the softmax of the distance term, as MultiChannelXi builds it. With include_self=False the token's own column is
    dropped AFTER normalising: the bank as it acts on the earlier tokens, given that the reader also holds the token.
    """
    k = np.arange(n_sources, dtype=np.float64)
    W = np.stack([np.exp(-k / t) for t in decay_lengths])
    W = W / W.sum(axis=1, keepdims=True)
    return W if include_self else W[:, 1:]


def budget(W):
    """rho[s] = diag of W^T (W W^T)^+ W, through a thin QR of W^T (stable for nearly dependent rows)."""
    Q, R = np.linalg.qr(W.T)
    keep = np.abs(np.diag(R)) > 1e-12 * np.abs(np.diag(R)).max()
    return (Q[:, keep] ** 2).sum(axis=1)


def least_squares_check(W, d=24, n_fit=4000, n_test=4000, seed=0, codebook=None):
    """Fit, for every source s, the best linear map from the H summaries to the source's state, on simulated windows.

    Returns the held-out share of variance recovered per source. States are standard Gaussian vectors of width d, or,
    with codebook=M, rows drawn at random from a table of M random unit vectors (a stand-in for token embeddings).
    """
    rng = np.random.default_rng(seed)
    H, N = W.shape

    def windows(m):
        if codebook is None:
            return rng.standard_normal((m, N, d))
        return table[rng.integers(0, codebook, size=(m, N))]

    if codebook is not None:
        table = rng.standard_normal((codebook, d))
        table /= np.linalg.norm(table, axis=1, keepdims=True)
        table -= table.mean(axis=0)                       # zero-mean, so no source is predictable from a constant
    Xf, Xt = windows(n_fit), windows(n_test)
    Sf = np.einsum("hn,mnd->mhd", W, Xf)                  # summaries: (windows, H, d)
    St = np.einsum("hn,mnd->mhd", W, Xt)
    # The best linear read of source s is the same for every coordinate: x_s[c] ~ sum_h a[s, h] * summary[h, c].
    A = np.einsum("mhd,mgd->hg", Sf, Sf)                  # (H, H)
    B = np.einsum("mhd,mnd->hn", Sf, Xf)                  # (H, N)
    coef = np.linalg.lstsq(A, B, rcond=None)[0]           # (H, N)
    pred = np.einsum("mhd,hn->mnd", St, coef)
    return 1.0 - ((pred - Xt) ** 2).sum(axis=(0, 2)) / (Xt ** 2).sum(axis=(0, 2))


def main():
    OUT.mkdir(exist_ok=True)
    res = {"window": WINDOW, "banks": {}}
    for name, taus in BANKS.items():
        W = bank_weights(taus, WINDOW, include_self=False)        # the 511 earlier tokens
        rho = budget(W)
        mass = W.sum(axis=0)                                      # total weight of a source over the channels
        cum = np.cumsum(rho)
        res["banks"][name] = {
            "decay_lengths": [float(t) for t in taus],
            "rho": rho.tolist(),
            "total": float(rho.sum()),
            "share_within": {str(k): float(cum[k - 1]) for k in (1, 2, 4, 8, 16, 32, 64, 128, 256, 511)},
            "sources_above_half": int((rho > 0.5).sum()),
            "sources_above_tenth": int((rho > 0.1).sum()),
            "median_rho": float(np.median(rho)),
            "share_of_sources_with_mass_below_2H_over_N": float((mass <= 2 * len(taus) / W.shape[1]).mean()),
            "largest_mass_beyond_16": float(mass[16:].max()),
        }
        print(f"{name}: decay lengths {np.round(taus, 1)}")
        print(f"  total budget {rho.sum():.6f} of {W.shape[1]} sources")
        print("  rho at distances 1..8: " + " ".join(f"{x:.3f}" for x in rho[:8]))
        print("  budget inside distance 2, 8, 32, 128: " + ", ".join(f"{cum[k - 1]:.2f}" for k in (2, 8, 32, 128)))
        print(f"  sources with rho > 0.5: {(rho > 0.5).sum()}, > 0.1: {(rho > 0.1).sum()}; median rho {np.median(rho):.4f}")

    # The identity against fitted linear decoders, on a short window so that the fit is tight.
    taus = BANKS["at the start of training"]
    W = bank_weights(taus, 65, include_self=False)                # 64 earlier tokens
    rho = budget(W)
    g = least_squares_check(W, seed=0)
    c = least_squares_check(W, seed=1, codebook=4096)
    res["check"] = {"n_sources": 64, "rho": rho.tolist(), "fitted_gaussian": g.tolist(), "fitted_codebook": c.tolist(),
                    "sum_rho": float(rho.sum()), "sum_fitted_gaussian": float(g.sum()), "sum_fitted_codebook": float(c.sum()),
                    "max_abs_diff_gaussian": float(np.abs(g - rho).max()), "max_abs_diff_codebook": float(np.abs(c - rho).max())}
    print(f"check on 64 sources: sum rho {rho.sum():.4f}; fitted decoders sum to {g.sum():.4f} (Gaussian states) "
          f"and {c.sum():.4f} (codebook states); largest difference per source {np.abs(g - rho).max():.4f}, {np.abs(c - rho).max():.4f}")

    # A reader that is told where the wanted source is, on short windows: the mean share it recovers over n equally
    # likely sources, fitted by least squares, against the bound min(5, n) / n. Starting decays.
    res["told_the_position"] = {}
    for n in (2, 4, 8, 16, 32, 64, 128):
        Wn = bank_weights(taus, n + 1, include_self=False)
        fit = least_squares_check(Wn, seed=10 + n)
        res["told_the_position"][str(n)] = {"fitted_mean_share": float(fit.mean()), "bound": min(len(taus), n) / n}
        print(f"reader told the position, {n} sources: fitted mean share {fit.mean():.4f}, bound {min(len(taus), n) / n:.4f}")
    (OUT / "budget.json").write_text(json.dumps(res, indent=1) + "\n")
    print("wrote", OUT / "budget.json")


if __name__ == "__main__":
    main()
