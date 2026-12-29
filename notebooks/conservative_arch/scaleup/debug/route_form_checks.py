"""Checks of the forms of the routes between tokens: the exchange field, the pair potential's gate, and
one softmax attention head.

Four questions; A to C are answered on the code classes the models use.

A. The exchange field, in the token's own state (random maps, no checkpoint).
   The field's force on token t is  f_t = (1/sqrt(d_v)) sum_c U_c^T W_v,c sum_{s<t} a_c(t,s) h_s,
   with routing weights a_c(t,s) computed from the token's own state h_t and the sources.
   * routing HELD: the force does not depend on h_t, so its Jacobian in h_t is zero
     (a flat push, the gradient of a function linear in h_t);
   * routing RECOMPUTED from h_t, as the forward pass computes it: the Jacobian in h_t is
       J = (1/sqrt(d_v d_k)) sum_c U_c^T W_v,c Sigma_c W_k,c^T W_q,c         (plain dot-product routing)
     with Sigma_c = sum_s a_c(t,s) (h_s - hbar_c)(h_s - hbar_c)^T the routing-weighted covariance of
     the sources. The check compares autograd with this formula, reports the share of the Jacobian that
     is antisymmetric, |(J - J^T)/2|_F / |J|_F (0 for a gradient), and repeats it with the readout and
     value maps tied to the query and key maps (U = W_q, W_v = W_k), where J is symmetric;
   * the write of causal attention with its weights held: the self term a(t,t) W_O W_V h_t leaves the
     Jacobian a(t,t) W_O W_V, which is not symmetric.

B. The same reading on a trained model (G3', best checkpoint), on the states the field is evaluated at
   in each layer, for one validation sequence. Skipped when the checkpoint folder is not under ~/Downloads.

C. The pair potential's gate. For the kinds 'structural' and 'structural_competitive', the gathered
   evaluation used with top-k routing (forward_gathered) against the dense evaluation (forward) read at
   the same pairs. For 'structural' the two agree. For 'structural_competitive' they differ: the dense
   form normalises the type gate over the causal sources (a row softmax), the gathered form evaluates
   the plain Gaussian gate.

D. One softmax attention head on a fixed memory, f(h) = V^T softmax(beta K h), with the rows K_m of K
   the keys and the rows V_m of V the values (random matrices, no checkpoint). Its Jacobian in the
   query h is  J = beta V^T (diag s - s s^T) K,  s = softmax(beta K h). The antisymmetric part is
       (J - J^T)/2 = (beta/2) [ sum_m s_m (V_m K_m^T - K_m V_m^T) - (Vbar Kbar^T - Kbar Vbar^T) ],
   with Kbar = sum_m s_m K_m and Vbar = sum_m s_m V_m. The check compares autograd with this formula and
   with the formula without the mean term, and confirms that the part is zero when V = K.

Usage: python3 route_form_checks.py OUT_DIR [--no-checkpoint]
Writes nothing but what the model builder puts under OUT_DIR; prints the readings.
"""
import math, sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'parf'))


def antisym_share(J):
    return (0.5 * (J - J.T)).norm().item() / max(J.norm().item(), 1e-300)


def row_force(rf, x, h_src, t, held=None):
    """Force of the exchange field on token t with own state x and sources h_src[:t] (one sequence).
    held: routing weights (H, t) to hold fixed, or None to recompute them from x."""
    H, dk, dv = rf.H, rf.d_k, rf.d_v
    src = h_src[:t]
    if held is None:
        q = rf.W_q(x).view(H, dk)
        k = rf.W_k(src).view(t, H, dk).transpose(0, 1)                # (H, t, dk)
        if rf.qk_norm:
            q, k = torch.nn.functional.normalize(q, dim=-1), torch.nn.functional.normalize(k, dim=-1)
            sc = torch.einsum('hd,hsd->hs', q, k) * rf.logit_scale.exp().clamp(max=rf.logit_scale_max).view(H, 1)
        else:
            sc = torch.einsum('hd,hsd->hs', q, k) * dk ** -0.5
        a = torch.softmax(sc, dim=-1)                                 # (H, t)
    else:
        a = held
    v = rf.W_v(src).view(t, H, dv).transpose(0, 1)                    # (H, t, dv)
    agg = torch.einsum('hs,hsd->hd', a, v).reshape(H * dv) * dv ** -0.5
    return agg @ rf.W_uq.weight, a


def jac_pair(rf, h, t):
    """Own-state Jacobians of the field's force on token t of one sequence h (T, d): recomputed, held."""
    x0 = h[t].clone()
    _, a0 = row_force(rf, x0, h, t)
    a0 = a0.detach()
    Jr = torch.autograd.functional.jacobian(lambda x: row_force(rf, x, h, t)[0], x0)
    Jh = torch.autograd.functional.jacobian(lambda x: row_force(rf, x, h, t, held=a0)[0], x0)
    return Jr, Jh


def part_a():
    from model_xi_attention import XiRoutedConservativeAttention as XA
    print("A. The exchange field in the token's own state (random maps)")
    torch.manual_seed(0)
    d, T, H, dk = 32, 9, 8, 12
    h = torch.randn(T, d, dtype=torch.float64)
    t = T - 1
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool), diagonal=-1)
    for qk in (False, True):
        rf = XA(d=d, xi_channels=5, n_heads=H, d_k=dk, d_v=dk, kernel='dot', init_scale=0.5,
                route_from='h', qk_norm=qk).double()
        f_cls = rf.force_live(h[None], h[None], causal)[0, t]
        f_row, a = row_force(rf, h[t], h, t)
        Jr, Jh = jac_pair(rf, h, t)
        line = (f"   routing {'normalised (G3 prime)' if qk else 'plain dot product (G3)'}: row form against the class "
                f"{(f_row - f_cls).norm().item() / f_cls.norm().item():.1e}; recomputed |J| {Jr.norm().item():.3e}, "
                f"antisymmetric share {antisym_share(Jr):.3f}; held |J| {Jh.norm().item():.1e}")
        if not qk:
            W_q = rf.W_q.weight.view(H, dk, d); W_k = rf.W_k.weight.view(H, dk, d)
            W_v = rf.W_v.weight.view(H, dk, d); U = rf.W_uq.weight.view(H, dk, d)
            src = h[:t]
            Jf = torch.zeros(d, d, dtype=torch.float64)
            for c in range(H):
                hb = a[c] @ src
                S = ((src - hb).T * a[c]) @ (src - hb)
                Jf += U[c].T @ W_v[c] @ S @ W_k[c].T @ W_q[c]
            Jf = Jf / math.sqrt(dk * dk)
            line += f"; formula against autograd {(Jf - Jr).norm().item() / Jr.norm().item():.1e}"
        print(line)
    rf = XA(d=d, xi_channels=5, n_heads=H, d_k=dk, d_v=dk, kernel='dot', init_scale=0.5, route_from='h').double()
    with torch.no_grad():
        rf.W_uq.weight.copy_(rf.W_q.weight); rf.W_v.weight.copy_(rf.W_k.weight)
    Jr, _ = jac_pair(rf, h, t)
    print(f"   tied maps (U = W_q, W_v = W_k), plain routing: recomputed |J| {Jr.norm().item():.3e}, "
          f"antisymmetric share {antisym_share(Jr):.1e}")
    W_O, W_V = torch.randn(d, dk, dtype=torch.float64), torch.randn(dk, d, dtype=torch.float64)
    print(f"   attention's write, weights held: the self term's Jacobian a(t,t) W_O W_V has antisymmetric share "
          f"{antisym_share(W_O @ W_V):.3f} for random maps")


def part_b():
    import numpy as np
    import exchange_field_probe as EP
    print("\nB. The same reading on G3 prime (best checkpoint), one validation sequence of 512 tokens")
    folder, repl = EP.ARMS['G3p']
    if not (Path.home() / 'Downloads' / folder).exists():
        print("   skipped: checkpoint folder not under ~/Downloads"); return
    model, g, _ = EP.VP.build(folder, repl)
    model.cfg.use_layer_checkpoint = False
    rf = model.relax_field
    val = np.load(EP.G.VAL)
    s0 = int(np.random.default_rng(20261228).integers(0, len(val) - 513))
    x = torch.from_numpy(val[s0:s0 + 512].astype(np.int64))[None]
    caught, orig = [], rf.force_live

    def fl(h_in, x_route, causal):
        caught.append((h_in.detach().clone(), x_route.detach().clone(), causal))
        return orig(h_in, x_route, causal)

    rf.force_live = fl
    try:
        model.eval()
        with torch.enable_grad():
            model(x)
    finally:
        rf.force_live = orig
    print(f"   heads {rf.H}, d_k {rf.d_k}, normalised routing {bool(rf.qk_norm)}; the field is evaluated {len(caught)} times")
    for li, (h_in, x_route, causal) in enumerate(caught):
        assert torch.equal(h_in, x_route), "the routing input is not the state the force is evaluated at"
        h = h_in[0].double()
        rfd = type(rf)(d=rf.d, xi_channels=5, n_heads=rf.H, d_k=rf.d_k, d_v=rf.d_v, kernel='dot', route_from='h',
                       qk_norm=bool(rf.qk_norm), logit_scale_max=rf.logit_scale_max).double()
        rfd.load_state_dict({k: v.double() for k, v in rf.state_dict().items()})
        f_cls = rf.force_live(h_in, x_route, causal)[0].double()
        shares, norms, errs = [], [], []
        for t in (32, 64, 128, 256, 384, 511):
            f_row, _ = row_force(rfd, h[t], h, t)
            errs.append((f_row - f_cls[t]).norm().item() / f_cls[t].norm().item())
            Jr, Jh = jac_pair(rfd, h, t)
            assert Jh.norm().item() == 0.0
            shares.append(antisym_share(Jr)); norms.append(Jr.norm().item())
        print(f"   layer {li}: positions 32, 64, 128, 256, 384, 511: row form against the class at most {max(errs):.1e}; "
              f"recomputed |J| {min(norms):.3f} to {max(norms):.3f}, antisymmetric share "
              + ', '.join(f'{s:.3f}' for s in shares) + "; held |J| exactly 0 at all six")


def part_c():
    import inspect
    import model_parf as mp
    print("\nC. The pair potential's gate: gathered evaluation against the dense one at the same pairs")
    torch.manual_seed(0)
    want = dict(d=32, v_phi_kind='structural', v_phi_d_type=16, v_phi_d_angle=8, vocab_size=50, L=1)
    cfg = mp.PARFConfig(**{k: v for k, v in want.items() if k in inspect.signature(mp.PARFConfig).parameters})
    B, T, k = 1, 12, 4
    h = torch.randn(B, T, cfg.d)
    idx = torch.stack([torch.tensor([s for s in torch.randperm(T).tolist() if s != t][:k]) for t in range(T)])[None]
    for kind in ('structural', 'structural_competitive'):
        cfg.v_phi_kind = kind
        torch.manual_seed(1)
        V = mp._make_single_vphi(cfg)
        with torch.no_grad():
            ref = V(h, h).gather(-1, idx)
            gat = V.forward_gathered(h, h[:, idx[0]])
        print(f"   {kind:24s}: |gathered - dense| / |dense| = {((gat - ref).norm() / ref.norm()).item():.2e}")


def part_d():
    print("\nD. One softmax attention head on a fixed memory: the antisymmetric part of its Jacobian in the query")
    torch.manual_seed(0)
    d, M, beta = 12, 20, 1.7
    K, V, h = (torch.randn(M, d, dtype=torch.float64), torch.randn(M, d, dtype=torch.float64),
               torch.randn(d, dtype=torch.float64))
    J = torch.autograd.functional.jacobian(lambda x: V.T @ torch.softmax(beta * K @ x, 0), h)
    A = 0.5 * (J - J.T)
    s = torch.softmax(beta * K @ h, 0)
    sum_term = 0.5 * beta * ((V.T * s) @ K - (K.T * s) @ V)
    vbar, kbar = V.T @ s, K.T @ s
    mean_term = 0.5 * beta * (torch.outer(vbar, kbar) - torch.outer(kbar, vbar))
    print(f"   values differ from keys: |antisymmetric part| {A.norm().item():.3f}; "
          f"against the formula with the mean term {(A - (sum_term - mean_term)).norm().item():.1e}; "
          f"against the sum over memories alone {(A - sum_term).norm().item():.3f}")
    Jt = torch.autograd.functional.jacobian(lambda x: K.T @ torch.softmax(beta * K @ x, 0), h)
    print(f"   values equal to keys: antisymmetric share {antisym_share(Jt):.1e}")


if __name__ == '__main__':
    part_a()
    if '--no-checkpoint' not in sys.argv:
        part_b()
    part_c()
    part_d()
