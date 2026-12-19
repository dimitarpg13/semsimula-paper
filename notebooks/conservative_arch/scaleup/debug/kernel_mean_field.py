"""The kernel mean-field pair force (companion_notes/mean_field/Kernel_Mean_Field_Pair_Force.md, 2026-12-18).

A pair potential that is a finite sum of products, V(h, h') = -C rho a(h) . b(h'), averaged over every earlier token
with weight 1/t (the mean-field, or Kac, scaling), gives each token t the potential

    U_t = s_l lam (-C rho) a(h_t) . m_t,    m_t = (1/t) sum_{s<t} b(h_s)   (m_0 = 0),

and the force f_t = -grad_{h_t} U_t with m_t held fixed (the sources are detached, as in the routed force). m_t is an
exclusive cumulative mean, so the whole layer costs O(T F) for F features, with no (T, T) tensor, and decoding carries
F numbers per layer.

The features follow the book's structural form V_phi = -C Theta Phi / r of one trained head:
  theta~(h) = [W_theta h, 1]                          (K + 1 numbers: the value angles and a constant)
  Theta^(theta, theta') = theta~^T A theta~'          (A: (K+1) x (K+1), fitted to the trained aligner Theta)
  Phi^(l, l') = exp(-c |l - l'|^2), l = W_l h         (one bandwidth c, fitted to the trained type gate)
             ~ z(l) . z(l'),  z(l) = sqrt(2/R) cos(Omega l + beta)   (R random Fourier features; Rahimi and Recht 2007)
  1/r -> rho, the mean of 1/r over pairs              (a constant per layer)
so that a(h) = theta~(h) (x) z(l(h)) and b(h') = (A theta~(h')) (x) z(l(h')), F = (K+1) R per head, summed over heads.
Omega has rows drawn from N(0, 2c I) and beta from U(0, 2 pi), with a fixed seed. R = None evaluates the Gaussian
exactly (dense, O(T^2): a reference, not a candidate).

Everything here is a function of the trained head's own W_theta and W_l (shared, not copied) and of a few fitted
numbers, so the same object serves the representability probe (kernel_mean_field_probe.py) and the timing test
(kernel_mean_field_timing.py).
"""
import math

import torch
import torch.nn.functional as F


class KMFHead:
    """The separable surrogate of one structural V_phi head."""

    def __init__(self, hd, A, c, rho, R, seed=0):
        self.hd, self.R = hd, R
        self.A = A                                   # (K+1, K+1); may be an nn.Parameter (timing test)
        self.c = float(c); self.rho = float(rho); self.C = float(hd.C)
        if R is not None:
            g = torch.Generator().manual_seed(seed)
            dl = hd.W_l.out_features
            self.Om = torch.randn(R, dl, generator=g) * math.sqrt(2.0 * self.c)
            self.beta = torch.rand(R, generator=g) * (2 * math.pi)

    def th(self, h):
        t = self.hd.W_theta(h)
        return torch.cat([t, torch.ones_like(t[..., :1])], -1)          # (..., K+1)

    def z(self, l):
        return math.sqrt(2.0 / self.R) * torch.cos(l @ self.Om.T + self.beta)

    def theta_hat(self, th_q, th_s):
        return torch.einsum('...i,ij,...j->...', th_q, self.A, th_s)

    def v_pairs(self, h_q, h_s):
        """the surrogate on paired rows (same leading shape): exact Gaussian if R is None, else the features."""
        lq, ls = self.hd.W_l(h_q), self.hd.W_l(h_s)
        if self.R is None:
            Phi = torch.exp(-self.c * ((lq - ls) ** 2).sum(-1))
        else:
            Phi = (self.z(lq) * self.z(ls)).sum(-1)
        return -self.C * self.rho * self.theta_hat(self.th(h_q), self.th(h_s)) * Phi


def exclusive_mean(b):
    """m_t = (1/t) sum_{s<t} b_s along dim 1, m_0 = 0; b (B, T, ...)."""
    T = b.shape[1]
    cs = torch.cumsum(b, 1)
    cs = torch.cat([torch.zeros_like(cs[:, :1]), cs[:, :-1]], 1)
    n = torch.arange(T, dtype=b.dtype, device=b.device).clamp_min(1).view(1, T, *([1] * (b.dim() - 2)))
    return cs / n


def source_moments(heads, h_src, keep=None):
    """per head, the mean field M_t = (1/n_t) sum_{s<t, kept} (A theta~_s) z_s^T, shape (B, T, K+1, R).
    keep (T,) bool selects the source positions (None: all); n_t counts the kept sources before t."""
    out = []
    for k in heads:
        th = k.th(h_src); z = k.z(k.hd.W_l(h_src))
        b = (th @ k.A.T).unsqueeze(-1) * z.unsqueeze(-2)                   # (B, T, K+1, R)
        if keep is None:
            out.append(exclusive_mean(b))
        else:
            kf = keep.to(b.dtype).view(1, -1, 1, 1)
            cs = torch.cumsum(b * kf, 1); cs = torch.cat([torch.zeros_like(cs[:, :1]), cs[:, :-1]], 1)
            n = torch.cumsum(kf, 1); n = torch.cat([torch.zeros_like(n[:, :1]), n[:, :-1]], 1).clamp_min(1)
            out.append(cs / n)
    return out


def mf_force(heads, h_q, moments, scale):
    """closed-form f_t = scale * C rho grad_{h_t} [theta~_t^T M_t z_t], summed over heads (scale = s_l lam).
    The gradient: W_theta^T (M z)[:K] + W_l^T Omega^T ( -sqrt(2/R) sin(Omega l + beta) * (M^T theta~) )."""
    f = 0.0
    for k, M in zip(heads, moments):
        th = k.th(h_q); l = k.hd.W_l(h_q)
        ph = l @ k.Om.T + k.beta
        z = math.sqrt(2.0 / k.R) * torch.cos(ph)
        Mz = torch.einsum('btkr,btr->btk', M, z)
        Mth = torch.einsum('btkr,btk->btr', M, th)
        g_th = Mz[..., :-1] @ k.hd.W_theta.weight                          # (B, T, d)
        g_l = ((-math.sqrt(2.0 / k.R) * torch.sin(ph) * Mth) @ k.Om) @ k.hd.W_l.weight
        f = f + (k.C * k.rho) * (g_th + g_l)
    return scale * f


def mf_potential(heads, h_q, moments, scale):
    """sum over tokens of U_t, for the autograd check of mf_force."""
    U = 0.0
    for k, M in zip(heads, moments):
        th = k.th(h_q); z = k.z(k.hd.W_l(h_q))
        U = U + (-k.C * k.rho) * torch.einsum('btk,btkr,btr->', th, M, z)
    return scale * U


def dense_force(v_dense, h_in, scale, keep=None):
    """f_t = -scale grad_{h_t} (1/n_t) sum_{s<t} V(h_t, h_s), sources detached; v_dense(h_q, h_src) -> (B, T, T).
    keep (T,) bool restricts the sources (n_t counts the kept ones). O(T^2): the reference for the trained kernel and
    for the exact-Gaussian surrogate."""
    B, T, _ = h_in.shape
    Wt = torch.tril(torch.ones(T, T, dtype=h_in.dtype), -1)
    if keep is not None:
        Wt = Wt * keep.to(h_in.dtype).view(1, T)
    Wt = Wt / Wt.sum(-1, keepdim=True).clamp_min(1)
    with torch.enable_grad():
        hq = h_in.detach().requires_grad_(True)
        U = scale * (Wt * v_dense(hq, h_in.detach())).sum()
        g, = torch.autograd.grad(U, hq)
    return -g


def surrogate_dense(heads):
    """v_dense for the surrogate with the exact Gaussian (R None) or with features: V^(h_t, h_s) on all (t, s)."""
    def v(hq, hs):
        V = 0.0
        for k in heads:
            thq, ths = k.th(hq), k.th(hs)
            Th = torch.einsum('bti,ij,bsj->bts', thq, k.A, ths)
            lq, ls = k.hd.W_l(hq), k.hd.W_l(hs)
            if k.R is None:
                D = (lq * lq).sum(-1, keepdim=True) + (ls * ls).sum(-1).unsqueeze(1) - 2 * lq @ ls.transpose(1, 2)
                Phi = torch.exp(-k.c * D.clamp_min(0))
            else:
                Phi = k.z(lq) @ k.z(ls).transpose(1, 2)
            V = V + (-k.C * k.rho) * Th * Phi
        return V
    return v


def trained_dense(heads):
    """v_dense for the trained kernel on all (t, s): the plain structural form -C Theta Phi / r summed over heads, as
    the routed path evaluates it (forward_gathered and _pair_force_analytic). Not V_phi.forward: in the competitive
    heads (StructuralCompetitiveVPhi) the dense forward normalises the type gate over the sources, which the routed
    path does not do. Memory: the gate's bandwidth MLP is evaluated on every pair, (B, T, T, hidden)."""
    def v(hq, hs):
        d = hq.shape[-1]
        if heads[0].ln_before_distance:
            uq, us = F.layer_norm(hq, (d,)), F.layer_norm(hs, (d,))
        else:
            uq, us = hq, hs
        rr = ((uq * uq).sum(-1, keepdim=True) + (us * us).sum(-1).unsqueeze(1) - 2 * uq @ us.transpose(1, 2)).clamp_min(0)
        V = 0.0
        for hd in heads:
            lq, ls = hd.W_l(hq), hd.W_l(hs)
            D = ((lq * lq).sum(-1, keepdim=True) + (ls * ls).sum(-1).unsqueeze(1) - 2 * lq @ ls.transpose(1, 2)).clamp_min(0)
            lin1, lin2 = hd.phi_c_net[0], hd.phi_c_net[2]
            c = F.softplus(lin2(F.gelu(lin1(D.unsqueeze(-1)))).squeeze(-1))
            tq, ts = hd.W_theta(hq), hd.W_theta(hs)
            hid = (hd.theta_w_q(tq) + hd.theta_w_d(tq) + hd.theta_b1).unsqueeze(2) \
                + (hd.theta_w_s(ts) - hd.theta_w_d(ts)).unsqueeze(1)
            Theta = torch.tanh(hd.theta_w2(F.gelu(hid)).squeeze(-1))
            V = V + (-hd.C) * Theta * torch.exp(-c * D) / torch.sqrt(rr + hd.eps2)
        return V
    return v


# ---- fitting the surrogate to a trained head, on sampled pairs (t, s < t)

def trained_factors(hd, hq, hs):
    """the trained head's Theta, Phi and 1/r on paired rows (N, d), exactly as _pair_force_analytic builds them."""
    d = hq.shape[-1]
    lq, ls = hd.W_l(hq), hd.W_l(hs)
    D = ((lq - ls) ** 2).sum(-1)
    lin1, lin2 = hd.phi_c_net[0], hd.phi_c_net[2]
    c = F.softplus(lin2(F.gelu(lin1(D.unsqueeze(-1)))).squeeze(-1))
    Phi = torch.exp(-c * D)
    tq, ts = hd.W_theta(hq), hd.W_theta(hs)
    hid = hd.theta_w_q(tq) + hd.theta_w_d(tq) + hd.theta_b1 + hd.theta_w_s(ts) - hd.theta_w_d(ts)
    Theta = torch.tanh(hd.theta_w2(F.gelu(hid)).squeeze(-1))
    if hd.ln_before_distance:
        uq, us = F.layer_norm(hq, (d,)), F.layer_norm(hs, (d,))
    else:
        uq, us = hq, hs
    inv_r = 1.0 / torch.sqrt(((uq - us) ** 2).sum(-1) + hd.eps2)
    return Theta, Phi, D, inv_r


def r2(pred, target):
    return float(1.0 - ((pred - target) ** 2).sum() / ((target - target.mean()) ** 2).sum().clamp_min(1e-30))


@torch.no_grad()
def fit_head(hd, hq, hs, n_fit):
    """fit A (least squares on Theta), c (least squares on Phi, by a search over log c) and rho (mean of 1/r) on the
    first n_fit pairs; report the fits' R^2 on the rest. Returns (A, c, rho, report)."""
    Theta, Phi, D, inv_r = trained_factors(hd, hq, hs)
    tq = torch.cat([hd.W_theta(hq), torch.ones_like(hq[:, :1])], -1)
    ts = torch.cat([hd.W_theta(hs), torch.ones_like(hs[:, :1])], -1)
    X = (tq.unsqueeze(-1) * ts.unsqueeze(-2)).reshape(len(hq), -1)
    tr, te = slice(0, n_fit), slice(n_fit, None)
    A = torch.linalg.lstsq(X[tr].double(), Theta[tr].double().unsqueeze(-1)).solution.squeeze(-1)
    A = A.float().view(tq.shape[-1], tq.shape[-1])
    lo, hi = math.log(1e-6), math.log(1e3)
    def err(lc):
        return float(((torch.exp(-math.exp(lc) * D[tr]) - Phi[tr]) ** 2).mean())
    for _ in range(80):                                   # golden-section search on log c
        a_ = hi - 0.618 * (hi - lo); b_ = lo + 0.618 * (hi - lo)
        if err(a_) < err(b_):
            hi = b_
        else:
            lo = a_
    c = math.exp(0.5 * (lo + hi))
    rho = float(inv_r[tr].mean())
    th_hat = (X[te] @ A.reshape(-1))
    V = -hd.C * Theta[te] * Phi[te] * inv_r[te]
    V_fact = -hd.C * th_hat * torch.exp(-c * D[te]) * rho
    rep = {'theta_r2': r2(th_hat, Theta[te]), 'phi_r2': r2(torch.exp(-c * D[te]), Phi[te]), 'c': c,
           'inv_r_mean': rho, 'inv_r_cv': float(inv_r[te].std() / inv_r[te].mean()),
           'v_corr_factorised': corr(V_fact, V), 'v_rms': float(V.pow(2).mean().sqrt())}
    return A, c, rho, rep


def corr(a, b):
    """Pearson correlation: the fit of a surrogate up to one scale, which the probe fits separately (lambda)."""
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-30))
