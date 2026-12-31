"""
Checks of the pair-reaction harness, on random weights in double precision. No training, no data.

    python3 checks.py

Each line prints PASS or FAIL with the measured number. The script exits non-zero if any check fails.

  K1  oneway_detached with the context detached is PARFLM as shipped: same logits, same loss gradient.
  K2  the node split changes no forward value: none, oneway_detached and oneway_live agree with each other
      wherever they should (the two one-way laws give the same logits; a live context gives the same logits).
  K3  the live paths are real: the loss gradient differs between oneway_detached and oneway_live, and between
      a detached and a live context.
  K4  for the one-way laws, the per-prefix pass returns the whole-sequence pass: logits and loss gradient.
  K5  the mutual force is action plus reaction: the force the step uses equals the two parts computed apart.
  K6  the mutual pair force is minus the gradient of the joint pair energy (finite differences).
  K7  per-prefix causality: changing tokens after position p changes no logit at positions <= p, for every
      law; and the whole-sequence pass of the mutual law DOES change them (why the per-prefix pass is needed).
  K8  the mutual law changes predictions from the second layer on: with one layer it equals the one-way law
      at every position; with more layers it equals it at the first position only.
  K9  buckets, row caps and dropped rows change nothing: logits and loss.
  K10 momentum: when V_phi depends on the two states only through their difference (diff_only), the two
      forces of a pair are equal and opposite and the mutual pair forces of a prefix sum to zero; the one-way
      forces do not. For the potential as built the sum is reported. The zeroed blocks stay at zero in training.
  K11 one seed gives the same starting weights in every arm.
  K12 structure-level accounting. A prefix is split into two sets of tokens, A and B (two structures). With
      the difference-only potential and the mutual law, the forces inside A sum to zero, and the total force of
      B on A is minus the total force of A on B. With the one-way law neither holds: a structure pushes on
      itself, and the two structure forces are not opposite.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model_pair_reaction import PairReactionLM, PARFConfig, PARFLM, MODES      # noqa: E402

torch.set_default_dtype(torch.float64)
FAILS = []


def report(name, ok, text):
    print(f'  [{"PASS" if ok else "FAIL"}] {name}: {text}', flush=True)
    if not ok:
        FAILS.append(name)


def cfg_small(L=3, **kw):
    base = dict(vocab_size=23, d=16, max_len=16, L=L, v_hidden=24, v_depth=2, v_phi_d_type=4, v_phi_d_angle=3,
                v_phi_phi_hidden=6, v_phi_theta_hidden=6, v_phi_init_scale=0.5, mass_mode='global',
                per_layer_v_phi_scale=True, per_layer_scale_init=0.0)
    base.update(kw)
    return PARFConfig(**base)


def boost(m, factor=6.0):
    """V_theta starts nearly linear in its inputs, which hides the paths that run through the context.
    Scaling its weights makes the random model curved enough for every path to show."""
    with torch.no_grad():
        for prm in m.V_theta.parameters():
            if prm.dim() > 1:
                prm.mul_(factor)
    return m


def build(mode, xi_live=False, seed=0, diff_only=False, **kw):
    torch.manual_seed(seed)
    # .double(): PARFLM creates the per-layer pair scale in single precision whatever the default type
    m = boost(PairReactionLM(cfg_small(**kw), pair_mode=mode, xi_live=xi_live, diff_only=diff_only)).double()
    m.train()
    return m


def grads(model, loss):
    model.zero_grad()
    loss.backward()
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                      for p in model.parameters()])


def main():
    torch.manual_seed(1)
    B, T = 3, 10
    x = torch.randint(0, 23, (B, T))
    y = torch.randint(0, 23, (B, T))

    # ---------------- K1
    torch.manual_seed(0)
    ref = boost(PARFLM(cfg_small())).double(); ref.train()
    m = build('oneway_detached')
    lg_ref, loss_ref = ref(x, y)
    lg, loss = m(x, y)
    g_ref, g = grads(ref, loss_ref), grads(m, loss)
    report('K1 logits', (lg - lg_ref).abs().max().item() < 1e-12, f'max |diff| {(lg - lg_ref).abs().max().item():.2e}')
    report('K1 gradient', (g - g_ref).abs().max().item() < 1e-10,
           f'max |diff| {(g - g_ref).abs().max().item():.2e} (largest entry {g_ref.abs().max().item():.2e})')

    # ---------------- K2, K3
    out = {}
    for mode in ('none', 'oneway_detached', 'oneway_live'):
        for xl in (False, True):
            mm = build(mode, xi_live=xl)
            lg_, loss_ = mm(x, y)
            out[(mode, xl)] = (lg_.detach(), grads(mm, loss_))
    d = (out[('oneway_live', False)][0] - out[('oneway_detached', False)][0]).abs().max().item()
    report('K2 one-way laws, same logits', d < 1e-12, f'max |diff| {d:.2e}')
    d = max((out[(mo, True)][0] - out[(mo, False)][0]).abs().max().item() for mo in ('none', 'oneway_detached', 'oneway_live'))
    report('K2 live context, same logits', d < 1e-12, f'max |diff| {d:.2e}')
    d = (out[('oneway_live', False)][1] - out[('oneway_detached', False)][1]).abs().max().item()
    report('K3 live sources change the gradient', d > 1e-6, f'max |diff| {d:.2e}')
    d = (out[('none', True)][1] - out[('none', False)][1]).abs().max().item()
    report('K3 live context changes the gradient', d > 1e-6, f'max |diff| {d:.2e}')

    # ---------------- K4
    for mode in ('none', 'oneway_detached', 'oneway_live'):
        for xl in (False, True):
            mm = build(mode, xi_live=xl)
            lg_full, loss_full = mm(x, y)
            g_full = grads(mm, loss_full)
            lg_pre, loss_pre = mm.forward_prefix(x, y)
            g_pre = grads(mm, loss_pre)
            d1 = (lg_pre - lg_full).abs().max().item()
            d2 = (g_pre - g_full).abs().max().item()
            gmax = g_full.abs().max().item()
            report(f'K4 {mode}, context {"live" if xl else "detached"}', d1 < 1e-11 and d2 < 1e-12 * max(1.0, gmax),
                   f'logits {d1:.2e}, gradient {d2:.2e} (largest entry {gmax:.2e}, relative {d2 / max(1.0, gmax):.1e})')

    # ---------------- K5, K6
    mm = build('mutual', xi_live=True)
    h = torch.randn(B, T, 16)
    row_len = torch.tensor([T, 6, 3])
    for name, rl in (('whole rows', None), ('rows of length 10, 6, 3', row_len)):
        action, reaction = mm.pair_forces(h, 1, rl)
        a = h.clone().requires_grad_(True)
        f_joint = -torch.autograd.grad(mm.pair_energy(a, 1, rl), a)[0]
        d = (f_joint - action - reaction).abs().max().item()
        report(f'K5 mutual = action + reaction, {name}', d < 1e-11,
               f'max |diff| {d:.2e} (action {action.abs().max().item():.2e}, reaction {reaction.abs().max().item():.2e})')
        if rl is not None:
            beyond = torch.arange(T).unsqueeze(0) >= rl.unsqueeze(1)
            d = max(action[beyond].abs().max().item(), reaction[beyond].abs().max().item())
            report('K5 no force beyond the valid length', d == 0.0, f'max {d:.2e}')
        u = torch.randn_like(h); u = u / u.norm()
        eps = 1e-5
        fd = (mm.pair_energy(h + eps * u, 1, rl) - mm.pair_energy(h - eps * u, 1, rl)).item() / (2 * eps)
        an = -(f_joint * u).sum().item()
        report(f'K6 force = -grad of the joint energy, {name}', abs(fd - an) < 1e-7 * max(1.0, abs(an)),
               f'finite difference {fd:+.8e}, analytic {an:+.8e}')
    # the step itself uses the joint force: compare one step of the mutual law with a hand-built step
    mm.eval()
    h0 = mm._embed(x)
    with torch.enable_grad():
        h1 = mm._layer_step(h0, h0, mm.compute_mass(x), mm.gamma, mm.cfg.dt, 0).detach()
        a = h0.detach().clone().requires_grad_(True)
        xi = (h0.detach().cumsum(1) / torch.arange(1, T + 1).view(1, T, 1))
        f_theta = -torch.autograd.grad(mm.V_theta(xi, a).sum(), a)[0]
    action, reaction = mm.pair_forces(h0.detach(), 0)
    denom = 1.0 + mm.cfg.dt * mm.gamma
    hand = mm._project(h0 + (mm.cfg.dt ** 2 / (mm.compute_mass(x) * denom)) * (f_theta + action + reaction)).detach()
    d = (h1 - hand).abs().max().item()
    report('K5 the step uses V_theta force + action + reaction', d < 1e-11, f'max |diff| {d:.2e}')
    mm.train()

    # ---------------- K7
    x2 = x.clone()
    p = 5
    x2[:, p + 1:] = (x[:, p + 1:] + 7) % 23
    for mode in MODES:
        mm = build(mode, xi_live=True); mm.eval()
        with torch.enable_grad():
            l1, _ = mm.forward_prefix(x)
            l2, _ = mm.forward_prefix(x2)
        d = (l1[:, :p + 1] - l2[:, :p + 1]).abs().max().item()
        d_after = (l1[:, p + 1:] - l2[:, p + 1:]).abs().max().item()
        report(f'K7 per-prefix causality, {mode}', d == 0.0 and d_after > 1e-6,
               f'positions <= {p}: {d:.2e}; later positions: {d_after:.2e}')
    mm = build('mutual', xi_live=True); mm.eval()
    with torch.enable_grad():
        l1, _ = mm(x); l2, _ = mm(x2)
    d = (l1[:, :p + 1] - l2[:, :p + 1]).abs().max().item()
    report('K7 the whole-sequence pass of the mutual law leaks', d > 1e-6, f'positions <= {p} change by {d:.2e}')

    # ---------------- K8
    for L in (1, 3):
        ow = build('oneway_live', xi_live=True, L=L); mu = build('mutual', xi_live=True, L=L)
        ow.eval(); mu.eval()
        with torch.enable_grad():
            a_, _ = ow.forward_prefix(x); b_, _ = mu.forward_prefix(x)
        d0 = (a_[:, 0] - b_[:, 0]).abs().max().item()
        d1 = (a_[:, 1:] - b_[:, 1:]).abs().amax(dim=(0, 2))
        if L == 1:
            report('K8 one layer: mutual = one-way everywhere', max(d0, d1.max().item()) < 1e-12,
                   f'max |diff| {max(d0, d1.max().item()):.2e}')
        else:
            report('K8 three layers: equal at the first position, different after', d0 < 1e-12 and d1.min().item() > 1e-8,
                   f'first position {d0:.2e}; later positions between {d1.min().item():.2e} and {d1.max().item():.2e}')

    # ---------------- K9
    yy = y.clone(); yy[0, 7:] = -100; yy[2, 4:] = -100
    for mode in ('oneway_live', 'mutual'):
        mm = build(mode, xi_live=True)
        lg_a, loss_a = mm.forward_prefix(x, yy, n_buckets=1)
        lg_b, loss_b = mm.forward_prefix(x, yy, n_buckets=4, max_rows=5)
        lg_c, _ = mm.forward_prefix(x, None, n_buckets=3)
        keep = yy != -100
        d1 = (lg_a - lg_b).abs().max().item()
        d2 = abs(loss_a.item() - loss_b.item())
        d3 = (lg_c[keep] - lg_a[keep]).abs().max().item()
        d4 = lg_a[~keep].abs().max().item()
        report(f'K9 buckets, caps, dropped rows, {mode}', d1 < 1e-11 and d2 < 1e-12 and d3 < 1e-11 and d4 == 0.0,
               f'logits {d1:.2e}, loss {d2:.2e}, against all rows {d3:.2e}, dropped rows {d4:.1e}')

    for mode in ('none', 'oneway_live', 'mutual'):
        mm = build(mode, xi_live=True)
        ref_loss = (mm.forward_prefix(x, yy)[1] if mode == 'mutual' else mm(x, yy)[1])
        g_ref = grads(mm, ref_loss)
        got = mm.loss_at_targets(x, yy)
        g_got = grads(mm, got)
        d1, d2 = abs(got.item() - ref_loss.item()), (g_got - g_ref).abs().max().item()
        report(f'K9 the training loss reads the scored positions only, {mode}', d1 < 1e-12 and d2 < 1e-11,
               f'loss {d1:.2e}, gradient {d2:.2e}')

    # ---------------- K10
    mm = build('mutual', xi_live=True)
    action, reaction = mm.pair_forces(h, 1)
    tot = (action + reaction).sum(dim=1).norm(dim=-1)
    scale = (action.norm(dim=-1).sum(dim=1) + reaction.norm(dim=-1).sum(dim=1))
    print(f'  [info] K10 potential as built: |sum of mutual pair forces| / (sum of |forces|) = '
          f'{(tot / scale).max().item():.3f} (largest row); it depends on each state, not only on differences')
    mm = build('mutual', xi_live=True, diff_only=True)
    action, reaction = mm.pair_forces(h, 1)
    tot = (action + reaction).sum(dim=1).norm(dim=-1)
    scale = (action.norm(dim=-1).sum(dim=1) + reaction.norm(dim=-1).sum(dim=1))
    one = action.sum(dim=1).norm(dim=-1) / action.norm(dim=-1).sum(dim=1)
    report('K10 difference-only potential: mutual forces sum to zero', (tot / scale).max().item() < 1e-12,
           f'mutual {(tot / scale).max().item():.2e}; one-way {one.min().item():.3f} to {one.max().item():.3f}')

    # a pair at a time: the force of s on t against the force of t on s
    t_, s_ = 7, 2
    hq = h.detach().clone().requires_grad_(True)
    v_pair = mm.V_phi(hq, hq)[:, t_, s_].sum()
    g = torch.autograd.grad(v_pair, hq)[0]
    d = (g[:, t_] + g[:, s_]).abs().max().item()
    report('K10 one pair: equal and opposite', d < 1e-12, f'max |F_t + F_s| {d:.2e} (|F_t| {g[:, t_].abs().max().item():.2e})')
    # the two blocks stay at zero through training steps
    opt = torch.optim.AdamW([q for q in mm.parameters() if q.requires_grad], lr=1e-2, weight_decay=0.01)
    for _ in range(3):
        _, loss = mm.forward_prefix(x, y)
        opt.zero_grad(); loss.backward(); opt.step()
    z = max(mm.V_phi.theta_w_q.weight.abs().max().item(), mm.V_phi.theta_w_s.weight.abs().max().item())
    report('K10 the two blocks stay at zero through training', z == 0.0, f'max |weight| {z:.1e}')
    # same starting weights in every arm of a seed
    ref_sd = build('none', xi_live=True).state_dict()
    worst = 0.0
    for mode in MODES:
        sd = build(mode, xi_live=True).state_dict()
        worst = max(worst, max((sd[k] - ref_sd[k]).abs().max().item() for k in ref_sd))
    sd = build('mutual', xi_live=True, diff_only=True).state_dict()
    rest = max((sd[k] - ref_sd[k]).abs().max().item() for k in ref_sd if 'theta_w_q' not in k and 'theta_w_s' not in k)
    report('K11 one seed, one set of starting weights in every arm', worst == 0.0 and rest == 0.0,
           f'max |diff| {worst:.1e}; difference-only arms outside the two zeroed blocks {rest:.1e}')

    # ---------------- K12
    mm = build('mutual', xi_live=True, diff_only=True)
    in_a = torch.zeros(T, dtype=torch.bool); in_a[[1, 2, 5, 6, 7]] = True          # structure A; B is the rest
    lower = torch.tril(torch.ones(T, T, dtype=torch.bool), diagonal=-1)
    both_a = lower & in_a.unsqueeze(1) & in_a.unsqueeze(0)
    cross = lower & (in_a.unsqueeze(1) ^ in_a.unsqueeze(0))

    def forces(pairs, law):
        """Force on every token from the chosen pairs: mutual = both slots, one-way = the later token only."""
        q = h.detach().clone().requires_grad_(True)
        src = q if law == 'mutual' else h.detach()
        e = mm.V_phi(q, src).masked_fill(~pairs, 0.0).sum()
        return -torch.autograd.grad(e, q)[0]                                         # (B, T, d)

    for law in ('mutual', 'oneway'):
        f_in = forces(both_a, law)
        f_x = forces(cross, law)
        self_push = f_in[:, in_a].sum(dim=1).norm(dim=-1) / f_in[:, in_a].norm(dim=-1).sum(dim=1)
        on_a, on_b = f_x[:, in_a].sum(dim=1), f_x[:, ~in_a].sum(dim=1)
        unbalanced = (on_a + on_b).norm(dim=-1) / (on_a.norm(dim=-1) + on_b.norm(dim=-1))
        if law == 'mutual':
            report('K12 mutual, difference-only: a structure does not push on itself', self_push.max().item() < 1e-12,
                   f'|sum of internal forces| / sum of |forces| = {self_push.max().item():.2e}')
            report('K12 mutual, difference-only: force of B on A = -(force of A on B)', unbalanced.max().item() < 1e-12,
                   f'|F_AB + F_BA| / (|F_AB| + |F_BA|) = {unbalanced.max().item():.2e}')
        else:
            report('K12 one-way: a structure pushes on itself, and the structure forces are not opposite',
                   self_push.min().item() > 1e-3 and unbalanced.min().item() > 1e-3,
                   f'self-push {self_push.min().item():.3f} to {self_push.max().item():.3f}; '
                   f'imbalance {unbalanced.min().item():.3f} to {unbalanced.max().item():.3f}')

    print()
    if FAILS:
        print(f'{len(FAILS)} check(s) FAILED: {FAILS}')
        sys.exit(1)
    print('all checks pass')


if __name__ == '__main__':
    main()
