"""Read AdamW's state from a full checkpoint: what each tensor's recent gradients and steps looked like.

No forward pass and no data are needed: a full checkpoint stores, for every trainable tensor that has received a
gradient, the first moment m (exp_avg), the second moment v (exp_avg_sq) and the step count. With the bias-corrected
moments m_hat = m / (1 - beta1^t), v_hat = v / (1 - beta2^t), the step AdamW is about to apply to an entry is
-lr * u with u = m_hat / (sqrt(v_hat) + eps).

Usage:
    python optimizer_state_anatomy.py <checkpoint.pt> [name,filters] [--peak-lr 1.2e-3]

Printed per tensor (all gradients are the ones the optimizer saw: after accumulation and after clipping):
  |W|        Frobenius norm of the tensor
  w_rms      root-mean-square size of an entry
  g_norm     root of the summed second moments: the tensor's RMS gradient norm over the second-moment window
             (about 1 / (1 - beta2) steps)
  u_rms      root-mean-square of u over the entries. Pure noise gives sqrt((1 - beta1) / (1 + beta1)), which is 0.229
             for beta1 = 0.9; a value near 1 means every entry is moving one learning rate per step in a steady direction
  u_abs      mean of |u| (0.183 for pure noise)
  rel_upd    lr * |u| / |W|: the size of one update relative to the tensor
  d|W|_step  change of |W| per step caused by the update, -lr * <u, W> / |W| (positive: the update lengthens the tensor)
  d|W|_dec   change of |W| per step caused by decoupled weight decay, -lr * wd * |W|
  eps_fac    mean over the entries of sqrt(v_hat) / (sqrt(v_hat) + eps): 1 when eps plays no part, near 0 when the
             tensor's gradients are below eps and AdamW hardly moves it
  held       (lr_peak / 4) * sum over the entries of sqrt(v_hat): an upper estimate, in the loss's units, of the loss
             that AdamW's jitter holds up at the learning rate lr_peak (default: the checkpoint's own rate)

Reading one snapshot: for a matrix the statistics average over many entries and are stable. For a scalar or a short
vector the printed u values are single draws with standard deviation about 0.23; they do not give a direction of
drift. Use the training log over hundreds of steps for that. The sign: the update is -lr * u, so a positive u lowers
the entry.

Slots of the optimizer state follow named_parameters order inside each parameter group. With equal counts the map
to names is one to one; otherwise (buffers among the candidates) it is aligned by shape, in order. Tensors that never
received a gradient have no state and are skipped.
"""
import math
import sys

import torch


def match(idxs, cand, sd, state):
    if len(idxs) == len(cand):
        return {i: n for i, n in zip(idxs, cand) if i in state}
    out, j = {}, 0
    for i in idxs:
        if i not in state:
            continue
        shp = tuple(state[i]["exp_avg"].shape)
        while j < len(cand) and tuple(sd[cand[j]].shape) != shp:
            j += 1
        assert j < len(cand), ("no match for optimizer slot", i, shp)
        out[i] = cand[j]
        j += 1
    return out


def main(argv):
    args = [a for a in argv[1:] if not a.startswith("--")]
    peak = float(argv[argv.index("--peak-lr") + 1]) if "--peak-lr" in argv else None
    if peak is not None:
        args = [a for a in args if a != argv[argv.index("--peak-lr") + 1]]
    ck = torch.load(args[0], map_location="cpu", weights_only=True)
    only = args[1].split(",") if len(args) > 1 else None
    sd, osd = ck["model_state_dict"], ck["optimizer_state_dict"]
    groups, state = osd["param_groups"], osd["state"]
    lr = groups[0]["lr"]
    b1, b2 = groups[0]["betas"]
    eps = groups[0]["eps"]
    peak = lr if peak is None else peak
    names = list(sd.keys())
    q = math.sqrt((1 - b1) / (1 + b1))
    print(f"step {ck['step']}  lr {lr:.3e}  betas ({b1}, {b2})  eps {eps:g}  groups: "
          + "; ".join(f"{len(g['params'])} tensors wd={g['weight_decay']}" for g in groups))
    print(f"pure-noise references: u_rms {q:.3f}, u_abs {q * math.sqrt(2 / math.pi):.3f};  held loss evaluated at lr {peak:.3e}")
    slot, wd = {}, {}
    for g, sel in zip(groups, (lambda n: sd[n].dim() >= 2, lambda n: sd[n].dim() < 2)):
        mm = match(g["params"], [n for n in names if sel(n)], sd, state)
        slot.update(mm)
        for i in mm:
            wd[i] = g["weight_decay"]
    head = (f"{'tensor':44s} {'|W|':>9s} {'w_rms':>7s} {'g_norm':>8s} {'u_rms':>6s} {'u_abs':>6s} {'rel_upd':>9s} "
            f"{'d|W|_step':>10s} {'d|W|_dec':>10s} {'eps_fac':>7s} {'held':>7s}")
    print(head)
    fam = {}
    for i, n in slot.items():
        st = state[i]
        t = st["step"].item() if torch.is_tensor(st["step"]) else st["step"]
        mh = st["exp_avg"].double() / (1 - b1 ** t)
        sv = (st["exp_avg_sq"].double() / (1 - b2 ** t)).sqrt()
        u = mh / (sv + eps)
        w = sd[n].double()
        wn, un = w.norm().item(), u.norm().item()
        held = peak / 4 * sv.sum().item()
        key = n.split(".")[0]
        f = fam.setdefault(key, [0.0, 0.0, 0])
        f[0] += (sv ** 2).sum().item()
        f[1] += held
        f[2] += 1
        if only is not None and not any(o in n for o in only):
            continue
        dstep = -lr * (u * w).sum().item() / wn if wn > 0 else float("nan")
        print(f"{n[:44]:44s} {wn:9.3f} {wn / math.sqrt(w.numel()):7.4f} {(sv ** 2).sum().sqrt().item():8.4f} "
              f"{u.pow(2).mean().sqrt().item():6.3f} {u.abs().mean().item():6.3f} {lr * un / max(wn, 1e-12):9.2e} "
              f"{dstep:+10.2e} {-lr * wd[i] * wn:+10.2e} {(sv / (sv + eps)).mean().item():7.3f} {held:7.4f}")
        if w.numel() <= 40:
            print("      values: " + ", ".join(f"{x:+.4f}" for x in w.flatten().tolist()))
            print("      u     : " + ", ".join(f"{x:+.2f}" for x in u.flatten().tolist()))
    print("by top-level module: RMS gradient norm, held loss, number of tensors")
    for k, (s2, h, c) in sorted(fam.items(), key=lambda kv: -kv[1][1]):
        print(f"   {k:28s} {math.sqrt(s2):8.4f}  {h:7.4f}  ({c})")
    print(f"   {'all':28s} {math.sqrt(sum(v[0] for v in fam.values())):8.4f}  {sum(v[1] for v in fam.values()):7.4f}")


if __name__ == "__main__":
    main(sys.argv)
