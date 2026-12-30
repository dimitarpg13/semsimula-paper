"""Switches and routing records for the routes that the no-content series puts in the content term's place besides
the pair force (2026-12-29): the exchange field of SR2-NP-NC-XF and the register path's read of SR2-NP-NC-RC.
Used by recall_pathway_probe.py and copy_test_pair_force.py; checked by verify_route_switches.py.
Designs: companion_notes/pair_force_without_content/03_Conservative_Attention_Arm.md (R2 to R4) and
07_Register_Path_Arm.md (R2 to R4).

    R = Routes(model)            # patches the model in place; R.field and R.read are None where a route is absent
    R.off = {'field'}            # switch the field off (or {'read'}: the register read) ...
    R.off_layer = None           # ... at every layer (None) or at one layer (0, 1, ...)
    R.record = {}                # the next forward pass records, per layer, what the readings below need
    R.field_weights(layer)       # (B, H, T, T): the field's routing weights at that layer, per head
    R.register_kernel(layer)     # (B, T, T): the register path's kernel at that layer
    with R.unpatched(): ...      # the model's own forward, every patch of this module removed

The switches.
  - The field off: its force is zero at the layer (force_live returns zeros), what its gate at zero would give.
  - The read off: the reverse channel's force is zero at the layer, what its gate tanh(s) at zero would give. The
    registers are still written and destroyed, so the next layer sees the same register bank.

The records.
  - The field: its routing weights alpha_c(t, s), a softmax over the strictly earlier tokens s < t, per head c, as
    the layer computed them.
  - The register path: its kernel, as in xr/xr_compare.py (Fock_Mechanism_v2.1_Principle_of_Operation.md, 7.4),
        A(i, j) = sum_k beta(i, k) (1 - sigma(i, k)) alpha_k(i, j),   j <= i,
    with beta(i, k) the read weight of token i on register k, sigma(i, k) the register's salience entering the
    layer at position i (the write keeps sigma of the register and replaces 1 - sigma with its readout), and
    alpha_k(i, j) the register's write weight on token j in its readout at position i: a softmax over j <= i of the
    write's own scores. It is this layer's write only: what a register carries from the layer before is not traced
    back to tokens. The write's scores are captured where the write computes them. The write caps them (at 40)
    before its cumulative softmax, so the record caps them at the same value, read from the write's own function:
    tokens whose scores are above the cap share the weight equally. Trained models reach the cap (SR2-NP-NC-RC at
    layer 1, in 3% of the register rows); freshly built ones do not.
"""
import contextlib
import inspect
import sys

import torch
import torch.nn.functional as F


class Routes:
    def __init__(self, m):
        self.m = m
        cfg = m.cfg
        rf = getattr(m, 'relax_field', None)
        self.field = rf if (rf is not None and getattr(cfg, 'force_relaxation', 'none') == 'attention_potential'
                            and getattr(cfg, 'relax_grad_path', 'default') == 'live') else None
        # (another relax_field, such as the direct attention of the 'attention' arms, gets no switch here)
        self.read = getattr(m, 'reverse_ch', None)
        self.cg = getattr(m, 'creation_gate_qkv', None)
        self.off, self.off_layer, self.record, self.layer = set(), None, None, None
        self._patches = []                                   # (object, attribute, patched value, original or None)

        step0 = m._fock_layer_step
        def step(h, h_prev, r, salience, m_b, gamma, dt, layer_idx=0, **kw):
            self.layer = int(layer_idx)
            if self.record is not None and self.read is not None:
                self.record.setdefault(self.layer, {})['sal'] = salience.detach()
            return step0(h, h_prev, r, salience, m_b, gamma, dt, layer_idx, **kw)
        self._patch(m, '_fock_layer_step', step)

        if self.field is not None:
            fl0 = self.field.force_live
            def fl(h_in, xi_route, causal):
                if self.record is not None:
                    with torch.no_grad():
                        self.record.setdefault(self.layer, {})['field'] = (
                            self.field._routing(xi_route.detach(), causal).detach(), h_in.detach())
                if self._is_off('field'):
                    return torch.zeros_like(h_in)
                return fl0(h_in, xi_route, causal)
            self._patch(self.field, 'force_live', fl)

        if self.read is not None:
            rc0 = self.read.forward
            def rc(h, r, active):
                if self.record is not None:
                    self.record.setdefault(self.layer, {})['read'] = (h.detach(), r.detach(), active.detach())
                if self._is_off('read'):
                    return torch.zeros_like(h)
                return rc0(h, r, active)
            self._patch(self.read, 'forward', rc)
            # the write's scores, captured where forward_prefix hands them to the cumulative softmax
            mod = sys.modules[type(self.cg).__module__]
            ro0 = mod._prefix_causal_creation_readout
            cap0 = inspect.signature(ro0).parameters['clamp'].default
            def ro(scores, V, *a, **k):
                if self.record is not None:
                    cap = k.get('clamp', a[0] if a else cap0)                # the cap this call applies to the scores
                    self.record.setdefault(self.layer, {})['write'] = (scores.detach(), V.detach(), float(cap))
                return ro0(scores, V, *a, **k)
            self._patch(mod, '_prefix_causal_creation_readout', ro, module=True)

    # ---------------------------------------------------------------- patching
    def _patch(self, obj, name, fn, module=False):
        # an attribute the object already holds itself (the depth-code routing's wrapper of _fock_layer_step, a module
        # function) stays underneath and is put back by unpatched(); otherwise the class's method is
        orig = ('own', getattr(obj, name) if module else obj.__dict__[name]) if (module or name in obj.__dict__) \
            else ('class', None)
        setattr(obj, name, fn)
        self._patches.append((obj, name, fn, orig))

    @contextlib.contextmanager
    def unpatched(self):
        for obj, name, fn, orig in self._patches:
            if orig[0] == 'class':
                obj.__dict__.pop(name)
            else:
                setattr(obj, name, orig[1])
        try:
            yield
        finally:
            for obj, name, fn, orig in self._patches:
                setattr(obj, name, fn)

    def _is_off(self, route):
        return route in self.off and self.off_layer in (None, self.layer)

    def set(self, off=(), layer=None, record=None):
        self.off, self.off_layer, self.record = set(off), layer, record

    # ---------------------------------------------------------------- records
    def field_weights(self, layer):
        return self.record[layer]['field'][0]                 # (B, H, T, T)

    @torch.no_grad()
    def write_alpha(self, layer):
        """alpha_k(i, j) for j <= i: (B, M, T_i, T_j), the write's prefix softmax at each position i"""
        s, _, cap = self.record[layer]['write']                # (B, M, T)
        s = s.float().clamp(max=cap)                           # as the write does before its softmax
        T = s.shape[-1]
        cm = torch.cummax(s, dim=-1).values                    # running maximum over j <= i
        e = (s.unsqueeze(2) - cm.unsqueeze(3)).clamp(max=0.0)  # (B, M, i, j)
        w = torch.exp(e) * torch.tril(torch.ones(T, T, dtype=torch.bool, device=s.device))
        return w / w.sum(-1, keepdim=True)

    @torch.no_grad()
    def read_beta(self, layer):
        """beta(i, k): (B, T, M), the reverse channel's read weights, as ReverseChannel.forward computes them"""
        rc = self.read
        h, r, active = self.record[layer]['read']
        hi = rc.ln_h(h) if rc.pre_ln else h
        ri = rc.ln_r(r) if rc.pre_ln else r
        q, k = rc.W_Q_rev(hi), rc.W_K_rev(ri)
        if r.dim() != 4:
            raise ValueError('the kernel is defined for prefix-causal registers (B, T, M, d)')
        if rc.stable:
            q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
            sc = torch.einsum('btk,btmk->btm', q, k) * rc.logit_scale.exp().clamp(max=rc.logit_scale_max)
        else:
            sc = torch.einsum('btk,btmk->btm', q, k) / (rc.d_k ** 0.5)
        act = active if active.dim() == 3 else active.unsqueeze(1).expand_as(sc)
        sc = sc.masked_fill(~act, -1e9)
        return torch.softmax(sc, -1) * act.any(-1, keepdim=True).float()

    @torch.no_grad()
    def register_kernel(self, layer):
        al = self.write_alpha(layer)                           # (B, M, T, T)
        be = self.read_beta(layer)                             # (B, T, M)
        sal = self.record[layer]['sal']                        # (B, 1 or T, M)
        sal = sal.expand(be.shape) if sal.shape[1] == 1 else sal
        return torch.einsum('bim,bmij->bij', be * (1.0 - sal), al)

    # ---------------------------------------------------------------- checks of the records
    @torch.no_grad()
    def check_records(self):
        """the records reproduce what the model computed: max |difference| per quantity and layer"""
        out = {}
        for L, rec in sorted(self.record.items()):
            if 'field' in rec:
                f = self.field
                a, h_in = rec['field']
                B, T, _ = h_in.shape
                vs = f.W_v(h_in).view(B, T, f.H, f.d_v).transpose(1, 2)
                own = (torch.matmul(a, vs) * f.d_v ** -0.5).transpose(1, 2).reshape(B, T, -1) @ f.W_uq.weight
                ref = type(f).force_live(f, h_in, h_in, torch.tril(torch.ones(T, T, dtype=torch.bool), diagonal=-1))
                out[f'field force from the recorded weights, layer {L}'] = float((own - ref).abs().max())
                out[f'field weights on s >= t, layer {L}'] = float(torch.triu(a, diagonal=0).abs().max())
            if 'write' in rec:
                s, V, _ = rec['write']
                own = torch.einsum('bmij,bjd->bimd', self.write_alpha(L), V.float())
                ro0 = next(orig[1] for _, n, _, orig in self._patches if n == '_prefix_causal_creation_readout')
                ref = ro0(s, V)[0]                             # (B, T, M, d): the write's own readout
                out[f'write readout from the recorded scores, layer {L}'] = float((own - ref).abs().max())
            if 'read' in rec:
                rc = self.read
                h, r, active = rec['read']
                ri = rc.ln_r(r) if rc.pre_ln else r
                Q = torch.einsum('btm,btmd->btd', self.read_beta(L), rc.W_V_rev(ri))
                if rc.stable:
                    Q = Q / Q.pow(2).mean(-1, keepdim=True).add(rc.out_norm_eps).sqrt()
                ref = type(rc).forward(rc, h, r, active)
                out[f'read force from the recorded weights, layer {L}'] = float((Q - ref).abs().max())
                A = self.register_kernel(L)
                T = A.shape[-1]
                out[f'register kernel on j > i, layer {L}'] = float(torch.triu(A, diagonal=1).abs().max())
                out[f'register kernel row sums above 1, layer {L}'] = float((A.sum(-1) - 1.0).clamp(min=0).max())
        return out


def pair_rates(W, pairs):
    """How a weight matrix treats recall pairs. W: (T, T) weights of row t over sources s (any s <= t); pairs: a list
    of (q, p) with p < q. Over the strictly earlier tokens s < q only (a weight on q itself, which the register
    kernel has and the field does not, is left out): whether p gets the largest weight, the weight on p after
    renormalising over s < q, the chance rate 1 / q; and the share of the row's weight on q itself.
    Returns four lists, one entry per pair."""
    if not pairs:
        return [], [], [], []
    qs = torch.tensor([q for q, _ in pairs]); ps = torch.tensor([p for _, p in pairs])
    rows = W[qs].float()                                       # (n, T)
    T = W.shape[-1]
    earlier = torch.arange(T).unsqueeze(0) < qs.unsqueeze(1)   # s < q
    re = rows.masked_fill(~earlier, 0.0)
    tot = re.sum(-1)
    hit = (re.masked_fill(~earlier, -1.0).argmax(-1) == ps) & (tot > 0)
    wp = torch.where(tot > 0, re[torch.arange(len(qs)), ps] / tot.clamp(min=1e-30), torch.zeros_like(tot))
    full = rows.sum(-1)
    self_share = torch.where(full > 0, rows[torch.arange(len(qs)), qs] / full.clamp(min=1e-30), torch.zeros_like(full))
    return hit.float().tolist(), wp.tolist(), (1.0 / qs.float()).tolist(), self_share.tolist()
