"""s3_lib.py: POOR-START STORED LOOP, signed residual form (STORAGE_PROBLEM.md 'POOR-START STORED LOOP, 8x8 AND 10x10: REGISTERED' + AMENDMENT 5;
docs/designs/2026-12-07_poor_start_stored_loop.md).  New file; grade_hl / gfmc_b2 / s1_8x8_lib / s2_lib are only imported, never edited.

Arbitrary base B_0 (rbmpp npz, default rb8_prod params_00100) with ITS consts json (alpha_1, E_1, w).
  P0  : psi = sgn(B_0)|B_0|, sgn(B_0) = sgn Re[w B_0]                       (gfmc_b2.P1Guide mode 'P0' on B_0)
  X1  : psi = Re[w B_0 u_1], u_1 = 1 + alpha_1 (E_L[B_0] - E_1), complex E_L of B_0, signed, no floor   (mode 'K' on B_0 with B_0's consts)
  psi_k = X1 * t_2 * ... * t_k,  t_j = 1 + d_j(spins, B_0 one-hop ratios)  (TGuide; d_j = s1_8x8_lib.S1Copy net, linear output layer, any sign)
      ratio psi_k(y)/psi_k(x) = [mode K ratio of X1] * T(y)/T(x),  T = prod_j t_j  (TGuide.finish multiplies the K ratio by T(y)/T(x) before the FN split,
      so sign-violating bonds of the SIGNED guide enter d_FN exactly as for K).
  d_j inputs (lr = ln|B_0(z_b)/B_0(z)|, sg = s(z)s(z_b), spins) from the SAME B_0 one-swap lemma call at z that mode K's E_L uses (no extra lemma call).
Target of round k: alpha_k (E_L[psi_{k-1}] - E_k) (linear, signed);  u_k = 1 + that.
"""
import os, sys, json, hashlib, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

PARAMS_DEFAULT = '/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_00100.npz'
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()


def load_consts(path):
    c = json.load(open(path)); return float(c['alpha']), float(c['E']), complex(*c['w'])


def device_line():
    """'device <jax device> gpu <nvidia-smi name>' for the COST lines of every s3 job."""
    import jax, subprocess
    try: gpu = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], capture_output=True, text=True, timeout=20).stdout.strip().replace('\n', '|') or 'none'
    except Exception: gpu = 'none'
    return f'device {jax.devices()[0]} gpu {gpu} host {os.uname().nodename}'


class Base:
    """B_0 = PP2 from an rbmpp npz (any snapshot) + its consts json.  sha256 of both recorded (info())."""
    def __init__(self, params=PARAMS_DEFAULT, consts=None, expect_sha=None):
        import jax; jax.config.update('jax_enable_x64', True)
        import pp2_lemma as PL
        assert consts is not None, 'Base needs the consts json of THIS B_0 (alpha, E, w)'
        self.params_path = os.path.abspath(params); self.consts_path = os.path.abspath(consts)
        self.params_sha = sha(params); self.consts_sha = sha(consts)
        if expect_sha: assert self.params_sha.startswith(expect_sha), f'params sha {self.params_sha[:12]} != {expect_sha}'
        self.p = PL.PP2.from_rbmpp_npz(params); self.alpha, self.E, self.w = load_consts(consts)
        self.lat = self.p.lat; self.N = self.lat.N; self.NB = self.lat.NB
        self.BI = np.asarray(self.lat.BI); self.BJ = np.asarray(self.lat.BJ); self.JB = np.asarray(self.lat.JB, np.float64); self.HW = self.JB / 2.0

    def info(self):
        return dict(params=self.params_path, params_sha256=self.params_sha, consts=self.consts_path, consts_sha256=self.consts_sha, alpha=self.alpha, E=self.E, w=[self.w.real, self.w.imag])


class NetD:
    """d_j(z) = S1Copy net (RatNet8 'lse_lin', float32, output layer linear) on the stored inputs (lr, sg, spins) of B_0 at z."""
    def __init__(self, base, theta_path, chunk=2048):
        import s1_8x8_lib as S1L
        self.net = S1L.S1Copy(theta_path, chunk=chunk, params=base.p, consts=base.consts_path); self.path = os.path.abspath(theta_path); self.sha = sha(theta_path)

    def __call__(self, Z, L, R, inp): return self.net.r_from_inputs(Z, inp[0], inp[1])


class AnalyticD1:
    """KNOWN CASE ONLY: d(z) = alpha (E_L[psi_0](z) - E) with psi_0 = Re[w B_0] (mode K at alpha = 0), E_L[psi_0](z) = diag(z) + sum_b HW_b Re[w e^{i Im L} R_b] / Re[w e^{i Im L}]
    from the B_0 lemma output (L, R) at z.  psi_0 (1 + d) = Re[w B_0] u_1 = mode K at (alpha, E) exactly when Im E_L[B_0] = 0 (B_0 real up to the phase of w)."""
    needs_inputs = False

    def __init__(self, base, alpha, E): self.b = base; self.alpha = float(alpha); self.E = float(E)

    def __call__(self, Z, L, R, inp):
        b = self.b; ph = b.w * np.exp(1j * np.imag(L)); diag = 0.25 * np.sum(b.JB[None, :] * Z[:, b.BI] * Z[:, b.BJ], 1)
        el = diag + np.sum(b.HW[None, :] * np.real(ph[:, None] * R), 1) / np.real(ph)
        return self.alpha * (el - self.E)


class ConstD:
    """KNOWN CASE ONLY: d = c everywhere."""
    needs_inputs = False

    def __init__(self, c): self.c = float(c)

    def __call__(self, Z, L, R, inp): return np.full(len(Z), self.c)


def _tguide_cls():
    import grade_hl as H, s1_8x8_lib as S1L

    class TGuide(H.P1GuideRec):
        """psi = X1 * prod_j (1 + d_j); X1 = mode K (Re[w B_0 (1 + alpha (E_L - E))]) with the given (alpha, E, w).  dfuncs: list of callables (Z, L, R, inputs) -> d (K,).
        abs_last: |t| for the LAST factor (pool variational energy with the flip off).  broken (TEST ONLY): 'T_x_only' (T applied at x only), 'wrong_hop' (T(y_b) of the next anti-aligned bond of the row).
        Stashed after every amp() call: _L, _E (complex E_L[B_0]), _T (K,), _dvals (K, n_d).  max_abs_d per factor."""
        def __init__(self, base, dfuncs=(), alpha=None, E=None, abs_last=False, broken_t=None, need_inputs=False, **kw):
            al = base.alpha if alpha is None else float(alpha); EE = base.E if E is None else float(E)
            super().__init__(base.p, al, EE, base.w, mode='K', dtype='f64', precision='f64', **kw)
            self.base = base; self.need_inputs = bool(need_inputs); self.dfuncs = list(dfuncs); self.abs_last = bool(abs_last); self.broken_t = broken_t; self.m1 = None
            self.max_abs_d = np.zeros(len(self.dfuncs)); self.n_t_neg_x = 0; self.n_x_rows_t = 0; self.sec_d = 0.0; self.last_inputs = None

        def inputs(self, Z, L, R):
            if self.m1 is None: self.m1 = S1L.M1SignLocal(self.base.p, self.base.w)
            lr, sg, _ = S1L.inputs_from_lemma(Z, np.asarray(L), np.asarray(R), self.m1); return lr, sg

        def amp(self, Z, pre=None):
            L, R, _ = self._run(Z, 'lem', 3, pre); Zf = np.asarray(Z, np.float64); b = self.base
            E = 0.25 * np.sum(b.JB[None, :] * Zf[:, b.BI] * Zf[:, b.BJ], 1) + np.asarray(R) @ b.HW     # complex E_L[B_0] (gfmc_b2 el_c)
            t0 = time.time(); T = np.ones(len(Z)); dv = np.zeros((len(Z), len(self.dfuncs)))
            if self.need_inputs and not any(getattr(f, 'needs_inputs', True) for f in self.dfuncs): self.last_inputs = self.inputs(Zf, L, R)
            if self.dfuncs:
                inp = self.inputs(Zf, L, R) if any(getattr(f, 'needs_inputs', True) for f in self.dfuncs) else None
                if inp is not None: self.last_inputs = inp
                for j, f in enumerate(self.dfuncs):
                    d = np.asarray(f(Zf, L, R, inp), np.float64); dv[:, j] = d; t = 1.0 + d
                    if self.abs_last and j == len(self.dfuncs) - 1: t = np.abs(t)
                    T = T * t
                self.max_abs_d = np.maximum(self.max_abs_d, np.max(np.abs(dv), 0)) if len(Z) else self.max_abs_d
            self.sec_d += time.time() - t0; self._L, self._R, self._E, self._T, self._dvals = L, R, E, T, dv; self._lx = L
            return L, E

        def x_values(self, B):
            """sign and ln|psi/B_0| of the first B rows of the last amp() call (the walker / pool rows x): psi = Re[w e^{i Im L} f] |B_0| T."""
            L, E, T = self._L[:B], self._E[:B], self._T[:B]; f = 1.0 + self.alpha * (E - self.E); cx = np.real(self.base.w * np.exp(1j * np.imag(L)) * f) * T
            sB = np.where(np.real(self.base.w * np.exp(1j * np.imag(L))) >= 0, 1.0, -1.0)
            with np.errstate(divide='ignore'): return np.where(cx >= 0, 1.0, -1.0), np.log(np.abs(cx)), sB, np.real(f), T

        def finish(self, X, anti, wi, bi, rr):
            B = X.shape[0]; T = self._T; Tx = T[:B]; Ty = T[B:]
            assert len(Ty) == len(wi), (len(Ty), len(wi))
            self.n_x_rows_t += B; self.n_t_neg_x += int(np.sum(Tx < 0))
            if self.broken_t == 'T_x_only': Ty = np.ones_like(Ty)
            if self.broken_t == 'wrong_hop':
                starts = np.r_[0, np.nonzero(np.diff(wi))[0] + 1]; cnt = np.diff(np.r_[starts, wi.size]); Ty = Ty.copy()
                for s_, c_ in zip(starts, cnt): Ty[s_:s_ + c_] = np.roll(Ty[s_:s_ + c_], 1)
            rr = rr * Ty / Tx[wi]
            if not (np.all(np.isfinite(rr))): raise FloatingPointError('TGuide: non-finite ratio (t = 0 at x?)')
            return super().finish(X, anti, wi, bi, rr)

        def stats(self):
            s = super().stats(); s.update(n_d=len(self.dfuncs), max_abs_d=self.max_abs_d.tolist(), n_x_rows_t=int(self.n_x_rows_t), n_t_neg_x=int(self.n_t_neg_x), sec_d=float(self.sec_d), abs_last=self.abs_last); return s
    return TGuide


_TG = [None]


def TGuide(*a, **k):
    if _TG[0] is None: _TG[0] = _tguide_cls()
    return _TG[0](*a, **k)


def make_guide(kind, base, thetas=(), wchunk=256, ratios='twoswap', eval_path='dedup', tswc=32, audit=2, audit_tol=1e-11, rec=True, dfuncs=None, **tkw):
    """kind 'P0' | 'X1' (mode K on B_0, plain P1Guide(Rec)) | 'E1' (mode E1: sgn(B_0)|B_0||u_1|, flip off) | 'T' (TGuide: X1 x prod (1 + d_j), d_j from theta files and/or dfuncs).  Returns (guide, info)."""
    import gfmc_b2 as G2, grade_hl as H
    cls = H.P1GuideRec if rec else G2.P1Guide
    kw = dict(chunk=wchunk, ratios=ratios, eval_path=eval_path, tswc=tswc, audit=audit, audit_tol=audit_tol)
    inf = dict(kind=kind, ratios=ratios, eval_path=eval_path, tswc=tswc, audit=audit, audit_tol=audit_tol, **base.info())
    if kind == 'P0': g = cls(base.p, base.alpha, base.E, base.w, dtype='f64', mode='P0', precision='f64', **kw)
    elif kind == 'X1': g = cls(base.p, base.alpha, base.E, base.w, dtype='f64', mode='K', precision='f64', **kw)
    elif kind == 'E1': g = cls(base.p, base.alpha, base.E, base.w, dtype='f64', mode='E1', precision='f64', **kw)      # flip off: sgn(B_0)|B_0||u_1| (STORAGE amendment 5: round 1 graded with and without the flip)
    elif kind == 'T':
        fs = [NetD(base, t) for t in thetas] + list(dfuncs or []); g = TGuide(base, fs, **tkw, **kw)
        inf.update(thetas=[os.path.abspath(t) for t in thetas], thetas_sha256=[sha(t) for t in thetas], n_dfuncs_extra=len(dfuncs or []), **{k: v for k, v in tkw.items() if k in ('abs_last', 'alpha', 'E', 'broken_t', 'need_inputs')})
    else: raise ValueError(kind)
    return g, inf


def el_of_guide(g, X):
    """walker local energy E_L = d_FN - sum rate = diag + sum_b K_b psi(y_b)/psi(x) (gfmc_fn_lib.GFMC.refresh) of guide g at the rows X (B, N) +-1."""
    X = np.where(np.asarray(X) > 0, 1, -1).astype(np.int8); rate, d = g.rows(X); return d - rate.sum(1)


def install_monitor(g):
    """the round-2 targets' audit monitor (s2_lib.Builder8._install_monitor: per call raw / post-repair audit error and the redone walkers, in g._mon) on any two-swap P1Guide."""
    import s2_lib
    b = s2_lib.Builder8.__new__(s2_lib.Builder8); b.g = g; b._install_monitor(); return g


def eval_rows(g, X, twin=None, recheck_left=0):
    """THE target builder of every round (s3_targets.py and known case c): one chunk of pool rows X (B, 64) through TGuide g (ratios twoswap: one two-swap pass at x, endpoints from r2/r1,
    guard audit with the s2 monitor installed by install_monitor).  E_L[psi](x) = diag + sum_b K_b psi(y_b)/psi(x) from g.rows (the walker's own E_L), plus sign / amplitude of psi at x.
    twin: the same guide on the one-swap path; repaired walkers (two-swap guard misses) are recomputed on it (up to recheck_left rows) and must agree to 1e-9 relative.
    Returns (dict(EL, sgn_rel = sgn(psi) sgn(B_0), lnpsi_rel = ln|psi/B_0|, f1 = Re u_1, T, lnBre, nanti), mon dict(raw, n_bad, post, recheck_rel))."""
    X = np.where(np.asarray(X) > 0, 1, -1).astype(np.int8); B = len(X); g.max_audit_err = 0.0; g._mon = None
    rate, d = g.rows(X); EL = d - rate.sum(1); sg, lnrel, sB, f1, T = g.x_values(B)
    anti = X[:, g.BI] != X[:, g.BJ]
    out = dict(EL=EL, sgn_rel=sg * sB, lnpsi_rel=lnrel, f1=f1, T=T, lnBre=np.real(g._L[:B]).astype(np.float64), nanti=anti.sum(1).astype(np.int16))
    mon = g._mon or dict(raw=0.0, n_bad=0, post=0.0, bad_idx=np.zeros(0, int), B=B); mon = dict(mon); mon['recheck_rel'] = []
    if twin is not None and mon['n_bad'] and recheck_left > 0:
        bi_ = np.asarray(mon['bad_idx'])[:recheck_left]; ref = el_of_guide(twin, X[bi_]); mon['recheck_rel'] = (np.abs(EL[bi_] - ref) / np.maximum(1.0, np.abs(ref))).tolist()
    return out, mon


def inputs_at_x(g, B):
    """(lr, sg) stored d-net inputs of the first B rows of the last amp() call (B_0's own sign rule), for the fit."""
    if g.last_inputs is not None: return g.last_inputs[0][:B], g.last_inputs[1][:B]
    raise RuntimeError('inputs_at_x: guide has no d-net (pass need_inputs=True to make_guide kind T)')


def step_k(EL, alpha_k, E_k):
    """target a_k = alpha_k (E_L[psi_{k-1}] - E_k) (the linear signed residual of d_k) and u_k = 1 + a_k."""
    a = float(alpha_k) * (np.asarray(EL, np.float64) - float(E_k)); return a, 1.0 + a


# ------------------------------------------------------------------------------------------ theta helpers (known cases, off-pool broken version)
def _model():
    import s1_8x8_lib as S1L, jax.numpy as jnp
    return S1L.RatNet8(dt=jnp.float32)


def theta_tree(theta_flat):
    import s1_8x8_lib as S1L, jax.numpy as jnp
    flat, unravel = S1L.init_flat(_model(), 0); th = np.asarray(theta_flat, np.float32).reshape(-1); assert th.size == flat.size
    return dict(unravel(jnp.asarray(th))), unravel


def flat_of(tree):
    from jax.flatten_util import ravel_pytree
    return np.asarray(ravel_pytree(tree)[0], np.float32)


def zero_theta(net_seed=8000):
    """the fit's starting point: RatNet8 init(net_seed), output layer zero (d == 0 exactly)."""
    import s1_8x8_lib as S1L
    flat, _ = S1L.init_flat(_model(), net_seed); return np.asarray(flat, np.float32)


def out_layer_name(tree):
    ds = sorted([k for k in tree if k.startswith('Dense_')], key=lambda s: int(s.split('_')[1])); return ds[-1]


def const_theta(c, net_seed=8000):
    import jax.numpy as jnp
    tree, _ = theta_tree(zero_theta(net_seed)); k = out_layer_name(tree); o = dict(tree[k]); o['bias'] = jnp.full_like(o['bias'], c); tree[k] = o; return flat_of(tree)


def scale_one_weight(theta_flat, factor=100.0, layer=None):
    """BROKEN version of a fitted net (off-pool known case): the largest-|w| entry of one kernel (default: the output layer) multiplied by factor."""
    import jax.numpy as jnp
    tree, _ = theta_tree(theta_flat); k = layer or out_layer_name(tree); o = dict(tree[k]); K = np.asarray(o['kernel']).copy(); i = np.unravel_index(np.argmax(np.abs(K)), K.shape)
    K[i] *= factor; o['kernel'] = jnp.asarray(K); tree[k] = o; return flat_of(tree), dict(layer=k, index=[int(q) for q in i], value=float(K[i]))
