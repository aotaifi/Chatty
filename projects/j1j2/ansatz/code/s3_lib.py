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
    """B_0 = PP2 from an rbmpp npz (any snapshot) + its consts json.  sha256 of both recorded (info()).
    proj (2026-12-10, symK_8x8): None = the projection stored in the npz (unchanged default); 'translations' | 'full' (8 L^2 x flip = 1024 images at 8x8,
    the same parameters fully point-group projected: PK) | 'full_permbroken' (BROKEN, test only) override it; nothing else changes."""
    def __init__(self, params=PARAMS_DEFAULT, consts=None, expect_sha=None, proj=None):
        import jax; jax.config.update('jax_enable_x64', True)
        import pp2_lemma as PL
        assert consts is not None, 'Base needs the consts json of THIS B_0 (alpha, E, w)'
        self.params_path = os.path.abspath(params); self.consts_path = os.path.abspath(consts)
        self.params_sha = sha(params); self.consts_sha = sha(consts)
        if expect_sha: assert self.params_sha.startswith(expect_sha), f'params sha {self.params_sha[:12]} != {expect_sha}'
        self.p = PL.PP2.from_rbmpp_npz(params, proj=proj); self.proj_override = proj; self.alpha, self.E, self.w = load_consts(consts)
        self.lat = self.p.lat; self.N = self.lat.N; self.NB = self.lat.NB
        self.BI = np.asarray(self.lat.BI); self.BJ = np.asarray(self.lat.BJ); self.JB = np.asarray(self.lat.JB, np.float64); self.HW = self.JB / 2.0

    def info(self):
        return dict(params=self.params_path, params_sha256=self.params_sha, consts=self.consts_path, consts_sha256=self.consts_sha, alpha=self.alpha, E=self.E, w=[self.w.real, self.w.imag],
                    proj=self.p.proj, proj_override=self.proj_override, n_images=int(self.lat.nI))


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


def make_guide(kind, base, thetas=(), wchunk=256, ratios='twoswap', eval_path='dedup', tswc=32, audit=2, audit_tol=1e-11, rec=True, dfuncs=None, msign='marshall', mk_alpha=None, mk_E=None, **tkw):
    """kind 'P0' | 'X1' (mode K on B_0, plain P1Guide(Rec)) | 'E1' (mode E1: sgn(B_0)|B_0||u_1|, flip off) | 'T' (TGuide: X1 x prod (1 + d_j), d_j from theta files and/or dfuncs)
    | 'M0' (bad-sign start m |B_0|, m = Marshall; docs/designs/2026-12-08_bad_sign_start_8x8.md) | 'MK' (M0 x u, u = 1 + alpha (E_L[M0] - E) signed; alpha, E from base's consts json
    (the consts of M0, w unused) unless mk_alpha / mk_E are given; mk_alpha = 0 is M0 with E_L[M0] at every endpoint).  msign: gfmc_b2.P1Guide M0/MK sign ('B' known case, 'wrong' broken).  Returns (guide, info)."""
    import gfmc_b2 as G2, grade_hl as H
    cls = H.P1GuideRec if rec else G2.P1Guide
    kw = dict(chunk=wchunk, ratios=ratios, eval_path=eval_path, tswc=tswc, audit=audit, audit_tol=audit_tol)
    inf = dict(kind=kind, ratios=ratios, eval_path=eval_path, tswc=tswc, audit=audit, audit_tol=audit_tol, **base.info())
    if kind == 'P0': g = cls(base.p, base.alpha, base.E, base.w, dtype='f64', mode='P0', precision='f64', **kw)
    elif kind == 'X1': g = cls(base.p, base.alpha, base.E, base.w, dtype='f64', mode='K', precision='f64', **kw)
    elif kind == 'E1': g = cls(base.p, base.alpha, base.E, base.w, dtype='f64', mode='E1', precision='f64', **kw)      # flip off: sgn(B_0)|B_0||u_1| (STORAGE amendment 5: round 1 graded with and without the flip)
    elif kind in ('M0', 'MK'):
        al = base.alpha if mk_alpha is None else float(mk_alpha); EE = base.E if mk_E is None else float(mk_E)
        g = cls(base.p, al, EE, base.w, dtype='f64', mode=kind, precision='f64', msign=msign, **kw); inf.update(msign=msign, alpha_used=al, E_used=EE)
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
    out = dict(EL=EL, sgn_rel=sg * sB, lnpsi_rel=lnrel, f1=f1, T=T, lnBre=np.real(g._L[:B]).astype(np.float64), nanti=anti.sum(1).astype(np.int16), sgn_psi=sg)
    mon = g._mon or dict(raw=0.0, n_bad=0, post=0.0, bad_idx=np.zeros(0, int), B=B); mon = dict(mon); mon['recheck_rel'] = []
    if twin is not None and mon['n_bad'] and recheck_left > 0:
        bi_ = np.asarray(mon['bad_idx'])[:recheck_left]; ref = el_of_guide(twin, X[bi_]); mon['recheck_rel'] = (np.abs(EL[bi_] - ref) / np.maximum(1.0, np.abs(ref))).tolist()
    return out, mon


def eval_rows_m0(g, X, twin=None, recheck_left=0):
    """eval_rows for M0 = m |B_0| (bad-sign start): g = make_guide('MK', base, mk_alpha=0, ratios='twoswap') with install_monitor.  E_L[M0](x) = walker E_L (diag + sum_b K_b psi(y_b)/psi(x)),
    nbEL = sum_b HW_b q_b E_L[M0](y_b) with q_b = m(x) m(y_b) |B_0(y_b)/B_0(x)| and E_L[M0](y_b) from the same two-swap pass (g._mk), diag = H_xx, sgn_psi = m(x), sgn_rel = m(x) sgn Re[w e^{i Im lnB_0(x)}],
    elchk = |walker E_L - stashed E_L[M0](x)|.  twin: one-swap MK alpha = 0 guide for the repaired-walker recheck (as eval_rows)."""
    X = np.where(np.asarray(X) > 0, 1, -1).astype(np.int8); B = len(X); g.max_audit_err = 0.0; g._mon = None
    rate, d = g.rows(X); EL = d - rate.sum(1); Ex, Ey, wi, bi, q = g._mk; lx = g._lx_mk; m = g._s[:B]
    nb = np.bincount(wi, weights=g.lat.HW[bi] * q * Ey, minlength=B); sB = np.where(np.real(g.w * np.exp(1j * np.imag(lx))) >= 0, 1.0, -1.0)
    anti = X[:, g.BI] != X[:, g.BJ]
    out = dict(EL=EL, nbEL=nb, diag=diag_of(X, g.BI, g.BJ, g.JB), sgn_psi=m.astype(np.int8), sgn_rel=(m * sB).astype(np.int8), lnBre=np.real(lx).astype(np.float64), nanti=anti.sum(1).astype(np.int16), elchk=np.abs(EL - Ex[:B]))
    mon = g._mon or dict(raw=0.0, n_bad=0, post=0.0, bad_idx=np.zeros(0, int), B=B); mon = dict(mon); mon['recheck_rel'] = []
    if twin is not None and mon['n_bad'] and recheck_left > 0:
        bi_ = np.asarray(mon['bad_idx'])[:recheck_left]; ref = el_of_guide(twin, X[bi_]); mon['recheck_rel'] = (np.abs(EL[bi_] - ref) / np.maximum(1.0, np.abs(ref))).tolist()
    return out, mon


def m0_moment_terms(EL, nbEL, Hxx, E_ref, broken=None):
    """vmc_moments.py sums per Born row of a REAL guide v (here M0, sign m, |v| = |B_0| = sqrt of the Born weight), divided by m(x) where it appears linearly:
    (vt^2, vt h1', h1'^2, h1' h2', h2'^2, vt h2') with vt = 1, h1' = E_L - E_ref, h2' = (H^2 v)'(x)/v(x) = (H_xx - E_ref)(E_L - E_ref) + nbEL - E_ref (E_L - H_xx),
    nbEL = sum_{y != x} H_xy v(y)/v(x) E_L(y).  broken (TEST ONLY): 'no_eref_nb' drops the - E_ref (E_L - H_xx) term."""
    EL = np.asarray(EL, np.float64); e1 = EL - E_ref
    h2 = (Hxx - E_ref) * e1 + nbEL - (0.0 if broken == 'no_eref_nb' else E_ref * (EL - Hxx))
    return np.stack([np.ones_like(e1), e1, e1 ** 2, e1 * h2, h2 ** 2, h2], 1)


def inputs_at_x(g, B):
    """(lr, sg) stored d-net inputs of the first B rows of the last amp() call (B_0's own sign rule), for the fit."""
    if g.last_inputs is not None: return g.last_inputs[0][:B], g.last_inputs[1][:B]
    raise RuntimeError('inputs_at_x: guide has no d-net (pass need_inputs=True to make_guide kind T)')


def step_k(EL, alpha_k, E_k):
    """target a_k = alpha_k (E_L[psi_{k-1}] - E_k) (the linear signed residual of d_k) and u_k = 1 + a_k."""
    a = float(alpha_k) * (np.asarray(EL, np.float64) - float(E_k)); return a, 1.0 + a


# ------------------------------------------------------------------------------------------ neighbour-sum sign, rounds k >= 2 (STORAGE 'POOR-START STORED LOOP' AMENDMENT 6)
# Absolute form (docs/theory/checks/2026-12-07_neighbour_sum_REVIEW.md item 2 / 4b): S_k(x) = sgn(-sum_{y != x} H_xy psi_{k-1}(y)) = -sgn(psi_{k-1}(x)) sgn(E_L[psi_{k-1}](x) - H_xx),
# so the flip relative to psi_{k-1} is s_flip = S_k / sgn(psi_{k-1}) = -1 iff B(x) = E_L(x) - H_xx > 0 (the row's own sign drops out). Exact tie B = 0: s_flip = +1 (no flip), counted.
# All functions here are pure numpy (no jax): the 6x6 known case (s3_nsum_known6.py) calls the same code on the exact tables.
def diag_of(X, BI, BJ, JB):
    """H_xx = 1/4 sum_b J_b s_i s_j for rows X (B, N) +-1 (the same expression as TGuide.amp / gfmc_b2 el_c)."""
    Z = np.asarray(X, np.float64); return 0.25 * np.sum(np.asarray(JB, np.float64)[None, :] * Z[:, BI] * Z[:, BJ], 1)


def nsum_flip(EL, Hxx):
    """(s_flip int8 in {+1,-1}, B = E_L - H_xx, n_ties).  s_flip = -1 iff B > 0 (flip relative to psi_{k-1}); B == 0 exactly -> +1, counted; non-finite B -> +1, counted separately by the caller."""
    B = np.asarray(EL, np.float64) - np.asarray(Hxx, np.float64)
    return np.where(B > 0, -1, 1).astype(np.int8), B, int(np.sum(B == 0))


def nsum_targets(EL, Hxx, alpha_k, E_k):
    """All three stored-factor targets of round k from one E_L pass (t_k = 1 + d_k; d_k is fitted to these):
      lanczos  = u_k - 1 = alpha_k (E_L - E_k)          (current behaviour, identical to step_k's a)
      nsum_on  = s_flip |u_k| - 1                         (flip-on arm: sign of the factor = neighbour-sum flip relative to psi_{k-1})
      nsum_off = |u_k| - 1                                (flip-off arm: sign of psi_{k-1} kept)
    plus s_flip, B, n_ties and n_u_neg."""
    a, u = step_k(EL, alpha_k, E_k); s, B, ties = nsum_flip(EL, Hxx); au = np.abs(u)
    return dict(lanczos=a, nsum_on=s.astype(np.float64) * au - 1.0, nsum_off=au - 1.0, s_flip=s, B=B, n_ties=ties, n_u_neg=int(np.sum(u < 0)), u=u)


def pair_terms_words(words, lnpsi, sgn, rows_mask, F, BI, BJ, HW, chunk=4096):
    """Neighbour terms of the pool rows where rows_mask is set (8x8 / 10x10 words: bit s set iff sigma_s = +1; uint64, so N <= 64).
    For row x and each anti-aligned bond b, y_b = x with sites BI_b, BJ_b swapped; y_b is 'held' if its word is among `words` (the rows evaluated).
    psi(y)/psi(x) = sgn_y sgn_x exp(lnpsi_y - lnpsi_x) from the pool's own values.  Returns per row (zeros where rows_mask is off):
      C_in   = sum_{b: y_b held, F[y_b]} HW_b psi(y_b)/psi(x)   (the in-set bond term of the flip-set energy change)
      C_held = sum_{b: y_b held} HW_b psi(y_b)/psi(x)          (equals B = E_L - H_xx on rows whose neighbours are all held: closure diagnostic)
      n_bond (anti-aligned bonds), n_held, n_held_F."""
    words = np.asarray(words, np.uint64); n = len(words); order = np.argsort(words, kind='stable'); ws = words[order]
    BI = np.asarray(BI, np.uint64); BJ = np.asarray(BJ, np.uint64); HW = np.asarray(HW, np.float64); one = np.uint64(1)
    mask_b = (one << BI) | (one << BJ); F = np.asarray(F, bool); lnpsi = np.asarray(lnpsi, np.float64); sgn = np.asarray(sgn, np.float64)
    out = dict(C_in=np.zeros(n), C_held=np.zeros(n), n_bond=np.zeros(n, np.int32), n_held=np.zeros(n, np.int32), n_held_F=np.zeros(n, np.int32))
    idx_all = np.nonzero(np.asarray(rows_mask, bool))[0]
    for i0 in range(0, len(idx_all), chunk):
        ix = idx_all[i0:i0 + chunk]; w = words[ix]
        anti = ((w[:, None] >> BI[None, :]) & one) != ((w[:, None] >> BJ[None, :]) & one)
        yw = w[:, None] ^ mask_b[None, :]; pos = np.minimum(np.searchsorted(ws, yw), n - 1); j = order[pos]
        held = anti & (ws[pos] == yw)
        with np.errstate(over='ignore', invalid='ignore'):
            ratio = np.where(held, sgn[j] * sgn[ix][:, None] * np.exp(np.where(held, lnpsi[j] - lnpsi[ix][:, None], 0.0)), 0.0)
        term = HW[None, :] * ratio; inF = held & F[j]
        out['C_in'][ix] = np.sum(np.where(inF, term, 0.0), 1); out['C_held'][ix] = np.sum(term, 1)
        out['n_bond'][ix] = anti.sum(1); out['n_held'][ix] = held.sum(1); out['n_held_F'][ix] = inF.sum(1)
    return out


def flipset_dE(W, B, F, C_in, N, n_held_F=None, n_held=None, n_bond=None, nblk=50, drop_pair=False):
    """Pool estimate of the energy change of flipping the whole set F of psi (= psi_{k-1}) at once, exact algebra (review, 'Simultaneous flips'):
      dE <psi|psi> = -4 sum_{x in F} psi_x sum_{y not in F} H_xy psi_y = -4 sum_{x in F} |psi_x|^2 (B(x) - C_in(x)),
      B(x) = E_L(x) - H_xx (sign-aware neighbour sum / psi_x), C_in(x) = the part of it from neighbours y in F (held by the pool).
    Born-weighted: dE = sum_x W_x g_x / sum_x W_x, g = -4 1_F (B - C_in); single-flip sum (R1a) dE_1 uses g_1 = -4 1_F B; pair = dE - dE_1 = +4 sum_F W C_in.
    W: Born weights of psi on the rows (any normalisation, self-normalised here).  Errors: delete-one-block jackknife over nblk contiguous row blocks of the ratio estimator.
    drop_pair (BROKEN version, known case b): returns dE = dE_1.  Energies are per lattice (H as given) and per site (/N).  Rows with non-finite B are left out of F (counted)."""
    W = np.asarray(W, np.float64); B = np.asarray(B, np.float64); fin = np.isfinite(B); F = np.asarray(F, bool) & fin; C_in = np.asarray(C_in, np.float64)
    g1 = np.where(F, -4.0 * np.where(fin, B, 0.0), 0.0); gp = np.where(F, 4.0 * C_in, 0.0); gF = F.astype(np.float64)
    if drop_pair: gp = np.zeros_like(gp)
    n = len(W); nb = max(2, min(nblk, n)); edges = np.linspace(0, n, nb + 1).astype(int)
    def jk(g):
        sw = np.add.reduceat(W, edges[:-1]); sg = np.add.reduceat(W * g, edges[:-1]); est = sg.sum() / sw.sum()
        loo = (sg.sum() - sg) / (sw.sum() - sw); return float(est), float(np.sqrt((nb - 1) / nb * np.sum((loo - loo.mean()) ** 2)))
    e1, s1 = jk(g1); ep, sp_ = jk(gp); et, st = jk(g1 + gp); bw, sbw = jk(gF)
    nF = int(F.sum()); r = dict(dE=et, dE_err=st, dE_site=et / N, dE_site_err=st / N, dE_1=e1, dE_1_err=s1, dE_1_site=e1 / N, dE_1_site_err=s1 / N, dE_pair=ep, dE_pair_err=sp_,
                                 dE_pair_site=ep / N, dE_pair_site_err=sp_ / N, born_w_F=bw, born_w_F_err=sbw, n_F=nF, n_rows=n, n_nonfinite_B=int((~fin).sum()), nblk=nb, drop_pair=bool(drop_pair),
                                 positive_2sigma=bool(et > 2.0 * st and et > 0))
    if n_held_F is not None:
        hf = np.asarray(n_held_F) > 0; WF = W[F].sum()
        r.update(n_F_with_flipped_nbr=int((F & hf).sum()), share_F_rows_with_flipped_nbr=float((F & hf).sum() / max(1, nF)), born_share_F_with_flipped_nbr=float(W[F & hf].sum() / WF) if WF > 0 else None)
    if n_held is not None and n_bond is not None:
        r.update(bond_coverage_F=float(np.asarray(n_held)[F].sum() / max(1, np.asarray(n_bond)[F].sum())), n_flipped_bonds_held=int(np.asarray(n_held_F)[F].sum()) if n_held_F is not None else None)
    return r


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
