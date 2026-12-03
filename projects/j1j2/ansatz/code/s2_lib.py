"""s2_lib.py: ROUND-2 TARGET BUILDER of the base-input copy class (STORAGE_PROBLEM.md 'EXPERIMENT 1, ROUND-2 GATE FROM M1 (BASE-INPUT CLASS): REGISTERED').

psi_1 = s |B_0| exp(r_1(x)),  r_1 = RatNet(spins, B_0 one-hop ratios of x) (the stage-1 S1 copy, fit_lin_s1 theta);  s = sgn(M1).
E_L[psi_1](x) = diag(x) + sum_b H_b psi_1(y_b)/psi_1(x),   psi_1(y)/psi_1(x) = s(x) s(y) |B_0(y)/B_0(x)| exp(r_1(y) - r_1(x)).
r_1(y_b) needs B_0 one hop out of y_b, i.e. B_0 two hops out of x (one two-swap lemma pass at x on 8x8; a second neighbour-table hop at 6x6).
Round-2 log step: u_2 = 1 + alpha_2 (E_L[psi_1] - E_2),  target c_2 = ln|psi_2/B_0| = r_1(x) + ln|u_2(x)|.

THE ONE SHARED CODE PATH (el_from_r): given, for every row x and every anti-aligned bond b (pairs wi, bi), the sign product s(x)s(y_b), ln|B_0(y_b)/B_0(x)| and r_1 at x and at y_b,
it returns E_L[psi_1].  Two front-ends feed it:
  Builder8  (8x8): gfmc_b2.P1Guide in mode 'S1' on the two-swap f64 path (the grader's own evaluator: the very ratios psi_1(y)/psi_1(x) the walker uses), words -> (lnB, r, sign) at x and every y_b.
  Builder6  (6x6): orbit tables (nb, TAB0 = ln|A_0|, s2) + ratnet_lib 'lse_lin' net; x's features from nb[x], y_b's features from nb[y_b] (the second hop).
Exact reference at 6x6 (s2_known_6x6.py): the full psi_1 table T = TAB0 + r over all orbits, E_L from T by lookups at nb[x] only.
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)


def el_from_r(diag, hw_bond, wi, bi, sgn_xy, lnrho, r_x, r_y, B):
    """E_L[psi_1] (B,) float64.  diag (B,) diagonal of H at x; hw_bond (NB,) H_b = J_b/2; wi, bi (n,) row and bond index of every anti-aligned (x, b) pair;
    sgn_xy (n,) s(x) s(y_b); lnrho (n,) ln|B_0(y_b)/B_0(x)|; r_x (B,), r_y (n,) the copy's log factor at x and at y_b.  psi_1(y)/psi_1(x) = sgn_xy exp(lnrho + r_y - r_x)."""
    rr = np.asarray(sgn_xy, np.float64) * np.exp(np.asarray(lnrho, np.float64) + np.asarray(r_y, np.float64) - np.asarray(r_x, np.float64)[wi])
    return np.asarray(diag, np.float64) + np.bincount(wi, weights=np.asarray(hw_bond, np.float64)[bi] * rr, minlength=B)


def round2_step(EL, r_x, alpha2, E2):
    """u_2 = 1 + alpha_2 (E_L[psi_1] - E_2), c_2 = r_1 + ln|u_2| (the fit target ln|psi_2/B_0|).  Returns c_2, u_2."""
    u = 1.0 + alpha2 * (np.asarray(EL, np.float64) - E2)
    with np.errstate(divide='ignore'): c = np.asarray(r_x, np.float64) + np.log(np.abs(u))
    return c, u


# ------------------------------------------------------------------------------------------------------------------ 8x8 front-end
class Builder8:
    """E_L[psi_1] on 8x8 configurations from the grader's own guide object (mode S1, theta_1, two-swap f64, --audit 2 --audit_tol 1e-11), so that the targets are E_L of exactly the walker's psi_1.
    eval_rows(X) with X (B, 64) +-1 (int8/float): dict(EL, r_x, lnB_x (Re), n_anti, [rr (n,), wi, bi, sgn, lnrho, r_y]).  oneswap=True: the endpoints from the plain one-swap lemma (slow, independent path, used by the 8x8 check)."""
    def __init__(self, theta1, wchunk=256, tswc=32, audit=2, audit_tol=1e-11, ratios='twoswap', eval_path='dedup', net='r1'):
        import jax; jax.config.update('jax_enable_x64', True)
        import pp2_lemma as PL, gfmc_aug8 as G8, gfmc_b2 as G2, s1_8x8_lib as S1L
        self.PL, self.G2, self.S1L = PL, G2, S1L
        p0 = PL.PP2.from_rbmpp_npz(G8.PROD8); assert G8.sha(G8.PROD8) == G8.PROD8_SHA, 'rb8 params sha mismatch'
        al, E, w = G8.m1_consts()
        self.g = G2.P1Guide(p0, al, E, w, chunk=wchunk, dtype='f64', mode='S1', s1_theta=theta1, s1_consts=G8.M1CONSTS, ratios=ratios, eval_path=eval_path, tswc=tswc, audit=audit, audit_tol=audit_tol, precision='f64')
        g = self.g; self.BI, self.BJ, self.NB = g.BI, g.BJ, g.NB; self.HW = np.asarray(g.lat.HW, np.float64); self.JB = np.asarray(g.lat.JB, np.float64)
        self.n_rows = 0; self.sec = 0.0; self._install_monitor()

    def _install_monitor(self):
        """Replace the guide's f64 two-swap guard (gfmc_b2.P1Guide._audit) by a copy with the SAME arithmetic that also records, per call: raw pre-repair max audit error, number of walkers redone on the one-swap path,
        the POST-repair max audit error (over the audited endpoints of the walkers NOT redone; redone walkers' endpoints are the one-swap values themselves) and which walkers were redone (g._mon)."""
        import types
        def audit_ex(g, B, Y, wi, r1y, ly, Ry):
            n = len(wi); o = np.lexsort((-np.abs(r1y), wi)); ws = wi[o]; first = np.r_[0, np.nonzero(np.diff(ws))[0] + 1]; cnt = np.diff(np.r_[first, n])
            rk = np.arange(n) - np.repeat(first, cnt); pick = o[rk < g.audit]
            def ev(Yr):
                m = len(Yr); pad = (-m) % g.chunk; Yp = np.concatenate([Yr, np.repeat(Yr[:1], pad, 0)]) if pad else Yr
                L_, R_, _ = g._chunks(Yp, g._lem, 3); return L_[:m], R_[:m]
            Lx, Rex = ev(Y[pick]); g.n_audit_evals += len(pick)
            err = np.max(np.abs(Ry[pick] - Rex), 1) / np.maximum(np.max(np.abs(Rex), 1), 1e-300); wbad = np.zeros(B); np.maximum.at(wbad, wi[pick], err)
            g.max_audit_err = max(g.max_audit_err, float(wbad.max())); bad = wbad > g.audit_tol; g.n_fallback_walkers += int(bad.sum())
            rows = np.nonzero(bad[wi])[0]
            if len(rows):
                Lf, Rf = ev(Y[rows]); g.n_fallback_evals += len(rows); Ry = Ry.copy(); ly = ly.copy(); Ry[rows] = Rf; ly[rows] = Lf
            g._mon = dict(raw=float(wbad.max()), n_bad=int(bad.sum()), post=float(wbad[~bad].max()) if (~bad).any() else 0.0, bad_idx=np.nonzero(bad)[0], B=B)
            return ly, Ry
        self.g._audit = types.MethodType(audit_ex, self.g); self.g._mon = None

    def eval_rows(self, X, keep=False, el0=False):
        g = self.g; t0 = time.time(); X = np.asarray(X); X = np.where(X > 0, 1, -1).astype(np.int8); B = X.shape[0]
        s = X.astype(np.float64); anti = X[:, self.BI] != X[:, self.BJ]; wi, bi = np.nonzero(anti)
        Y = s[wi].copy(); q = np.arange(len(wi)); Y[q, self.BI[bi]] = s[wi, self.BJ[bi]]; Y[q, self.BJ[bi]] = s[wi, self.BI[bi]]
        Z = np.concatenate([s, Y])
        pre = g._two_pre(s, anti, wi, bi, Y) if g.ratios == 'twoswap' else None
        l, _ = g.amp(Z, pre)
        EL0 = None
        if el0:                                    # E_L[B_0] (the r == 0 guide) at x and at every y_b from the SAME lemma rows (s1_8x8_lib.inputs_from_lemma, stage 1's formula): control variate of s2_consts
            assert pre is not None; lr_, sg_, _ = self.S1L.inputs_from_lemma(Z, np.asarray(l), np.asarray(pre[1]), g.s1.m1); EL0 = self.S1L.c1_from_inputs(lr_, sg_, self.S1L.D0_of(Z), 1.0, 0.0)[1]
        lx, ly = np.asarray(l[:B]), np.asarray(l[B:]); sg = np.asarray(g._s); rr_ = np.asarray(g._r)
        rx, ry = rr_[:B], rr_[B:]; sgn = sg[B:] * sg[:B][wi]; lnrho = ly.real - lx.real[wi]
        diag = 0.25 * np.sum(self.JB[None, :] * s[:, self.BI] * s[:, self.BJ], 1)
        EL = el_from_r(diag, self.HW, wi, bi, sgn, lnrho, rx, ry, B)
        self.n_rows += B; self.sec += time.time() - t0
        out = dict(EL=EL, r_x=rx.astype(np.float64), lnB_x=lx.real.astype(np.float64), n_anti=anti.sum(1).astype(np.int16), diag=diag)
        if el0: out.update(EL0=EL0[:B], EL0_y=EL0[B:])
        if keep: out.update(wi=wi, bi=bi, sgn=sgn, lnrho=lnrho, r_y=ry, Y=Y)
        return out

    def stats(self):
        g = self.g; return dict(n_rows=self.n_rows, sec=self.sec, n_fallback_walkers=g.n_fallback_walkers, n_guarded=getattr(g, 'n_guarded', 0), max_audit_err=g.max_audit_err, s1_time=g.s1_time, sec_two=g.sec_two)


# ------------------------------------------------------------------------------------------------------------------ 6x6 front-end
class Builder6:
    """6x6 front-end on the orbit tables.  reps (D,) uint64, TAB0 (D,) float64, s2 (D,) +-1, nb (D, 144) int32-like accessor (np.ndarray or ratnet_lib.NbMM), theta (flat float32/64 lin_s1 parameters, net_seed 8000 + seed),
    dtype jnp.float64 (known case, 1e-9) or jnp.float32 (production net dtype)."""
    def __init__(self, reps, TAB0, s2, nb, theta, dtype=None, seed_init=8001, batch=2048):
        import jax; jax.config.update('jax_enable_x64', True)
        import jax.numpy as jnp, ratnet_lib as RN
        self.RN = RN; self.jnp = jnp; dtype = jnp.float64 if dtype is None else dtype; self.nb = nb; self.batch = int(batch)
        self.core = RN.RatCore(jnp.asarray(reps), jnp.asarray(TAB0, jnp.float64), jnp.asarray(s2, jnp.float32), nb, spin_mode='sym', rho_lin=True, rho_cap=20.0, rho_scale=1.0, pool='lse_lin', dtype=dtype)
        flat = self.core.init_params(seed_init); th = np.asarray(theta).reshape(-1); assert th.size == flat.size, (th.size, flat.size)
        self.theta = jnp.asarray(th, dtype); self.TAB0 = np.asarray(TAB0, np.float64); self.s2 = np.asarray(s2, np.float64)
        self.HW = RN.HW; self.JW = RN.JW

    def r_of(self, idx, nbrows=None):
        """r_1 (float64) at orbit indices idx, features from nb[idx] (nbrows: those rows, if already gathered).  Chunked, last chunk padded."""
        jnp = self.jnp; idx = np.asarray(idx); out = np.empty(idx.size, np.float64); ch = self.batch
        nbr = self.nb[idx] if nbrows is None else nbrows
        for i in range(0, idx.size, ch):
            q = idx[i:i + ch]; m = q.size; nq = nbr[i:i + ch]
            if m < ch: q = np.concatenate([q, np.repeat(q[:1], ch - m)]); nq = np.concatenate([nq, np.repeat(nq[:1], ch - m, 0)])
            out[i:i + m] = np.asarray(self.core.r_jit(self.theta, jnp.asarray(q.astype(np.int32)), jnp.asarray(np.asarray(nq, np.int32))), np.float64)[:m]
        return out

    def eval_rows(self, idx, keep=False, broken=None):
        """E_L[psi_1] at the orbit indices idx.  broken: None | 'no_net' (psi_1 -> B_0: r_x = r_y = 0) | 'wrong_hop' (r_y of the NEXT valid bond of the row instead of y_b)."""
        t0 = time.time(); idx = np.asarray(idx); B = idx.size; nbx = np.asarray(self.nb[idx]); valid = nbx >= 0; wi, bi = np.nonzero(valid); y = nbx[wi, bi].astype(np.int64)
        rx = self.r_of(idx, nbx); ry = self.r_of(y)                                               # the second hop: features of y_b from nb[y_b]
        if broken == 'no_net': rx = np.zeros_like(rx); ry = np.zeros_like(ry)
        if broken == 'wrong_hop':
            ry = ry.copy(); starts = np.r_[0, np.nonzero(np.diff(wi))[0] + 1]; cnt = np.diff(np.r_[starts, wi.size]); rolled = np.empty_like(ry)
            for s_, c_ in zip(starts, cnt): rolled[s_:s_ + c_] = np.roll(ry[s_:s_ + c_], 1)
            ry = rolled
        lnrho = self.TAB0[y] - self.TAB0[idx][wi]; sgn = self.s2[idx][wi] * self.s2[y]
        diag = 27.0 - 0.5 * (valid * self.JW[None, :]).sum(1)
        EL = el_from_r(diag, self.HW, wi, bi, sgn, lnrho, rx, ry, B)
        out = dict(EL=EL, r_x=rx, n_anti=valid.sum(1).astype(np.int16), sec=time.time() - t0)
        if keep: out.update(wi=wi, bi=bi, y=y)
        return out
