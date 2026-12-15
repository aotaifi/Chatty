"""fs_lib.py: FN slope inside the pair-product form (fully point-group projected), exact tables of the T x flip sector (any L).
psi = P(PP) = (1/8) sum_p psi_T(p u),  psi_T = sum over translations x flip images of det f[U, D] (RBM off), point ops p via pidx.
Parameters: f (N x N).  Raw derivative Dpsi_k = d psi / d f_k at the reps (no division by psi).
Gradient of the fixed-node energy: g_k = dE_FN/dtheta_k = sum_u n_u g_true(u) dpsi_hat_k(u)   (psi_hat normalised; g_true = amplib gradient, item 73d);
equal to <A_k>_{phi^2} with A_k(x) = sum_{y sv} H_xy (psi_y/psi_x)[O_k(y) - O_k(x)] (checked by brute force in fs_test4.py).
"""
import os, sys
import numpy as np
from numba import njit, prange
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'symK6')); sys.path.insert(0, os.path.join(HERE, '..', 'ampstep6'))
import symk6lib as S, amplib as AL, fglib as FL


def zero_rbm(N): return dict(Wre=np.zeros((N, 1)), Wim=np.zeros((N, 1)), bre=np.zeros(1), bim=np.zeros(1))


def table_T(geo, R, f, chunk=1 << 22, log=None):
    """psi_T on all reps (translations x flip images), real, absolute scale (log amplitude returned too)."""
    N = geo.N; P = dict(f=np.ascontiguousarray(f, np.float64), **zero_rbm(N)); out = np.empty(len(R)); lmax = -np.inf
    for lo in range(0, len(R), chunk):
        hi = min(len(R), lo + chunk); l = S.log_psi(geo, np.ascontiguousarray(np.asarray(R[lo:hi])), P, 'translations', use_rbm=False)
        out[lo:hi] = np.exp(l).real; lmax = max(lmax, float(l.real.max()))
        if log and (lo // chunk) % 8 == 0: log(f'  table {hi}/{len(R)}')
    return out, lmax


def table_full(geo, R, pidx, f, scale, log=None):
    """psi = P psi_T, divided by `scale` (a fixed constant, e.g. exp(lmax) of the base table) so that values are O(1e-2) not 1e-13."""
    v, lmax = table_T(geo, R, f, log=log)
    return S.project(np.asarray(pidx), S.CHARS['A1'], v) / scale, lmax


def dpsi_chunk(geo, codes, f, scale):
    """(psi, Dpsi (n, N*N)) of P psi at the codes, both divided by scale; point-group sum of the translation-projected derivatives."""
    N = geo.N; n = len(codes); P = dict(f=np.ascontiguousarray(f, np.float64), **zero_rbm(N))
    psi = np.zeros(n); Dp = np.zeros((n, N * N))
    for p in range(8):
        cp = FL._apply_tab_vec(geo.tabP, p, np.ascontiguousarray(codes))
        l, D = _vg(geo, cp, P)
        sc = np.exp(l - np.log(scale)); ok = np.isfinite(sc.real)
        sc = np.where(ok, sc, 0.0)
        psi += sc.real; Dp += (D[:, :N * N] * sc[:, None]).real
    return psi / 8, Dp / 8


def _vg(geo, codes, P):
    import numba as nb
    IMG, FLs = geo.images('translations'); n = len(codes); N = geo.N
    l = np.empty(n, np.complex128); D = np.empty((n, N * N + N + 1), np.complex128)
    nchunk = max(1, min(n, nb.get_num_threads() * 8))
    FL._val_grad(np.ascontiguousarray(codes), IMG, FLs, P['f'], P['Wre'], P['Wim'], P['bre'], P['bim'], nchunk, l, D)
    return l, D


# ------------------------------------------------------------------------------------------------ Jastrow functions on the reps
def disp_classes(L):
    """pairs i<j and the symmetry class (D4 orbit of the displacement on the torus) of each: returns I, J, cls (len npairs), ncls"""
    N = L * L; I = []; J = []; cls = []; labs = {}
    def canon(dx, dy):
        dx %= L; dy %= L
        best = None
        for (a, b) in ((dx, dy), (-dx, dy), (dx, -dy), (-dx, -dy)):
            a %= L; b %= L
            for (c, d) in ((a, b), (b, a)):
                if best is None or (c, d) < best: best = (c, d)
        return best
    for i in range(N):
        for j in range(i + 1, N):
            dx = (j % L) - (i % L); dy = (j // L) - (i // L); c = canon(dx, dy)
            labs.setdefault(c, len(labs)); I.append(i); J.append(j); cls.append(labs[c])
    return np.array(I), np.array(J), np.array(cls), sorted(labs, key=labs.get)


class Jast:
    def __init__(self, L):
        self.N = L * L; self.I, self.J, self.cls, self.labels = disp_classes(L); self.ncls = len(self.labels); self.npair = len(self.I)
        self.M = np.zeros((self.npair, self.ncls)); self.M[np.arange(self.npair), self.cls] = 1.0

    def columns(self, codes):
        bits = ((np.asarray(codes, np.uint64)[:, None] >> np.arange(self.N, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.float64)
        s = 2.0 * bits - 1.0; plain = s[:, self.I] * s[:, self.J]
        return plain @ self.M, plain


# ------------------------------------------------------------------------------------------------ moment accumulation over all reps
class Moments:
    def __init__(self, npar, nsym, npair, nx=0):
        self.gx = np.zeros((npar, nx)); self.npar = npar; self.nsym = nsym; self.npair = npair; z = np.zeros
        self.OO = z((npar, npar)); self.O = z(npar); self.g = z(npar); self.Gm = 0.0; self.G2 = 0.0; self.nrm = 0.0
        self.OJs = z((npar, nsym)); self.OJp = z((npar, npair)); self.Js = z(nsym); self.Jp = z(npair)
        self.JsJs = z((nsym, nsym)); self.JpJp = z((npair, npair)); self.JsJp = z((nsym, npair)); self.GJs = z(nsym); self.GJp = z(npair); self.next = 0; self.wtot = 0.0

    FIELDS = ('gx', 'wtot', 'OO', 'O', 'g', 'Gm', 'G2', 'nrm', 'OJs', 'OJp', 'Js', 'Jp', 'JsJs', 'JpJp', 'JsJp', 'GJs', 'GJp', 'next')

    def save(self, path):
        tmp = path + '.tmp.npz'; np.savez(tmp, **{k: getattr(self, k) for k in self.FIELDS}); os.replace(tmp, path)

    def load(self, path):
        z = np.load(path)
        for k in self.FIELDS: setattr(self, k, z[k].copy() if z[k].ndim else float(z[k]))
        self.next = int(self.next)


def accumulate(mom, geo, jast, codes, n, psi_hat, gtrue, f, scale, sqrt_nrm):
    """one chunk.  psi_hat, gtrue: normalised psi and the true-gradient vector at the codes; derivative of psi_hat = Dpsi/(scale sqrt_nrm)."""
    _, Dp = dpsi_chunk(geo, codes, f, scale); Dh = Dp / sqrt_nrm; sn = np.sqrt(n)
    X = Dh * sn[:, None]
    mom.OO += X.T @ X                                    # sum n dpsi_k dpsi_l (psi_hat units): <O_k O_l> = sum n dpsi_k dpsi_l
    mom.O += (n * psi_hat) @ Dh                          # <O_k> = sum n psi dpsi_k
    mom.g += (n * gtrue) @ Dh                            # g_k = sum n g_true dpsi_k
    mom.Gm += float(np.sum(n * psi_hat * gtrue)); mom.G2 += float(np.sum(n * gtrue * gtrue)); mom.nrm += float(np.sum(n * psi_hat ** 2))
    Js, Jp = jast.columns(codes); w = sn * psi_hat
    Ys = Js * w[:, None]; Yp = Jp * w[:, None]
    mom.OJs += X.T @ Ys; mom.OJp += X.T @ Yp                     # <O_k J> = sum n psi dpsi_k J  (= sum (sn dpsi_k)(sn psi J))
    mom.Js += (n * psi_hat ** 2) @ Js; mom.Jp += (n * psi_hat ** 2) @ Jp      # <J>_p = sum n psi^2 J
    mom.JsJs += Ys.T @ Ys; mom.JpJp += Yp.T @ Yp; mom.JsJp += Ys.T @ Yp
    wg = n * psi_hat * gtrue
    mom.GJs += wg @ Js; mom.GJp += wg @ Jp                       # <G J>_p = sum n psi g_true J



# ---- A1 symmetry: P psi and all its derivatives are constant on point-group orbits of reps, so the gradient is needed at one rep per orbit only
@njit(parallel=True, cache=True)
def _orb(pidx, is_rep, sz):
    D = pidx.shape[1]
    for u in prange(D):
        mn = u; c = 0
        for p in range(pidx.shape[0]):
            if pidx[p, u] < mn: mn = pidx[p, u]
            dup = False
            for q in range(p):
                if pidx[q, u] == pidx[p, u]: dup = True
            if not dup: c += 1
        is_rep[u] = (mn == u); sz[u] = c


def orbit_info(pidx):
    D = pidx.shape[1]; is_rep = np.empty(D, np.bool_); sz = np.empty(D, np.int8); _orb(np.asarray(pidx), is_rep, sz)
    ids = np.flatnonzero(is_rep); return ids, sz[ids].astype(np.float64)


def accumulate_orb(mom, geo, jast, R, n, psi, gt, pidx, ids, osz, f, scale, sqrt_nrm, gx=None):
    """one chunk of orbit representatives ids (sorted rep indices), osz their point-orbit sizes.  Equivalent to accumulate() over all members of the orbits."""
    codes = np.ascontiguousarray(np.asarray(R[ids])); _, Dp = dpsi_chunk(geo, codes, f, scale); Dh = Dp / sqrt_nrm
    W = n[ids] * osz; sW = np.sqrt(W); ps = psi[ids]; g_ = gt[ids]; X = Dh * sW[:, None]
    mom.wtot += float(W.sum())
    if gx is not None and gx.shape[1]: mom.gx += Dh.T @ (W[:, None] * gx[ids])
    mom.OO += X.T @ X; mom.O += (W * ps) @ Dh; mom.g += (W * g_) @ Dh
    mom.Gm += float(np.sum(W * ps * g_)); mom.G2 += float(np.sum(W * g_ * g_)); mom.nrm += float(np.sum(W * ps ** 2))
    Js, _ = jast.columns(codes); Ys = Js * (sW * ps)[:, None]
    mom.OJs += X.T @ Ys; mom.Js += (W * ps ** 2) @ Js; mom.JsJs += Ys.T @ Ys; mom.GJs += (W * ps * g_) @ Js
    Mjp = np.zeros((len(ids), jast.npair))
    for p in range(8):
        idx = np.asarray(pidx[p, ids]).astype(np.int64); cm = np.ascontiguousarray(np.asarray(R[idx])); _, Jp = jast.columns(cm)
        nm = n[idx] * osz / 8.0; pm = psi[idx]; Mjp += (nm * pm)[:, None] * Jp
        mom.Jp += (nm * pm ** 2) @ Jp; Y = Jp * np.sqrt(nm * pm ** 2)[:, None]; mom.JpJp += Y.T @ Y
        mom.JsJp += (Js * np.sqrt(nm * pm ** 2)[:, None]).T @ Y; mom.GJp += (nm * pm * gt[idx]) @ Jp
    mom.OJp += Dh.T @ Mjp


# ------------------------------------------------------------------------------------------------ linear algebra on the moments
def centred(mom):
    nr = mom.nrm; O = mom.O / nr
    S_ = mom.OO / nr - np.outer(O, O); S_ = 0.5 * (S_ + S_.T)
    return O, S_


def ridge_solve(S_, g, eps):
    ev, V = np.linalg.eigh(S_); ev = np.maximum(ev, 0); mu = ev[-1]
    return V @ ((V.T @ g) / (ev + eps * mu)), mu, ev


def scores(mom, eps, use='sym', cut=1e-10):
    """share of G_perp held by the tangent of the Jastrow, both made orthogonal (ridge regression residuals, ridge eps*mu) to the O tangent.
    returns dict(score, Gperp2, G2c, n_J, ...)."""
    nr = mom.nrm; O, S_ = centred(mom)
    Gbar = mom.Gm / nr; g = mom.g / nr - Gbar * O                    # <G O>_c
    G2c = mom.G2 / nr - Gbar ** 2
    ev, V = np.linalg.eigh(S_); ev = np.maximum(ev, 0); mu = ev[-1]; Si = lambda v: V @ ((V.T @ v) / (ev + eps * mu))
    if use == 'sym': OJ, Jm, JJ, GJ = mom.OJs, mom.Js, mom.JsJs, mom.GJs
    else: OJ, Jm, JJ, GJ = mom.OJp, mom.Jp, mom.JpJp, mom.GJp
    Jbar = Jm / nr; OJc = OJ / nr - np.outer(O, Jbar); JJc = JJ / nr - np.outer(Jbar, Jbar); GJc = GJ / nr - Gbar * Jbar
    a = Si(g); B = np.apply_along_axis(Si, 0, OJc)               # regression coefficients
    Gp2 = G2c - 2 * g @ a + a @ S_ @ a                           # |G_perp|^2
    c = GJc - a @ OJc - g @ B + a @ S_ @ B                       # <G_perp, J_perp>
    C = JJc - OJc.T @ B - B.T @ OJc + B.T @ S_ @ B               # <J_perp, J_perp>
    C = 0.5 * (C + C.T); w, U = np.linalg.eigh(C); keep = w > cut * w.max()
    sc = float(np.sum((U[:, keep].T @ c) ** 2 / w[keep]) / Gp2)
    # also: score of the PP tangent itself and share of G held by the O tangent (the in-form slope)
    q_O = float(g @ a / G2c)
    return dict(eps=eps, score=sc, Gperp2=float(Gp2), G2_centred=float(G2c), q_in_form=q_O, n_J=int(C.shape[0]), n_J_kept=int(keep.sum()), mu_max=float(mu))


# ------------------------------------------------------------------------------------------------ noise operator A_d
@njit(parallel=True, cache=True)
def _Ad(indptr, idx, J1h, J2h, s, a, psi, Dpsi, out):
    """A_d(x) = sum_{y: s_x s_y = +1} h_xy [Dpsi_y/psi_x - psi_y Dpsi_x/psi_x^2], psi signed (psi = s a with floor), h = J/2.  (= sum h (psi_y/psi_x)(O_y - O_x))"""
    for i in prange(a.shape[0]):
        acc = 0.0; si = s[i]; px = si * a[i]
        for p in range(indptr[i], indptr[i + 1]):
            k = idx[p]; j = k & 1073741823
            if s[j] == si:
                py = s[j] * a[j]
                acc += (J2h if (k & 1073741824) else J1h) * (Dpsi[j] / px - py * Dpsi[i] / (px * px))
        out[i] = acc


def A_vec(amp, psi, Dpsi):
    sec = amp.sec; s = amp.signs(psi); a = np.maximum(np.abs(psi), 1e-15); out = np.empty(sec.D)
    _Ad(amp.indptr, amp.idx, sec.J1h, sec.J2h, s, a, psi, Dpsi, out); return out


@njit(parallel=True, cache=True)
def _Ak_brute(indptr, idx, J1h, J2h, s, a, O, out):
    """matrix A_k(x) for all k (small systems, tests): out[i, k] = sum_{y sv} h (psi_y/psi_x)(O_k(y) - O_k(x)); O (D, K) log-derivative."""
    K = O.shape[1]
    for i in prange(a.shape[0]):
        for k in range(K): out[i, k] = 0.0
        si = s[i]
        for p in range(indptr[i], indptr[i + 1]):
            q = idx[p]; j = q & 1073741823
            if s[j] == si:
                r = (J2h if (q & 1073741824) else J1h) * (s[j] * a[j]) / (si * a[i])
                for k in range(K): out[i, k] += r * (O[j, k] - O[i, k])


class Ctx:
    """sector + helpers.  state(f): psi_hat (normalised, signed), E_FN, phi, E_var.  scale: fixed constant dividing every table (set from the first table)."""
    def __init__(self, geo, sec, pidx, tol=1e-7, log=print, scale=None):
        self.geo = geo; self.sec = sec; self.pidx = pidx; self.amp = AL.Amp(sec, tol=tol, log=log); self.log = log; self.scale = scale; self.pidx_ = pidx; self.N = geo.N; self.E0 = sec.E0; self.jast = Jast(geo.L); self.rate_guard = None

    def site(self, E): return (E - self.E0) / self.N

    def psi_raw(self, f):
        if self.scale is None:
            v, lmax = table_T(self.geo, self.sec.R, f, log=self.log); self.scale = float(np.exp(lmax))
            return S.project(np.asarray(self.pidx), S.CHARS['A1'], v) / self.scale
        return table_full(self.geo, self.sec.R, self.pidx, f, self.scale, log=self.log)[0]

    def state(self, f, x0phi=None, tol=None, psi_raw=None):
        sec = self.sec; raw = self.psi_raw(f) if psi_raw is None else psi_raw
        nrm = float(np.sum(sec.n * raw * raw)); psi = raw / np.sqrt(nrm)
        E, phi, info = self.amp.solve(psi, x0phi=x0phi, tol=tol); Ev, _ = self.amp.evar_EL(psi)
        return dict(psi=psi, sqrt_nrm=float(np.sqrt(nrm)), E_FN=E, E_var=Ev, phi=phi, info=info)

    def gtrue(self, st, sign=1.0): return self.amp.g_true(st['psi'], st['phi'], sign)

    def moments(self, f, st, gtrue=None, chunk=4096, ckpt=None, every=300, sign=1.0, lo0=0, hi0=None):
        """exact moments over all reps; resumable through ckpt (npz written every `every` chunks)."""
        sec = self.sec; N = self.N; g = self.gtrue(st, sign) if gtrue is None else gtrue
        mom = Moments(N * N, self.jast.ncls, self.jast.npair)
        D = sec.D if hi0 is None else hi0; mom.next = lo0
        if ckpt and os.path.exists(ckpt): mom.load(ckpt); self.log('resume moments at', mom.next)
        cnt = 0; tt = __import__('time').time(); n0 = mom.next
        for lo in range(mom.next, D, chunk):
            hi = min(lo + chunk, D); codes = np.ascontiguousarray(np.asarray(sec.R[lo:hi]))
            accumulate(mom, self.geo, self.jast, codes, sec.n[lo:hi], st['psi'][lo:hi], g[lo:hi], f, self.scale, st['sqrt_nrm'])
            mom.next = hi; cnt += 1
            if cnt % 50 == 0:
                el = __import__('time').time() - tt; self.log(f'moments {hi}/{D} (range from {lo0}); wall s per 1e6 configs {el / max(hi - n0, 1) * 1e6:.1f}')
                if self.rate_guard and cnt == 50: self.rate_guard(el / (hi - n0))
            if ckpt and cnt % every == 0: mom.save(ckpt)
        if ckpt: mom.save(ckpt)
        return mom


def moments_orb(ctx, f, st, gtrue, ids, osz, chunk=4096, ckpt=None, every=100, lo0=0, hi0=None, gx=None):
    """exact moments from the orbit representatives ids[lo0:hi0] (positions in the list); resumable."""
    sec = ctx.sec; hi0 = len(ids) if hi0 is None else hi0
    mom = Moments(ctx.N * ctx.N, ctx.jast.ncls, ctx.jast.npair, 0 if gx is None else gx.shape[1]); mom.next = lo0
    if ckpt and os.path.exists(ckpt): mom.load(ckpt); ctx.log('resume moments at', mom.next)
    import time as _t
    cnt = 0; tt = _t.time(); n0 = mom.next
    for lo in range(mom.next, hi0, chunk):
        hi = min(lo + chunk, hi0)
        accumulate_orb(mom, ctx.geo, ctx.jast, sec.R, sec.n, st['psi'], gtrue, ctx.pidx, ids[lo:hi], osz[lo:hi], f, ctx.scale, st['sqrt_nrm'], gx)
        mom.next = hi; cnt += 1
        if cnt % 50 == 0:
            el = _t.time() - tt; ctx.log(f'moments {hi}/{hi0} (range from {lo0}); wall s per 1e6 orbit reps {el / max(hi - n0, 1) * 1e6:.1f}')
            if ctx.rate_guard and cnt == 50: ctx.rate_guard(el / (hi - n0))
        if ckpt and cnt % every == 0: mom.save(ckpt)
    if ckpt: mom.save(ckpt)
    return mom
