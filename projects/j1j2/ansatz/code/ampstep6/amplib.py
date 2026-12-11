"""amplib.py: amplitude-only steps at fixed signs on the exact T x flip sector tables (symk6lib), item 57b/60 of the j1j2 theory doc.
Guide psi (function on sector reps, real), a = |psi| normalised (sum n a^2 = 1), s = sign.  H_FN as in symk6lib (sf bonds s_u s_u' = +1 moved to the diagonal).
  phi   = Perron vector of H_FN[psi], sum n phi^2 = 1, rho = phi/a
  g(u)  = sum_{u' in sf(u)} (J/2) psi_u' (rho_u'^2 - rho_u^2)  (signed psi_u' = s_u a_u')          gradient dE_FN/dpsi_u (full-space formula; the sector gradient is n_u g_u)
  D(u)  = sum_{u' in sf(u)} (J/2) a_u' (E_L(u) - E_L(u'))             walker-free surrogate, E_L = H psi / psi
Everything is a function of the orbit, so the full-space formulas hold unchanged in function space.
SIGN=+1 is the correct gradient; SIGN=-1 is the broken arm of the checks (minus sign dropped).
"""
import os, sys, time
import numpy as np
from numba import njit, prange
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'symK6'))
import symk6lib as S
from scipy.linalg import eigh as scipy_eigh

M30 = (1 << 30) - 1


@njit(parallel=True, cache=True)
def _grad_g(indptr, idx, J1h, J2h, s, a, rho2, out):
    for i in prange(a.shape[0]):
        acc = 0.0; si = s[i]; ri = rho2[i]
        for p in range(indptr[i], indptr[i + 1]):
            k = idx[p]; j = k & 1073741823
            if s[j] == si:
                acc += (J2h if (k & 1073741824) else J1h) * a[j] * (rho2[j] - ri)
        out[i] = acc * si


@njit(parallel=True, cache=True)
def _grad_D(indptr, idx, J1h, J2h, s, a, EL, out):
    for i in prange(a.shape[0]):
        acc = 0.0; si = s[i]; ei = EL[i]
        for p in range(indptr[i], indptr[i + 1]):
            k = idx[p]; j = k & 1073741823
            if s[j] == si:
                acc += (J2h if (k & 1073741824) else J1h) * a[j] * (ei - EL[j])
        out[i] = acc * si


class Amp:
    """wraps a symk6lib.Sector"""
    def __init__(self, sec, tol=1e-5, log=print):
        self.sec = sec; self.tol = tol; self.log = log; self.nsolve = 0
        self.indptr = np.asarray(sec.indptr); self.idx = np.asarray(sec.idx)

    # ------------------------------------------------------------------ helpers
    def normed(self, psi):
        nr = np.sqrt(np.sum(self.sec.n * psi * psi)); return psi / nr

    def signs(self, psi): return np.where(psi >= 0, 1, -1).astype(np.int8)

    def born(self, psi):
        p = self.sec.n * psi * psi; return p / p.sum()

    # ------------------------------------------------------------------ fixed node
    def solve(self, psi, x0phi=None, tol=None, maxit=300, verbose=None):
        """Perron vector of H_FN[psi]; returns (E_FN total, phi >= 0 normalised sum n phi^2 = 1, info)."""
        sec = self.sec; tol = self.tol if tol is None else tol
        t0 = time.time(); nm0 = sec.nmv
        s = self.signs(psi); a = np.abs(psi); a = a / np.sqrt(np.sum(sec.n * a * a)); a = np.maximum(a, 1e-15)
        Dg = np.empty(sec.D); S._diag_fn(self.indptr, self.idx, sec.J1h, sec.J2h, s, a, sec.d0, Dg)
        sq = sec.sq
        def A(y):
            x = y / sq; o = np.empty_like(x)
            S._offdiag_fn(self.indptr, self.idx, sec.J1h, sec.J2h, s, x, o); sec.nmv += 1
            o *= sq; o *= -1.0; o += Dg * y
            return o
        x = (a * sq) if x0phi is None else (np.abs(x0phi) * sq)
        x = x / np.linalg.norm(x)
        Ax = A(x); th = float(x @ Ax)
        P = None; AP = None; rn = np.inf; it = 0
        for it in range(1, maxit + 1):
            r = Ax - th * x; rn = float(np.linalg.norm(r))
            if verbose and (it % 10 == 1): verbose(f'  fn it {it} theta {th:.12f} res {rn / abs(th):.3e}')
            if rn <= tol * abs(th): break
            z = r / np.maximum(Dg - th, 1.0); del r
            z -= (x @ z) * x
            if P is not None: z -= (P @ z) * P / (P @ P)
            z /= np.linalg.norm(z); Az = A(z)
            Sb = [x, z] + ([P] if P is not None else []); ASb = [Ax, Az] + ([AP] if P is not None else [])
            m = len(Sb)
            GA = np.array([[float(Sb[i] @ ASb[j]) for j in range(m)] for i in range(m)]); GA = 0.5 * (GA + GA.T)
            GB = np.array([[float(Sb[i] @ Sb[j]) for j in range(m)] for i in range(m)])
            try: ev, ec = scipy_eigh(GA, GB)
            except Exception: P = None; AP = None; continue
            c = ec[:, 0]
            xn = sum(c[i] * Sb[i] for i in range(m)); Axn = sum(c[i] * ASb[i] for i in range(m))
            Pn = sum(c[i] * Sb[i] for i in range(1, m)); APn = sum(c[i] * ASb[i] for i in range(1, m))
            del Sb, ASb, z, Az, x, Ax, P, AP
            nr = float(np.linalg.norm(xn)); x = xn / nr; Ax = Axn / nr
            pn = float(np.linalg.norm(Pn)); P = Pn / pn; AP = APn / pn
            th = float(x @ Ax)
        sgn = 1.0 if float(np.sum(x)) >= 0 else -1.0
        u = np.abs(x * sgn); u /= np.linalg.norm(u); E = float(u @ A(u))
        self.nsolve += 1
        return E, u / sq, dict(it=it, res=rn / abs(th), matvecs=sec.nmv - nm0, sec=time.time() - t0)

    # ------------------------------------------------------------------ gradient and surrogate
    def g_true(self, psi, phi, sign=1.0):
        """g(u) = sum_sf (J/2) a_u' (rho_u'^2 - rho_u^2); sign=-1: broken arm (minus sign dropped)."""
        sec = self.sec; s = self.signs(psi); a = np.abs(psi); a = a / np.sqrt(np.sum(sec.n * a * a)); a = np.maximum(a, 1e-15)
        rho2 = (phi / a) ** 2; out = np.empty(sec.D)
        _grad_g(self.indptr, self.idx, sec.J1h, sec.J2h, s, a, rho2, out)
        return sign * out

    def D_sur(self, psi, EL=None):
        sec = self.sec; s = self.signs(psi); a = np.abs(psi); a = a / np.sqrt(np.sum(sec.n * a * a)); a = np.maximum(a, 1e-15)
        if EL is None: EL = self.evar_EL(psi)[1]
        out = np.empty(sec.D); _grad_D(self.indptr, self.idx, sec.J1h, sec.J2h, s, a, EL, out)
        return out

    def evar_EL(self, psi):
        Hp = self.sec.Hv(psi); E = float(np.sum(self.sec.n * psi * Hp) / np.sum(self.sec.n * psi * psi))
        return E, np.divide(Hp, psi, out=np.zeros_like(Hp), where=(psi != 0))     # E_L := 0 where psi == 0 (pair-product zeros; their a is floored 1e-15, weight ~0)

    # ------------------------------------------------------------------ step direction
    def direction(self, psi, x, c):
        """t = x/psi centred (Born mean), clipped at +-c * Born rms of the centred t, rescaled to unit Born rms."""
        p = self.born(psi)
        t = np.divide(x, psi, out=np.zeros_like(x), where=(psi != 0))
        t -= float(np.sum(p * t))
        if c is not None:
            r = float(np.sqrt(np.sum(p * t * t))); np.clip(t, -c * r, c * r, out=t)
            t -= float(np.sum(p * t))
        t /= float(np.sqrt(np.sum(p * t * t)))
        return t

    def cos_born(self, psi, x, y, c=None):
        p = self.born(psi)
        tx = np.divide(x, psi, out=np.zeros_like(x), where=(psi != 0)); ty = np.divide(y, psi, out=np.zeros_like(y), where=(psi != 0))
        for t in (tx, ty):
            t -= float(np.sum(p * t))
            if c is not None:
                r = float(np.sqrt(np.sum(p * t * t))); np.clip(t, -c * r, c * r, out=t)
        return float(np.sum(p * tx * ty) / np.sqrt(np.sum(p * tx * tx) * np.sum(p * ty * ty)))

    def slope(self, psi, phi, t):
        """dE_FN/d eta at psi_eta = psi exp(-eta t): -sum n g psi t (exact, uses the true gradient)."""
        g = self.g_true(psi, phi); a = psi / np.sqrt(np.sum(self.sec.n * psi * psi))
        return -float(np.sum(self.sec.n * g * a * t))

    def move(self, psi, t, eta):
        q = psi * np.exp(-eta * t); return self.normed(q)

    # ------------------------------------------------------------------ line search (exact slope, cubic Hermite, <= maxev solves)
    def line(self, psi, t, E0, phi0, eta1, maxev=4, tag=''):
        """returns dict(eta, E, psi, phi, evals) with the best state found (E < E0) or eta=0 if none.  energies total."""
        s0 = self.slope(psi, phi0, t)
        res = dict(eta=0.0, E=E0, psi=None, phi=None, evals=[], slope0=s0)
        if not s0 < 0: return res
        pts = [(0.0, E0, s0)]; eta = eta1; best = None
        for ev in range(maxev):
            q = self.move(psi, t, eta); E1, ph1, inf = self.solve(q, x0phi=phi0)
            s1 = self.slope(q, ph1, t)
            res['evals'].append((eta, E1 - E0, s1, inf['matvecs']))
            self.log(f'   {tag} line ev{ev} eta {eta:.4g} dE {E1 - E0:+.4e} slope1 {s1:+.3e} (slope0 {s0:+.3e}) mv {inf["matvecs"]}')
            pts.append((eta, E1, s1))
            if best is None or E1 < best[1]: best = (eta, E1, q, ph1)
            else: del q
            lo = max([p for p in pts if p[2] < 0], key=lambda p: p[0])      # last point still descending
            hi = [p for p in pts if p[2] > 0 and p[0] > lo[0]]
            if hi:                                                          # bracket: cubic Hermite minimum on [lo, hi]
                hi = min(hi, key=lambda p: p[0]); h = hi[0] - lo[0]
                d = (hi[1] - lo[1]) / h; c3 = (lo[2] + hi[2] - 2 * d) / h ** 2; c2 = (3 * d - 2 * lo[2] - hi[2]) / h
                # E(x) = lo.E + lo.s x + c2 x^2 + c3 x^3 ; E' = s + 2 c2 x + 3 c3 x^2
                A3, B2, C1 = 3 * c3, 2 * c2, lo[2]
                if abs(A3) < 1e-30: xr = -C1 / B2 if B2 > 0 else 0.5 * h
                else:
                    disc = B2 * B2 - 4 * A3 * C1
                    xr = (-B2 + np.sqrt(disc)) / (2 * A3) if disc >= 0 else 0.5 * h
                    if not (0 < xr < h): xr = 0.5 * h
                eta_new = lo[0] + xr
                done = any(abs(eta_new - p[0]) < 0.2 * h for p in pts if p[0] > 0)
                if done or ev == maxev - 1: break
                eta = eta_new
            else:                                                           # still descending at the last point: extrapolate
                last = pts[-1]
                c = 2 * (last[1] - E0 - s0 * last[0]) / last[0] ** 2
                eta = last[0] * 3.0 if c <= 0 else min(max(-s0 / c, 1.2 * last[0]), 4.0 * last[0])
        if best is not None and best[1] < E0:
            res.update(eta=best[0], E=best[1], psi=best[2], phi=best[3])
        return res


# ====================================================================== item 61: sign-constrained optimum E*(s) = min_{b>=0} <sb|H|sb>/<b|b>
def _lowest(self, Aop, Dg, x0, tol, maxit=200):
    """lowest eigenpair of a symmetric operator (y-form) by the LOBPCG of solve(); returns (theta, x, res, matvecs)."""
    x = x0 / np.linalg.norm(x0); Ax = Aop(x); th = float(x @ Ax); P = None; AP = None; nm = 1; rn = np.inf
    for it in range(1, maxit + 1):
        r = Ax - th * x; rn = float(np.linalg.norm(r))
        if rn <= tol * abs(th): break
        z = r / np.maximum(Dg - th, 1.0); del r
        z -= (x @ z) * x
        if P is not None: z -= (P @ z) * P / (P @ P)
        z /= np.linalg.norm(z); Az = Aop(z); nm += 1
        Sb = [x, z] + ([P] if P is not None else []); ASb = [Ax, Az] + ([AP] if P is not None else []); m = len(Sb)
        GA = np.array([[float(Sb[i] @ ASb[j]) for j in range(m)] for i in range(m)]); GA = 0.5 * (GA + GA.T)
        GB = np.array([[float(Sb[i] @ Sb[j]) for j in range(m)] for i in range(m)])
        try: ev, ec = scipy_eigh(GA, GB)
        except Exception: P = None; AP = None; continue
        c = ec[:, 0]
        xn = sum(c[i] * Sb[i] for i in range(m)); Axn = sum(c[i] * ASb[i] for i in range(m))
        Pn = sum(c[i] * Sb[i] for i in range(1, m)); APn = sum(c[i] * ASb[i] for i in range(1, m))
        del Sb, ASb, z, Az, x, Ax, P, AP
        nr = float(np.linalg.norm(xn)); x = xn / nr; Ax = Axn / nr
        pn = float(np.linalg.norm(Pn)); P = Pn / pn; AP = APn / pn; th = float(x @ Ax)
    return th, x, rn / abs(th), nm
Amp.lowest = _lowest


def _star(self, s, gs, maxouter=12, tol=1e-6, gtol=1e-9, thr=1e-8, verbose=None):
    """active-set solution of min_{b>=0} <sb|H|sb>/<b|b> (b in function space; works in y = sqrt(n) b).
    s: guide sign (+-1 int8); gs: exact GS function (any global sign).  Starts on the support off W (item 61d trial), returns dict."""
    sec = self.sec; sq = sec.sq; sf = s.astype(np.float64); log = verbose or (lambda *a: None)
    gs = gs * (1.0 if float(np.sum(sec.n * gs * gs * sf * np.sign(gs))) >= 0 else -1.0)   # global sign: minimise disagreement
    W = (np.where(gs >= 0, 1, -1).astype(np.int8) != s)
    p0 = sec.n * gs * gs; p0 = p0 / p0.sum(); eps = float(p0[W].sum())
    pw = np.where(W, gs, 0.0); Hpw = sec.Hv(pw); hW_tot = float(np.sum(sec.n * pw * Hpw) / np.sum(sec.n * pw * pw)) if eps > 0 else float('nan')
    E0 = sec.E0; bound = eps * (hW_tot - E0) / (1 - eps)
    out = dict(eps=eps, nW=int(W.sum()), nW_full=int(sec.n[W].sum()), hW_total=hW_tot, bound_total=bound, bound_site=bound / sec.N)
    d0 = sec.d0
    def K(mask, y):
        x = (mask * y) / sq * sf; o = sec.Hv(x); return mask * (o * sf * sq)
    mask = (~W).astype(np.float64); y = np.abs(gs) * sq * mask
    hist = []; best = None; E = None
    for it in range(1, maxouter + 1):
        Aop = lambda yy, mask=mask: K(mask, yy)
        Dg = d0.copy(); th, v, res, nm = self.lowest(Aop, Dg, y, tol)
        v = v * (1.0 if float(v.sum()) >= 0 else -1.0)
        vmax = float(v.max()); negm = (v < -thr * vmax) & (mask > 0)
        rec = dict(outer=it, support=int(mask.sum()), lam=th, res=res, matvecs=nm, n_neg=int(negm.sum()))
        if negm.any():
            mask = mask * (~negm); y = np.maximum(v, 0.0) * mask; rec['action'] = 'drop'; hist.append(rec); log('star', rec); continue
        b = np.maximum(v, 0.0) * mask; Kv = K(np.ones_like(mask), b)
        gr = np.where(mask > 0, 0.0, Kv); viol = (gr < 0)
        G = float(np.sum(np.where(viol, gr * gr / np.maximum(d0 - th, 1.0), 0.0)))
        rec.update(E_site=(th - E0) / sec.N, kkt_first_order_gain_total=G, n_violating=int(viol.sum()), feasible=True)
        if best is None or th < best[0]: best = (th, b.copy())
        if G < gtol * sec.N or it == maxouter: rec['action'] = 'stop'; hist.append(rec); log('star', rec); break
        add = viol & (gr < -1e-3 * float(np.abs(gr).max()))
        t = np.where(add, -gr / np.maximum(d0 - th, 1.0), 0.0); mask = np.maximum(mask, add.astype(np.float64)); y = b + t
        rec['action'] = 'add'; rec['n_added'] = int(add.sum()); hist.append(rec); log('star', rec)
    th, b = best; bf = b / sq; small = bf < thr * bf.max()
    out.update(E_star_total=th, E_star_site=(th - E0) / sec.N, history=hist, n_b_zero=int(small.sum()), n_b_zero_full=int(sec.n[small].sum()),
               frac_b_zero=float(small.sum()) / sec.D, weight_b_zero_exact=float(p0[small].sum()), n_W_and_b_zero=int((small & W).sum()))
    out['bound_holds'] = bool(th - E0 <= bound * (1 + 1e-9) + 1e-9)
    return out, bf
Amp.star = _star
