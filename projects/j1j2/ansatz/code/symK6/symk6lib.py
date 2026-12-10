"""symk6lib.py: exact tables in the TRANSLATIONS x SPIN-FLIP sector (no point group) of the L x L J1-J2 torus (6x6: 126M orbit reps),
for the FN-lead check 2026-12-10 'does projecting K onto the full point group improve its FIXED-NODE energy'.
Space: functions v(x) on Sz=0 configurations (bit i = 1 <-> sigma_i = +1), invariant under the N translations and the spin flip.
State u = orbit representative (min code over the 2N images), n_u = 2N/|stab|. Inner product sum_u n_u conj(v) w.
(H v)(u) = D0(u) v(u) + sum_{bonds b antiparallel} (J_b/2) v(canon(u with b swapped))          [function space; same formula as the A1 TableH]
Symmetrised y = sqrt(n) v makes H and H_FN real symmetric.  FN (same convention as stall_6x6/st6_sector.py fn_solve): guide (a, s), a normalised,
floored at 1e-15: D_FN(u) = D0(u) + sum_{b: s_u s_u' = +1} (J_b/2) a_u'/a_u ; kept off-diagonals only where s_u s_u' = -1.
Group conventions are those of rbmpp_lib.Lattice (G[8 t + k] = t[q_k], image z_s = sigma[IMG[s]]).
"""
import os, time
import numpy as np
import numba as nb
from numba import njit, prange


# ---------------------------------------------------------------------------------------------------- geometry (copy of rbmpp_lib.Lattice)
class Geo:
    def __init__(self, L, J2=0.5):
        self.L = L; self.N = N = L * L; self.J2 = J2
        site = lambda x, y: (x % L) + L * (y % L)
        nn_, nnn = [], []
        for y in range(L):
            for x in range(L):
                i = site(x, y)
                nn_ += [(i, site(x + 1, y)), (i, site(x, y + 1))]
                nnn += [(i, site(x + 1, y + 1)), (i, site(x + 1, y - 1))]
        bl = nn_ + nnn
        self.BI = np.array([b[0] for b in bl], np.int64); self.BJ = np.array([b[1] for b in bl], np.int64)
        self.JB = np.array([1.0] * len(nn_) + [J2] * len(nnn)); self.NB = len(bl)
        def pm(f):
            p = np.empty(N, np.int64)
            for y in range(L):
                for x in range(L):
                    xx, yy = f(x, y); p[site(x, y)] = site(xx, yy)
            return p
        c4 = pm(lambda x, y: (-y, x)); sx = pm(lambda x, y: (-x, y)); r = np.arange(N)
        pts = []
        for k in range(4):
            for refl in (False, True):
                q = r.copy()
                for _ in range(k): q = c4[q]
                if refl: q = sx[q]
                pts.append(q)
        out = []
        for ty in range(L):
            for tx in range(L):
                t = pm(lambda x, y: (x + tx, y + ty))
                for q in pts: out.append(t[q])
        self.G = np.array(out)                       # (8N, N)
        self.TR = self.G[0::8].copy()                # translations (N, N)
        self.PG = self.G[:8].copy()                  # point ops (8, N), index 2k + refl
        self.FULL = np.uint64((1 << N) - 1)
        self.nbyte = (N + 7) // 8
        self.tabT = byte_tables(self.TR); self.tabP = byte_tables(self.PG)

    def images(self, proj):
        """(IMG, FL) of rbmpp_lib.Lattice.set_proj"""
        G = self.G; N = self.N
        if proj == 'simple': P = np.concatenate([G[8 * t + k][None] for t in range(N) for k in (0, 2)])
        elif proj == 'full': P = G
        elif proj == 'translations': P = np.stack([G[8 * t] for t in range(N)])
        else: raise ValueError(proj)
        IMG = np.concatenate([P, P]); FL = np.concatenate([np.ones(len(P)), -np.ones(len(P))])
        return IMG.astype(np.int64), FL


def byte_tables(perms):
    """T[k, b, v] = code of byte value v (bits 8b..8b+7 of the OLD code) placed so that NEW bit s = OLD bit perm[s]."""
    K, N = perms.shape; nbyte = (N + 7) // 8
    T = np.zeros((K, nbyte, 256), np.uint64); vals = np.arange(256, dtype=np.uint64)
    for k in range(K):
        inv = np.empty(N, np.int64); inv[perms[k]] = np.arange(N)      # old bit i goes to new position inv[i]
        for b in range(nbyte):
            for j in range(8):
                i = 8 * b + j
                if i >= N: break
                T[k, b, :] |= ((vals >> np.uint64(j)) & np.uint64(1)) << np.uint64(inv[i])
    return T


@njit(inline='always')
def apply_tab(tab, k, code):
    r = np.uint64(0)
    for b in range(tab.shape[1]):
        r |= tab[k, b, (code >> np.uint64(8 * b)) & np.uint64(255)]
    return r


@njit(inline='always')
def canon(tabT, FULL, code):
    m = code
    for t in range(tabT.shape[0]):
        a = apply_tab(tabT, t, code)
        c = FULL ^ a
        if a < m: m = a
        if c < m: m = c
    return m


@njit(inline='always')
def bsearch(R, x):
    lo = 0; hi = R.shape[0] - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        if R[mid] < x: lo = mid + 1
        else: hi = mid
    return lo


# ---------------------------------------------------------------------------------------------------- representatives, orbit sizes
@njit(parallel=True, cache=True)
def _reps_from_full(full_reps, tabP, tabT, FULL, out):
    n = full_reps.shape[0]; npg = tabP.shape[0]
    for i in prange(n):
        r = full_reps[i]
        for p in range(npg):
            out[i * npg + p] = canon(tabT, FULL, apply_tab(tabP, p, r))


def build_reps(geo, full_reps):
    out = np.empty(len(full_reps) * 8, np.uint64)
    _reps_from_full(full_reps, geo.tabP, geo.tabT, geo.FULL, out)
    out.sort(); keep = np.concatenate([[True], out[1:] != out[:-1]])
    return out[keep]


@njit(parallel=True, cache=True)
def _norb(R, tabT, FULL, out):
    for i in prange(R.shape[0]):
        u = R[i]; cnt = 0
        for t in range(tabT.shape[0]):
            a = apply_tab(tabT, t, u)
            if a == u: cnt += 1
            if (FULL ^ a) == u: cnt += 1
        out[i] = 2 * tabT.shape[0] // cnt


def orbit_sizes(geo, R):
    out = np.empty(len(R), np.int16); _norb(R, geo.tabT, geo.FULL, out); return out


# ---------------------------------------------------------------------------------------------------- Hamiltonian
@njit(parallel=True, cache=True)
def _count_anti(R, BI, BJ, out):
    for i in prange(R.shape[0]):
        u = R[i]; c = 0
        for b in range(BI.shape[0]):
            if ((u >> np.uint64(BI[b])) & np.uint64(1)) != ((u >> np.uint64(BJ[b])) & np.uint64(1)): c += 1
        out[i] = c


@njit(parallel=True, cache=True)
def _fill_nb(R, BI, BJ, JB, tabT, FULL, indptr, idx, d0, NNN0):
    """idx: int32 neighbour state index; bit 30 set for the second bond class (b >= NNN0, the J2 bonds)."""
    for i in prange(R.shape[0]):
        u = R[i]; pos = indptr[i]; d = 0.0
        for b in range(BI.shape[0]):
            bi = (u >> np.uint64(BI[b])) & np.uint64(1); bj = (u >> np.uint64(BJ[b])) & np.uint64(1)
            if bi == bj:
                d += 0.25 * JB[b]
            else:
                d -= 0.25 * JB[b]
                v = u ^ ((np.uint64(1) << np.uint64(BI[b])) | (np.uint64(1) << np.uint64(BJ[b])))
                cv = canon(tabT, FULL, v)
                j = bsearch(R, cv)
                if R[j] != cv: idx[pos] = -1          # must not happen
                else: idx[pos] = j | ((1 << 30) if b >= NNN0 else 0)
                pos += 1
        d0[i] = d


def build_H(geo, R, log=print):
    t0 = time.time()
    cnt = np.empty(len(R), np.int16); _count_anti(R, geo.BI, geo.BJ, cnt)
    indptr = np.zeros(len(R) + 1, np.int64); np.cumsum(cnt, out=indptr[1:]); del cnt
    idx = np.empty(indptr[-1], np.int32); d0 = np.empty(len(R))
    NNN0 = geo.NB // 2
    _fill_nb(R, geo.BI, geo.BJ, geo.JB, geo.tabT, geo.FULL, indptr, idx, d0, NNN0)
    log(f'H built: {len(R)} states, {len(idx)} entries, {time.time() - t0:.0f}s, bad {int(np.sum(idx < 0))}')
    return indptr, idx, d0


@njit(parallel=True, cache=True)
def _offdiag(indptr, idx, J1h, J2h, v, out):
    for i in prange(v.shape[0]):
        s = 0.0
        for p in range(indptr[i], indptr[i + 1]):
            k = idx[p]
            if k & (1 << 30): s += J2h * v[k & ((1 << 30) - 1)]
            else: s += J1h * v[k]
        out[i] = s


@njit(parallel=True, cache=True)
def _offdiag_fn(indptr, idx, J1h, J2h, s, x, out):
    """kept elements only: s_u s_u' = -1."""
    for i in prange(x.shape[0]):
        acc = 0.0; si = s[i]
        for p in range(indptr[i], indptr[i + 1]):
            k = idx[p]; j = k & ((1 << 30) - 1)
            if s[j] != si:
                acc += (J2h if (k & (1 << 30)) else J1h) * x[j]
        out[i] = acc


@njit(parallel=True, cache=True)
def _diag_fn(indptr, idx, J1h, J2h, s, a, d0, out):
    for i in prange(d0.shape[0]):
        acc = d0[i]; si = s[i]
        for p in range(indptr[i], indptr[i + 1]):
            k = idx[p]; j = k & ((1 << 30) - 1)
            if s[j] == si:
                acc += (J2h if (k & (1 << 30)) else J1h) * a[j] / a[i]
        out[i] = acc


class Sector:
    """function-space operators; vectors are y = sqrt(n) v for the symmetric forms."""
    def __init__(self, geo, R, n, indptr, idx, d0, E0):
        self.geo = geo; self.R = R; self.n = n.astype(np.float64); self.sq = np.sqrt(self.n)
        self.indptr = indptr; self.idx = idx; self.d0 = d0; self.E0 = E0; self.N = geo.N
        self.J1h = 0.5; self.J2h = 0.5 * geo.J2; self.D = len(R); self.nmv = 0

    def Hv(self, v):                       # function-space H v
        out = np.empty_like(v); _offdiag(self.indptr, self.idx, self.J1h, self.J2h, v, out); self.nmv += 1
        out += self.d0 * v; return out

    def Hy(self, y):                       # symmetric form
        return self.sq * self.Hv(y / self.sq)

    def norm2(self, v): return float(np.sum(self.n * np.abs(v) ** 2))
    def dot(self, v, w): return float(np.sum(self.n * v * w))

    def energy(self, vs):
        """Rayleigh quotient of a (list of) real function-space vector(s) (complex state = [Re, Im]): total energy."""
        num = 0.0; den = 0.0
        for v in vs:
            num += self.dot(v, self.Hv(v)); den += self.dot(v, v)
        return num / den

    # ------------------------------------------------------------ fixed node
    def fn_solve(self, g, tol=1e-8, maxit=400, x0=None, verbose=None):
        """Perron ground state of H_FN[a=|g|, s=sign g] (g real function-space vector), same algorithm as st6_sector.fn_solve
        (LOBPCG on the gauge-transformed matrix  A = D_FN - kept off-diagonals,  preconditioner 1/max(D_FN - theta, 1)).
        Returns (E_FN total energy, info)."""
        t0 = time.time(); nm0 = self.nmv
        s = np.where(g >= 0, 1, -1).astype(np.int8)
        a = np.abs(g); a = a / np.sqrt(np.sum(self.n * a * a)); a = np.maximum(a, 1e-15)
        Dg = np.empty(self.D); _diag_fn(self.indptr, self.idx, self.J1h, self.J2h, s, a, self.d0, Dg)
        sq = self.sq
        def A(y):
            x = y / sq; o = np.empty_like(x)
            _offdiag_fn(self.indptr, self.idx, self.J1h, self.J2h, s, x, o); self.nmv += 1
            o *= sq; o *= -1.0; o += Dg * y
            return o
        x = (a * sq) if x0 is None else x0.copy(); x /= np.linalg.norm(x)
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
        negw = float(np.sum(np.where(x * sgn < 0, x * x, 0.0)))
        return E, dict(E_FN=E, dE_FN_site=(E - self.E0) / self.N, it=it, res=rn / abs(th), neg_weight=negw,
                       matvecs=self.nmv - nm0, sec=time.time() - t0)


from scipy.linalg import eigh as scipy_eigh


# ---------------------------------------------------------------------------------------------------- point-group images, exact GS map
@njit(parallel=True, cache=True)
def _pidx(R, tabP, tabT, FULL, out):
    for i in prange(R.shape[0]):
        u = R[i]
        for p in range(tabP.shape[0]):
            out[p, i] = bsearch(R, canon(tabT, FULL, apply_tab(tabP, p, u)))


def point_index(geo, R):
    out = np.empty((8, len(R)), np.int32); _pidx(R, geo.tabP, geo.tabT, geo.FULL, out); return out


@njit(parallel=True, cache=True)
def _gsmap(R, pidx, full_reps, amp, out):
    for i in prange(R.shape[0]):
        m = R[pidx[0, i]]
        for p in range(1, pidx.shape[0]):
            c = R[pidx[p, i]]
            if c < m: m = c
        j = bsearch(full_reps, m)
        out[i] = amp[j] if full_reps[j] == m else np.nan


def gs_on_states(R, pidx, full_reps, amp):
    out = np.empty(len(R)); _gsmap(R, pidx, full_reps, amp, out); return out


@njit(parallel=True, cache=True)
def _project(pidx, chi, v, out):
    for i in prange(v.shape[0]):
        s = 0.0
        for p in range(pidx.shape[0]):
            s += chi[p] * v[pidx[p, i]]
        out[i] = s / pidx.shape[0]


def project(pidx, chi, v):
    out = np.empty_like(v); _project(pidx, np.asarray(chi, np.float64), v, out); return out


# characters of C4v by point-op index 2k + refl (k = number of C4, refl = one extra mirror)
CHARS = {name: np.array([c(k, r) for k in range(4) for r in (0, 1)], float) for name, c in
         dict(A1=lambda k, r: 1.0, A2=lambda k, r: (-1.0) ** r, B1=lambda k, r: (-1.0) ** k,
              B2=lambda k, r: (-1.0) ** (k + r)).items()}


# ---------------------------------------------------------------------------------------------------- amplitudes Psi summed over an image set
@njit(cache=True)
def _lu_slogdet(A, n):
    sign = 1.0; ld = 0.0
    for k in range(n):
        piv = k; mx = abs(A[k, k])
        for i in range(k + 1, n):
            v = abs(A[i, k])
            if v > mx: mx = v; piv = i
        if mx == 0.0: return 0.0, -np.inf
        if piv != k:
            for j in range(n):
                t = A[k, j]; A[k, j] = A[piv, j]; A[piv, j] = t
            sign = -sign
        d = A[k, k]; ld += np.log(abs(d))
        if d < 0: sign = -sign
        for i in range(k + 1, n):
            f = A[i, k] / d
            if f != 0.0:
                for j in range(k + 1, n): A[i, j] -= f * A[k, j]
    return sign, ld


@njit(cache=True)
def _logcosh(z):
    if z.real >= 0:
        return z + np.log(1.0 + np.exp(-2.0 * z)) - np.log(2.0)
    return -z + np.log(1.0 + np.exp(2.0 * z)) - np.log(2.0)


@njit(parallel=True, cache=True)
def _logpsi(codes, IMG, FL, f, Wre, Wim, bre, bim, use_rbm, nchunk, out_re, out_im):
    """log sum_g Psi(z_g), Psi = RBM(z) eps(z) det f[U, D] exactly as rbmpp_lib (complex log, principal branch)."""
    N = IMG.shape[1]; n = N // 2; NI = IMG.shape[0]; M = bre.shape[0]; nn = codes.shape[0]
    for c in prange(nchunk):
        lo = c * nn // nchunk; hi = (c + 1) * nn // nchunk
        F = np.empty((n, n)); U = np.empty(n, np.int64); D = np.empty(n, np.int64)
        z = np.empty(N); sig = np.empty(N); lg = np.empty(NI, np.complex128)
        for i in range(lo, hi):
            code = codes[i]
            for s in range(N): sig[s] = 1.0 if ((code >> np.uint64(s)) & np.uint64(1)) else -1.0
            for g in range(NI):
                for s in range(N): z[s] = FL[g] * sig[IMG[g, s]]
                nu = 0; nd = 0; inv = 0
                for s in range(N):
                    if z[s] > 0:
                        U[nu] = s; nu += 1; inv += nd
                    else:
                        D[nd] = s; nd += 1
                for a in range(n):
                    for b in range(n): F[a, b] = f[U[a], D[b]]
                sg, ld = _lu_slogdet(F, n)
                par = ((1 if sg < 0 else 0) + inv) % 2
                v = complex(ld, np.pi * par)
                if use_rbm:
                    for k in range(M):
                        tr = bre[k]; ti = bim[k]
                        for s in range(N):
                            tr += z[s] * Wre[s, k]; ti += z[s] * Wim[s, k]
                        v += _logcosh(complex(tr, ti))
                lg[g] = v
            m = -np.inf
            for g in range(NI):
                if lg[g].real > m: m = lg[g].real
            if m == -np.inf:
                out_re[i] = -np.inf; out_im[i] = 0.0
            else:
                acc = 0.0 + 0.0j
                for g in range(NI): acc += np.exp(lg[g] - m)
                l = m + np.log(acc)
                out_re[i] = l.real; out_im[i] = l.imag


def log_psi(geo, codes, params, proj, use_rbm=True, nchunk=None):
    IMG, FL = geo.images(proj)
    out_re = np.empty(len(codes)); out_im = np.empty(len(codes))
    nchunk = nchunk or max(1, min(len(codes), nb.get_num_threads() * 64))
    _logpsi(codes, IMG, FL, np.ascontiguousarray(params['f'], np.float64), np.ascontiguousarray(params['Wre'], np.float64),
            np.ascontiguousarray(params['Wim'], np.float64), np.ascontiguousarray(params['bre'], np.float64),
            np.ascontiguousarray(params['bim'], np.float64), bool(use_rbm), nchunk, out_re, out_im)
    return out_re + 1j * out_im


# ---------------------------------------------------------------------------------------------------- scores
def real_guide(S, re, im):
    """best real combination of Re and Im (2x2 generalised eigenproblem, as rbmpp_table.py); returns g, c, im_weight."""
    HR = S.Hv(re); HI = S.Hv(im)
    A = np.array([[S.dot(re, HR), S.dot(re, HI)], [S.dot(im, HR), S.dot(im, HI)]]); A = 0.5 * (A + A.T)
    B = np.array([[S.dot(re, re), S.dot(re, im)], [S.dot(im, re), S.dot(im, im)]])
    imw = B[1, 1] / (B[0, 0] + B[1, 1])
    if B[1, 1] <= 1e-10 * B[0, 0]: c = np.array([1.0, 0.0])
    else:
        ev, ec = scipy_eigh(A, B); c = ec[:, 0]
    return c[0] * re + c[1] * im, c, float(imw), float((A[0, 0] + A[1, 1]) / (B[0, 0] + B[1, 1])), float(A[0, 0] / B[0, 0])


def wrong_sign(S, g, gs):
    """w_s of table scoring: p0 = n gs^2 / norm, ov = sum p0 s s0, w_s = (1 - |ov|)/2 ; also the plain Born weight of disagreement."""
    p0 = S.n * gs ** 2; p0 = p0 / p0.sum()
    s = np.where(g >= 0, 1.0, -1.0); s0 = np.where(gs >= 0, 1.0, -1.0)
    ov = float(np.sum(p0 * s * s0))
    return max(0.0, (1 - abs(ov)) / 2)


def sign_disagree(S, g1, g2, weight):
    """Born weight (sum n weight^2 normalised) of states where sign(g1) != sign(g2), minimised over the global sign."""
    p = S.n * weight ** 2; p = p / p.sum()
    s1 = np.where(g1 >= 0, 1.0, -1.0); s2 = np.where(g2 >= 0, 1.0, -1.0)
    ov = float(np.sum(p * s1 * s2)); return max(0.0, (1 - abs(ov)) / 2)
