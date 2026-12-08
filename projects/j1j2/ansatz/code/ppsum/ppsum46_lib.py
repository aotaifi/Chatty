"""ppsum46_lib.py: exact machinery for sums of symmetry-projected pair products on an LX x LY torus (default 4x6; PPSUM_GEOM=4x4 for the
cross-check against ppsum_lib.py).  J1-J2 Heisenberg, J2/J1 = 0.5, S^z = 0.  Site i = x + LX y.

Conventions (as ppsum_lib.py): psi_f(x) = eps(x) det f[U(x), D(x)], U, D = up / down sites increasing, eps = (-1)^{#(down j, up i), j < i}.
Group G (192 at 4x6): LX*LY translations x {E, Rx: x->-x, Ry: y->-y, I} about site 0 x spin flip.  Action on configurations: (g x) carries
x's spin on site i to site p_g[i] (then all spins flipped if g has the flip).  (T_g v)(x) = v(g^{-1} x); characters
chi(g) = <gs|T_g|gs> of the exact full-space ground state (measured, cached in <run>/sector.json).
Sector basis (orthonormal): e_r = n_r^{-1/2} sum_{x in orbit(r)} s(x) |x>, s(g r) = chi(g), r = smallest-rank member of a COMPATIBLE orbit
(chi = +1 on the stabiliser).  A sector vector is stored by its coordinates v_r = <e_r|v>; full amplitude v(x) = s(x) v_r / sqrt(n_r).
P psi_f (the projection onto the sector, = S_chi[psi_f] / |G| up to normalisation) has coordinates u_r = n_r^{-1/2} sum_{x in orb r} s(x) psi_f(x).
H restricted to the sector: H_red[r', r] = sqrt(n_r / n_r') sum_{y in orb r'} s(y) H(y, r).
Fixed node (ten Haaf), evaluated in the sector: with a guide in the sector the FN Hamiltonian commutes with G and its (gauged-positive)
ground state lies in the guide's own sector, so the sector FN energy equals the full-space one (checked at 4x4 against ppsum_lib).
"""
import os, json, time
import numpy as np
import numba as nb
import scipy.sparse as sp
import scipy.sparse.linalg as sl

GEOM = os.environ.get('PPSUM_GEOM', '4x6')
LX, LY = map(int, GEOM.split('x'))
N = LX * LY; NUP = N // 2; J2 = 0.5
FULL = (1 << N) - 1


def site(x, y):
    return (x % LX) + LX * (y % LY)


# bonds with their class: 0 = J1 along x, 1 = J1 along y, 2 = J2 (1,1), 3 = J2 (1,-1)
BONDS = []
for y in range(LY):
    for x in range(LX):
        for kind, (dx, dy) in enumerate(((1, 0), (0, 1), (1, 1), (1, -1))):
            BONDS.append((site(x, y), site(x + dx, y + dy), 1.0 if kind < 2 else J2, kind))
assert len({tuple(sorted(b[:2])) for b in BONDS}) == len(BONDS)
BA = np.array([b[0] for b in BONDS], np.int64); BB = np.array([b[1] for b in BONDS], np.int64)
BJ = np.array([b[2] for b in BONDS]); BK = np.array([b[3] for b in BONDS], np.int64)
NB = len(BONDS)

# ---------------- basis ----------------
_all = np.arange(1 << N, dtype=np.int64)


@nb.njit(cache=True)
def _popc(a):
    out = np.empty(a.size, np.int8)
    for k in range(a.size):
        v = a[k]; c = 0
        while v:
            v &= v - 1; c += 1
        out[k] = c
    return out


MASK = _all[_popc(_all) == NUP]; del _all
DIM = MASK.size
RANK = np.full(1 << N, -1, np.int32); RANK[MASK] = np.arange(DIM, dtype=np.int32)


@nb.njit(parallel=True, cache=True)
def _diag(mask, ba, bb, bj):
    out = np.zeros(mask.size)
    for k in nb.prange(mask.size):
        m = mask[k]; s = 0.0
        for b in range(ba.size):
            s += bj[b] * (0.25 if ((m >> ba[b]) & 1) == ((m >> bb[b]) & 1) else -0.25)
        out[k] = s
    return out


HDIAG_FULL = _diag(MASK, BA, BB, BJ)


@nb.njit(parallel=True, cache=True)
def _matvec_full(v, mask, rank, diag, ba, bb, bj):
    out = np.empty_like(v)
    for k in nb.prange(mask.size):
        m = mask[k]; s = diag[k] * v[k]
        for b in range(ba.size):
            if ((m >> ba[b]) & 1) != ((m >> bb[b]) & 1):
                s += 0.5 * bj[b] * v[rank[m ^ ((1 << ba[b]) | (1 << bb[b]))]]
        out[k] = s
    return out


def H_full(v):
    return _matvec_full(np.ascontiguousarray(v, dtype=np.float64), MASK, RANK, HDIAG_FULL, BA, BB, BJ)


def ground_state_full(k=2, tol=1e-13):
    op = sl.LinearOperator((DIM, DIM), matvec=H_full, dtype=np.float64)
    e, v = sl.eigsh(op, k=k, which='SA', tol=tol, v0=np.ones(DIM) + 0.01 * np.random.default_rng(0).normal(size=DIM))
    o = np.argsort(e); e, v = e[o], v[:, o]
    return e, v[:, 0] / np.linalg.norm(v[:, 0])


# ---------------- lattice symmetry ----------------
def _group():
    pg = []
    for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):      # E, Rx, Ry, I about site 0
        p = np.empty(N, np.int64)
        for y in range(LY):
            for x in range(LX):
                p[site(x, y)] = site(sx * x, sy * y)
        pg.append(p)
    P, F, LAB = [], [], []
    for tx in range(LX):
        for ty in range(LY):
            t = np.array([site(i % LX + tx, i // LX + ty) for i in range(N)])
            for ip, p in enumerate(pg):
                for fl in (0, 1):
                    P.append(t[p]); F.append(fl); LAB.append((tx, ty, ip, fl))    # first point group, then translation
    return np.array(P), np.array(F, np.int64), LAB


GP, GF, GLAB = _group()
NG = len(GP)
PG_NAMES = ['E', 'Rx', 'Ry', 'I']


@nb.njit(cache=True)
def _img(m, p, fl, n, full):
    o = 0
    for i in range(n):
        if (m >> i) & 1:
            o |= 1 << p[i]
    if fl:
        o = (~o) & full
    return o


@nb.njit(parallel=True, cache=True)
def _image_ranks(mask, rank, p, fl, n, full):
    out = np.empty(mask.size, np.int32)
    for k in nb.prange(mask.size):
        out[k] = rank[_img(mask[k], p, fl, n, full)]
    return out


def image_ranks(g):
    return _image_ranks(MASK, RANK, GP[g], GF[g], N, FULL)


def characters_full(v):
    v = v / np.linalg.norm(v)
    return np.array([v @ v[image_ranks(g)] for g in range(NG)])


@nb.njit(parallel=True, cache=True)
def _orbit_scan(mask, rank, gp, gf, chi, n, full):
    """per config: rank of the orbit's smallest member, s = chi(g) of an element g with g x = rep (so x = g^{-1} rep, chi(g^{-1}) = chi(g)),
    and (for reps) bad = 1 if some stabiliser element has chi = -1."""
    D = mask.size
    rep = np.empty(D, np.int32); s = np.empty(D, np.int8); bad = np.zeros(D, np.int8); stab = np.zeros(D, np.int32)
    for k in nb.prange(D):
        best = rank[mask[k]]; sb = 1
        for g in range(gp.shape[0]):
            r = rank[_img(mask[k], gp[g], gf[g], n, full)]
            if r < best:
                best = r; sb = 1 if chi[g] > 0 else -1
            if r == k:
                stab[k] += 1
                if chi[g] < 0:
                    bad[k] = 1
        rep[k] = best; s[k] = sb
    return rep, s, bad, stab


class Sector:
    """the ground state's symmetry sector: reps, phases, reduced H; built from the characters chi (length NG, +-1)."""

    def __init__(self, chi):
        t0 = time.time()
        self.chi = np.asarray(chi, dtype=np.float64)
        rep, s, bad, stab = _orbit_scan(MASK, RANK, GP, GF, self.chi, N, FULL)
        isrep = rep == np.arange(DIM)
        good = isrep & (bad == 0)
        self.reps = np.nonzero(good)[0].astype(np.int64)
        self.M = len(self.reps)
        ridx = -np.ones(DIM, np.int32); ridx[self.reps] = np.arange(self.M, dtype=np.int32)
        self.REPIDX = ridx[rep]                                   # -1 for configurations in incompatible orbits
        self.S = s
        self.norb = (NG // stab[self.reps]).astype(np.int64)
        cnt = np.bincount(self.REPIDX[self.REPIDX >= 0], minlength=self.M)
        assert np.array_equal(cnt, self.norb), 'orbit sizes'
        self.conf = np.nonzero(self.REPIDX >= 0)[0].astype(np.int64)  # configurations entering P psi_f
        self.conf_mask = MASK[self.conf]
        self.conf_rep = self.REPIDX[self.conf].astype(np.int64)
        self.conf_w = s[self.conf] / np.sqrt(self.norb[self.conf_rep])   # s(x) / sqrt(n_r)
        self.n_incompat_orbits = int((isrep & (bad == 1)).sum())
        self._build_H()
        self.build_wall = time.time() - t0

    def _build_H(self):
        rr, cc, ss, jj, rat = _red_elements(self.reps, MASK, RANK, self.REPIDX, self.S, self.norb, BA, BB, BJ)
        self.el = dict(r=rr, c=cc, s=ss.astype(np.float64), J=jj, ratio=rat)    # element (row r' = rr, col r = cc): sqrt(n_r/n_r') s(y) J/2
        self.diag = HDIAG_FULL[self.reps]
        off = sp.csr_matrix((rat * ss * 0.5 * jj, (rr, cc)), shape=(self.M, self.M))
        Hm = off + sp.diags(self.diag)
        self.H_asym = float(abs(Hm - Hm.T).max()) if Hm.nnz else 0.0
        self.H = ((Hm + Hm.T) * 0.5).tocsr()

    # ---- vectors in sector coordinates
    def project(self, psi_conf):
        """psi given on self.conf (full amplitudes) -> sector coordinates."""
        return np.bincount(self.conf_rep, weights=self.conf_w * psi_conf, minlength=self.M)

    def from_full(self, v):
        return self.project(v[self.conf])

    def to_full(self, c):
        out = np.zeros(DIM); out[self.conf] = c[self.conf_rep] * self.conf_w
        return out

    def ground_state(self):
        e, v = sl.eigsh(self.H, k=1, which='SA', tol=1e-14, v0=np.ones(self.M))
        v = v[:, 0]; v /= np.linalg.norm(v)
        return e[0], v

    def energy(self, v):
        return float(v @ (self.H @ v) / (v @ v))

    def sign_error(self, v, gs):
        w = gs ** 2 / (gs @ gs); s = np.where(np.abs(v) > 1e-10 * np.abs(v).max(), np.sign(v), 0.0); g = np.sign(gs)   # numerical zeros of v count as wrong
        return float(min(w[s != g].sum(), w[-s != g].sum()))

    def fixed_node(self, v, tol=1e-12, broken=False):
        a = v / np.sqrt(self.norb)                               # full amplitude at the rep
        aa = np.abs(a); keep = aa > tol * aa.max()
        idx = np.nonzero(keep)[0]; sub = -np.ones(self.M, np.int64); sub[idx] = np.arange(len(idx))
        e = self.el; r, c = e['r'], e['c']
        ok = keep[r] & keep[c]
        r, c, s, J, rat = r[ok], c[ok], e['s'][ok], e['J'][ok], e['ratio'][ok]
        viol = s * a[r] * a[c] > 0                               # H(y, x) v(y) v(x) > 0, H(y,x) = J/2 > 0, v(y) = s a_r'
        V = np.zeros(self.M)
        if not broken:
            np.add.at(V, c[viol], 0.5 * J[viol] * s[viol] * a[r[viol]] / a[c[viol]])
        K = sp.csr_matrix((rat[~viol] * s[~viol] * 0.5 * J[~viol], (sub[r[~viol]], sub[c[~viol]])), shape=(len(idx), len(idx)))
        Hf = (K + K.T) * 0.5 + sp.diags(self.diag[idx] + V[idx])
        ev = sl.eigsh(Hf, k=1, which='SA', tol=1e-13, v0=np.abs(v[idx]) + 1e-3)[0]
        return float(ev[0])

    def opt_step(self, v):
        """exact signed step (1 - a (H - E)) v, optimal a (2x2 Krylov); v normalised."""
        v = v / np.linalg.norm(v)
        Hv = self.H @ v; E = v @ Hv
        r = Hv - E * v; nr = np.linalg.norm(r); q = r / nr; Hq = self.H @ q
        Mm = np.array([[E, q @ Hv], [q @ Hv, q @ Hq]])
        ev, U = np.linalg.eigh(Mm)
        c = U[:, 0]; c = c / c[0]
        a = -c[1] / nr
        return v + c[1] * q, a, ev[0]

    def lanczos_energy(self, v, p):
        Q = [v / np.linalg.norm(v)]
        for k in range(p):
            w = self.H @ Q[-1]
            for _ in range(2):
                for q in Q:
                    w -= (q @ w) * q
            Q.append(w / np.linalg.norm(w))
        Q = np.array(Q); Mm = Q @ (self.H @ Q.T)
        ev, U = np.linalg.eigh((Mm + Mm.T) / 2)
        return ev[0], U[:, 0] @ Q


@nb.njit(cache=True)
def _red_elements(reps, mask, rank, repidx, s, norb, ba, bb, bj):
    nmax = reps.size * ba.size
    rr = np.empty(nmax, np.int64); cc = np.empty(nmax, np.int64); ss = np.empty(nmax, np.int8)
    jj = np.empty(nmax); rat = np.empty(nmax); k = 0
    for ir in range(reps.size):
        m = mask[reps[ir]]
        for b in range(ba.size):
            if ((m >> ba[b]) & 1) != ((m >> bb[b]) & 1):
                y = rank[m ^ ((1 << ba[b]) | (1 << bb[b]))]
                rp = repidx[y]
                if rp < 0:
                    continue
                rr[k] = rp; cc[k] = ir; ss[k] = s[y]; jj[k] = bj[b]; rat[k] = np.sqrt(norb[ir] / norb[rp]); k += 1
    return rr[:k], cc[:k], ss[:k], jj[:k], rat[:k]


def load_or_make_sector(rundir, log=print):
    """characters of the exact full-space ground state, cached in <rundir>/sector.json (E0, gap, chi, sector stats)."""
    pth = os.path.join(rundir, f'sector_{GEOM}.json')
    if os.path.exists(pth):
        d = json.load(open(pth)); chi = np.array(d['chi'])
    else:
        t0 = time.time()
        e, gs = ground_state_full()
        chi = characters_full(gs)
        d = dict(geom=GEOM, DIM=int(DIM), E0_full=float(e[0]), E1_full=float(e[1]), gap=float(e[1] - e[0]), chi=[float(c) for c in chi],
                 chi_dev_from_pm1=float(np.abs(np.abs(chi) - 1).max()), wall_s=time.time() - t0)
        log(f"full-space ED {GEOM}: DIM {DIM}, E0/N {e[0]/N:.10f}, gap {e[1]-e[0]:.3e}, max||chi|-1| {d['chi_dev_from_pm1']:.1e}, {d['wall_s']:.0f}s")
        assert d['chi_dev_from_pm1'] < 1e-8, 'ground state not in a one-dimensional sector'
        chi = np.sign(chi)
        d['chi'] = [float(c) for c in chi]
        json.dump(d, open(pth, 'w'), indent=1)
    return d, Sector(np.sign(chi))


# ---------------- pair products (numba) ----------------
@nb.njit(cache=True)
def _decode(m, n, U, D):
    nu = 0; nd = 0; par = 0
    for i in range(n):
        if (m >> i) & 1:
            U[nu] = i; nu += 1; par += nd
        else:
            D[nd] = i; nd += 1
    return 1.0 - 2.0 * (par & 1)


@nb.njit(cache=True)
def _lu_det(A):
    n = A.shape[0]; det = 1.0
    for k in range(n):
        p = k; mx = abs(A[k, k])
        for i in range(k + 1, n):
            if abs(A[i, k]) > mx:
                mx = abs(A[i, k]); p = i
        if mx == 0.0:
            return 0.0
        if p != k:
            for j in range(n):
                t = A[k, j]; A[k, j] = A[p, j]; A[p, j] = t
            det = -det
        piv = A[k, k]; det *= piv; inv = 1.0 / piv
        for i in range(k + 1, n):
            l = A[i, k] * inv
            if l != 0.0:
                for j in range(k + 1, n):
                    A[i, j] -= l * A[k, j]
    return det


@nb.njit(cache=True)
def _gj_inv(A, Ainv):
    """Gauss-Jordan with partial pivoting; returns det (0 if an exactly zero pivot), Ainv = A^{-1}. A destroyed."""
    n = A.shape[0]; det = 1.0
    for i in range(n):
        for j in range(n):
            Ainv[i, j] = 1.0 if i == j else 0.0
    for k in range(n):
        p = k; mx = abs(A[k, k])
        for i in range(k + 1, n):
            if abs(A[i, k]) > mx:
                mx = abs(A[i, k]); p = i
        if mx == 0.0:
            return 0.0
        if p != k:
            for j in range(n):
                t = A[k, j]; A[k, j] = A[p, j]; A[p, j] = t
                t = Ainv[k, j]; Ainv[k, j] = Ainv[p, j]; Ainv[p, j] = t
            det = -det
        piv = A[k, k]; det *= piv; inv = 1.0 / piv
        for j in range(n):
            A[k, j] *= inv; Ainv[k, j] *= inv
        for i in range(n):
            if i != k:
                l = A[i, k]
                if l != 0.0:
                    for j in range(n):
                        A[i, j] -= l * A[k, j]; Ainv[i, j] -= l * Ainv[k, j]
    return det


@nb.njit(parallel=True, cache=True)
def pp_values(f, conf_mask, n, nup, nchunk):
    D = conf_mask.size; out = np.empty(D); ch = (D + nchunk - 1) // nchunk
    for c in nb.prange(nchunk):
        U = np.empty(nup, np.int64); Dn = np.empty(nup, np.int64); F = np.empty((nup, nup))
        for k in range(c * ch, min(D, (c + 1) * ch)):
            e = _decode(conf_mask[k], n, U, Dn)
            for a in range(nup):
                for b in range(nup):
                    F[a, b] = f[U[a], Dn[b]]
            out[k] = e * _lu_det(F)
    return out


@nb.njit(parallel=True, cache=True)
def pp_grad(f, conf_mask, W, n, nup, nchunk, had_tol):
    """d/df of sum_x W(x) psi_f(x).  G(x) = d psi/dF = eps det F F^{-T}; rows with |det| <= had_tol * prod(row norms) use the SVD adjugate."""
    D = conf_mask.size; ch = (D + nchunk - 1) // nchunk
    acc = np.zeros((nchunk, n, n)); nsvd = np.zeros(nchunk, np.int64)
    for c in nb.prange(nchunk):
        U = np.empty(nup, np.int64); Dn = np.empty(nup, np.int64); F = np.empty((nup, nup)); F0 = np.empty((nup, nup)); Fi = np.empty((nup, nup))
        G = np.empty((nup, nup))
        for k in range(c * ch, min(D, (c + 1) * ch)):
            w = W[k]
            if w == 0.0:
                continue
            e = _decode(conf_mask[k], n, U, Dn)
            had = 1.0
            for a in range(nup):
                rn = 0.0
                for b in range(nup):
                    v = f[U[a], Dn[b]]; F[a, b] = v; F0[a, b] = v; rn += v * v
                had *= np.sqrt(rn)
            det = _gj_inv(F, Fi)
            if abs(det) > had_tol * had:
                for a in range(nup):
                    for b in range(nup):
                        G[a, b] = det * Fi[b, a]
            else:
                nsvd[c] += 1
                Us, s, Vt = np.linalg.svd(F0)
                sgn = np.linalg.det(Us) * np.linalg.det(Vt)
                co = np.empty(nup)
                for i in range(nup):
                    pr = 1.0
                    for j in range(nup):
                        if j != i:
                            pr *= s[j]
                    co[i] = pr
                for a in range(nup):
                    for b in range(nup):
                        t = 0.0
                        for i in range(nup):
                            t += Us[a, i] * co[i] * Vt[i, b]
                        G[a, b] = sgn * t
            we = w * e
            for a in range(nup):
                for b in range(nup):
                    acc[c, U[a], Dn[b]] += we * G[a, b]
    return acc.sum(0), nsvd.sum()


NCHUNK = int(os.environ.get('PPSUM_NCHUNK', '64'))


def psi_f_conf(f, sec):
    return pp_values(np.ascontiguousarray(f, dtype=np.float64), sec.conf_mask, N, NUP, NCHUNK)


def psi_f_full(f):
    return pp_values(np.ascontiguousarray(f, dtype=np.float64), MASK, N, NUP, NCHUNK)


def grad_conf(f, W, sec, had_tol=1e-7):
    return pp_grad(np.ascontiguousarray(f, dtype=np.float64), sec.conf_mask, W, N, NUP, NCHUNK, had_tol)


def grad_full(f, W, had_tol=1e-7):
    return pp_grad(np.ascontiguousarray(f, dtype=np.float64), MASK, W, N, NUP, NCHUNK, had_tol)


def swap_f(f, a, b, rows_only=False):
    p = np.arange(N); p[a], p[b] = b, a
    return f[p] if rows_only else f[np.ix_(p, p)]


def bond_class_reps():
    """one representative bond per orbit of bonds under the point group x translations (spin flip acts trivially on bonds)."""
    seen = {}; reps = []
    for (a, b, J, kind) in BONDS:
        key = frozenset((a, b))
        if key in seen:
            continue
        orb = set()
        for g in range(NG):
            p = GP[g]; orb.add(frozenset((int(p[a]), int(p[b]))))
        cls = len(reps); reps.append((a, b, J, kind, len(orb)))
        for o in orb:
            seen[o] = cls
    return reps, seen
