"""ws8bf_lib.py: ADAPTIVE BACKFLOW SCORE (theory item 92d), kernels and tables.  Existing states and rows only.

Dictionary column (class A backflow, item 92b): for an UNORDERED site pair {i, j} and a feature phi_m (product of two spins, or one spin, at sites within Euclidean
distance 2 of i or of j, spins read in the IMAGE configuration z_g of the projection, as in ws8feat.py):
    C(x) = sum_g e_g sum_{orbit} phi_m(z_g) dD_g/df_ij / psi(x),   dD_g/df_ij = (Gd[i,j] + Gd[j,i]),  Gd[U[a], D[b]] = e det Fi[b, a]  (ppsum8lib.pp_valjac)
i.e. the first-order change of psi(x) = sum_g e_g det f_eff(z_g)[U,D] when f_eff(z) = f + lambda h(z), h_ij(z) = phi_m(z) (pair-wise, translation-tied).
TYING (stated exactly): the coefficient of (pair, feature) is shared over the 64 translations of the 8x8 torus (the pair {i,j} and its feature sites move together), and over
the two orderings of the pair (symmetric f).  Optional second tie ('D4'): also over the 8 point-group operations, summing the distinct translation columns of an orbit.
The stored f is NOT tied (2016 free parameters; only the projection symmetrises the state), so this is a stronger tie than the stored form has; the bond copies of the
reference are untied (256 individual bonds).
Null: the same columns with the image spins z_g replaced by a random +-1 field zeta_s(code) per row and site (hash), independent of the state.
"""
import os, sys, numpy as np, numba as nb
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ws8lib  # sets sys.path to ppsum8
import ppsum8lib as S
from ppsum8lib import _decode, _gj_inv, n, N, L

OPS = []   # 8 point operations on integer vectors (x, y)
for k in range(4):
    for refl in (0, 1):
        OPS.append((k, refl))


def _rot(v, k, refl):
    x, y = v
    if refl: x = -x
    for _ in range(k): x, y = -y, x
    return (x, y)


def _mod(v): return (v[0] % L, v[1] % L)


def _red(c): return c if c <= L // 2 else c - L   # minimal-image component (-3..4)


def _d2(v): return _red(v[0] % L) ** 2 + _red(v[1] % L) ** 2


def build_tables(rad2=4, singles=False):
    """items: for each directed displacement Delta (63 = site index of (dx,dy) != 0), the feature offset sets F (pairs of offsets, optionally singles), each mapped to a
    translation-tied column key.  Returns dict of arrays."""
    off_sites = [(ox, oy) for oy in range(L) for ox in range(L)]
    def osite(v): return (v[0] % L) + L * (v[1] % L)
    def key_T(D, F):
        """canonical key of (directed Delta D, offsets F relative to the first site): the same unordered pair read from its other site is (-D, F - D)."""
        D = _mod(D); a = (D, tuple(sorted(_mod(o) for o in F)))
        D2 = _mod((-D[0], -D[1])); F2 = tuple(sorted(_mod((o[0] - D[0], o[1] - D[1])) for o in F))
        b = (D2, F2)
        return min(a, b)
    def key_D4(D, F):
        return min(key_T(_rot(D, k, r), [_rot(o, k, r) for o in F]) for (k, r) in OPS)
    items = {}    # Delta -> list of (o1, o2 or -1)
    keysT = {}; keysD = {}
    colT = []     # ordered list of T keys
    nitem = np.zeros(N, np.int64)
    maxi = 0
    perD = []
    for dy in range(L):
        for dx in range(L):
            if (dx, dy) == (0, 0): perD.append(None); continue
            D = (dx, dy)
            S_ = [o for o in off_sites if _d2(o) <= rad2 or _d2((o[0] - dx, o[1] - dy)) <= rad2]
            lst = []
            if singles:
                for o in S_: lst.append((o, None))
            for p in range(len(S_)):
                for q in range(p + 1, len(S_)): lst.append((S_[p], S_[q]))
            perD.append((D, lst)); maxi = max(maxi, len(lst))
    # column ids
    Tid = {}; Did = {}
    ncell = 0
    itemcol = -np.ones((N, maxi), np.int64); o1 = np.zeros((N, maxi), np.int64); o2 = -np.ones((N, maxi), np.int64); nit = np.zeros(N, np.int64)
    for pd in perD:
        if pd is None: continue
        D, lst = pd; ds = osite(D)
        for m, (a, b) in enumerate(lst):
            F = [a] if b is None else [a, b]
            kT = key_T(D, F)
            if kT not in Tid: Tid[kT] = len(Tid)
            itemcol[ds, m] = Tid[kT]; o1[ds, m] = osite(a); o2[ds, m] = -1 if b is None else osite(b)
        nit[ds] = len(lst)
    nT = len(Tid)
    # D4 map of T columns
    D4of = -np.ones(nT, np.int64); dkeys = {}
    for kT, c in Tid.items():
        D, F = kT[0], list(kT[1])
        kd = key_D4(D, F)
        if kd not in dkeys: dkeys[kd] = len(dkeys)
        D4of[c] = dkeys[kd]
    # info per T column: (Delta, F)
    info = [None] * nT
    for kT, c in Tid.items(): info[c] = kT
    # shift table SH[a, osite] = site(a + offset)
    SH = np.zeros((N, N), np.int64)
    for a in range(N):
        ax, ay = a % L, a // L
        for o in range(N):
            SH[a, o] = ((ax + o % L) % L) + L * ((ay + o // L) % L)
    # directed class table: CLSD[i, j] = osite of displacement pos(j) - pos(i)
    CLSD = np.zeros((N, N), np.int64)
    for i in range(N):
        for j in range(N):
            CLSD[i, j] = ((j % L - i % L) % L) + L * ((j // L - i // L) % L)
    return dict(itemcol=itemcol, o1=o1, o2=o2, nit=nit, nT=nT, nD4=len(dkeys), D4of=D4of, info=info, SH=SH, CLSD=CLSD)


@nb.njit(cache=True)
def _mixh(x):
    x = (x + np.uint64(0x9E3779B97F4A7C15)); x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9); x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


@nb.njit(parallel=True, cache=True)
def pp_dict(f, codes, img, fl, itemcol, o1, o2, nit, SH, CLSD, nT, mode, seed):
    """mode 0: spins of the image configuration z_g; mode 1: random +-1 field zeta_s(code, seed), the same for every image (null); mode 2: z = 1 (feature = 1, derivative only: control).
    returns val (K,), cols (K, nT) = sum_g e_g sum_(a up, b down) c_ab phi_m(a)  [NOT yet divided by val], nsing."""
    K = codes.size; val = np.zeros(K); out = np.zeros((K, nT)); nsing = np.zeros(K, np.int64)
    for k in nb.prange(K):
        U = np.empty(n, np.int64); D = np.empty(n, np.int64); F = np.empty((n, n)); Fi = np.empty((n, n)); mp = np.empty(1)
        z = np.empty(N); P = np.empty((N, N)); code = codes[k]; s = 0.0
        zeta = np.empty(N)
        for t in range(N):
            h = _mixh(np.uint64(seed) + _mixh(code ^ (np.uint64(t) << np.uint64(8))))
            zeta[t] = 1.0 if ((h >> np.uint64(40)) & np.uint64(1)) else -1.0
        for g in range(img.shape[0]):
            e = _decode(code, img[g], fl[g], U, D); fmx = 0.0
            for a in range(n):
                for b in range(n):
                    v = f[U[a], D[b]]; F[a, b] = v
                    if abs(v) > fmx: fmx = abs(v)
            det = _gj_inv(F, Fi, mp); s += e * det
            if mp[0] <= 1e-10 * fmx:
                nsing[k] += 1; continue
            if mode == 0:
                for a in range(n):
                    z[U[a]] = 1.0; z[D[a]] = -1.0
            elif mode == 1:
                for t in range(N): z[t] = zeta[t]
            else:
                for t in range(N): z[t] = 1.0
            # P[ref, o] = z[ref + o]
            for r in range(N):
                for o in range(N): P[r, o] = z[SH[r, o]]
            for a in range(n):
                for b in range(n):
                    c = e * det * Fi[b, a]; ia = U[a]; ib = D[b]; ds = CLSD[ia, ib]
                    for m in range(nit[ds]):
                        q = o2[ds, m]
                        if q >= 0: out[k, itemcol[ds, m]] += c * P[ia, o1[ds, m]] * P[ia, q]
                        else: out[k, itemcol[ds, m]] += c * P[ia, o1[ds, m]]
        val[k] = s
    return val, out, nsing.sum()


def dict_cols(f, codes, tab, mode=0, seed=12345):
    codes = np.ascontiguousarray(codes, np.uint64)
    val, out, ns = pp_dict(np.ascontiguousarray(f, float), codes, S.IMG, S.FL, tab['itemcol'], tab['o1'], tab['o2'], tab['nit'], tab['SH'], tab['CLSD'], tab['nT'], mode, seed)
    return val, out / val[:, None], int(ns)


# ---------------------------------------------------------------------------------------------- known case (ANSWER.md eq. 19), bond level
@nb.njit(parallel=True, cache=True)
def pp_bondfirst(f, codes, img, fl, bi, bj):
    """per row and bond b=(i,j), sums over images of  e det * { (a+d) [first order D'[Delta_b]/D], A_b (a+d), A_b^par (a+d), sigma_i sigma_j, 1 } with A_b = antiparallel indicator (1 - s_i s_j)/2 of the IMAGE
    configuration, A^par = (1 + s_i s_j)/2.  a, d from the bond-transposition lookups of ws8seed.pp_zb (M_b = [[a, b], [c, d]]).  Returns val, X (K,nb) = sum e det A_b (a+d), Xp = same with A^par (broken sign),
    Dp = sum e det (a+d), J = sum e det s_i s_j, Dsum = sum e det."""
    K = codes.size; nb_ = bi.size
    val = np.zeros(K); X = np.zeros((K, nb_)); Xp = np.zeros((K, nb_)); Dp = np.zeros((K, nb_)); J = np.zeros((K, nb_)); nsing = np.zeros(K, np.int64)
    for k in nb.prange(K):
        U = np.empty(n, np.int64); D = np.empty(n, np.int64); F = np.empty((n, n)); Fi = np.empty((n, n)); mp = np.empty(1)
        posU = np.empty(N, np.int64); posD = np.empty(N, np.int64); Ac = np.empty((N, n)); Bc = np.empty((n, N)); code = codes[k]; s = 0.0
        for g in range(img.shape[0]):
            e = _decode(code, img[g], fl[g], U, D); fmx = 0.0
            for a in range(n):
                for b in range(n):
                    v = f[U[a], D[b]]; F[a, b] = v
                    if abs(v) > fmx: fmx = abs(v)
            det = _gj_inv(F, Fi, mp); s += e * det
            if mp[0] <= 1e-10 * fmx:
                nsing[k] += 1; continue
            for t in range(N):
                posU[t] = -1; posD[t] = -1
            for a in range(n):
                posU[U[a]] = a; posD[D[a]] = a
            for r in range(N):
                for a in range(n):
                    t = 0.0
                    for b in range(n): t += f[r, D[b]] * Fi[b, a]
                    Ac[r, a] = t
            for b in range(n):
                for t in range(N):
                    x = 0.0
                    for a in range(n): x += Fi[b, a] * f[U[a], t]
                    Bc[b, t] = x
            ed = e * det
            for q in range(nb_):
                i = bi[q]; j = bj[q]; kap = -f[i, j]
                vM = 0.0; vA = 0.0; vB = 0.0
                for m in range(4):
                    if m == 0: s_ = i; t_ = i; sg = 1.0
                    elif m == 1: s_ = j; t_ = j; sg = 1.0
                    elif m == 2: s_ = i; t_ = j; sg = -1.0
                    else: s_ = j; t_ = i; sg = -1.0
                    if posD[s_] >= 0 and posU[t_] >= 0: vM += sg * Fi[posD[s_], posU[t_]]
                    if posU[t_] >= 0: vA += sg * Ac[s_, posU[t_]]
                    if posD[s_] >= 0: vB += sg * Bc[posD[s_], t_]
                p1 = -vA + kap * vM; p4 = -vB + kap * vM
                zi = 1.0 if posU[i] >= 0 else -1.0; zj = 1.0 if posU[j] >= 0 else -1.0
                ss = zi * zj; anti = 0.5 * (1.0 - ss); par = 0.5 * (1.0 + ss)
                first = p1 + p4
                Dp[k, q] += ed * first; X[k, q] += ed * anti * first; Xp[k, q] += ed * par * first; J[k, q] += ed * ss
        val[k] = s
    return val, X, Xp, Dp, J, nsing.sum()


def bondfirst(f, codes):
    codes = np.ascontiguousarray(codes, np.uint64)
    val, X, Xp, Dp, J, ns = pp_bondfirst(np.ascontiguousarray(f, float), codes, S.IMG, S.FL, S.BI, S.BJ)
    v = val[:, None]
    return val, X / v, Xp / v, Dp / v, J / v, int(ns)
