"""pp_hop3.py: three-exchange ratio kernel, two-hop guide and moments of a PURE pair product (one determinant, no projection, no RBM).

psi(x) = eps(x) det f[U(x), D(x)]   (U / D = up / down sites of x in increasing order, eps = (-1)^{sum over up sites of the down sites before it};
the same function as pp2_lemma.PP2(f, proj='none').logB, checked in pp_hop3_known.py).

Ratio kernel (theory doc item 34a with the review of 2026-12-08: net flip sets and (-1)^k; toys/geminal_minor_adversarial.py conventions):
  F = f[U, D], G = F^-1 (rows down sites, cols up sites),  X = G f[U, U],  W = f[D, D] G,  Q = f[D, U] - f[D, D] G f[U, U]
  M(x) = [[G, -X], [W, Q]]  stored site-indexed as M4[0..3][d, u] = G, -X, W, Q  (zero outside D x U).
  For ANY configuration x' in the S^z sector: A = net up->down sites, B = net down->up sites (k = |A| = |B|),
      psi(x')/psi(x) = (-1)^k det [[M4[0][B, A], M4[1][B, A]], [M4[2][B, A], M4[3][B, A]]]       (same order of A, B in both blocks)
  Exchanges that undo each other drop out of the net sets; several exchange paths to one endpoint are one endpoint (flip mask x ^ x').

Endpoints are flip masks (uint64, N <= 64).  Powers of H on the endpoint tree of a walker x (H = J1-J2 Heisenberg in the Sz basis,
H_zz = 1/4 sum_b J_b z_i z_j, H_{z, z^b} = J_b / 2 for an antiparallel bond b), all divided by psi(x):
  P0(v) = psi(v)/psi(x),  P_{m+1}(v) = H_vv P_m(v) + sum_b HW_b P_m(v^b).
Two-hop guide (mode 'Q2'):  G(v) = Re[ w psi(x) (p0 P0 + c1 (P1 - E P0) + c2 (P2 - 2E P1 + E^2 P0))(v) ],  v = x and every one-exchange neighbour y of x.
  c2 = 0, p0 = 1, c1 = alpha: mode K / X1 (Re[w B (1 + alpha (E_L - E))]) exactly.   round2_coeffs(): (1 + a2 (H - E2)) (1 + a1 (H - E1)) in this form.
  G(y) needs P2(y), i.e. psi at every endpoint up to THREE exchanges from x.

Fast kernel (hop3_walker, depth 3, used by the guide):
  S1 = {x} + {y_a} + the one-net-exchange endpoints of two-exchange paths through a shared site   (masks of popcount 0 / 2, sorted, unique)
  S2 = the two-net-exchange endpoints (popcount 4) = disjoint pairs {a, b} of antiparallel bonds of x   (sorted, unique; plaquettes reached by
       two pairs are one endpoint)
  P1 on S1: sum over all NB bonds c antiparallel at z, endpoints of net k' <= 2 (4 x 4 minors).
  P1 on S2: c disjoint from the four net sites (k' = 3): 6 x 6 minor [[A_z, B_c], [C_c, D_c]] (A_z = z's 4 x 4 minor, rows/cols of c appended), LU det
            (a division-free Laplace / Cauchy-Binet form lost ~4 digits on rows near a node of psi at 4x4: 1.8e-8 vs 6e-13);
            c touching a net site (k' <= 2, undone exchanges cancel): 4 x 4 minor from the mask.
  P2 on {x} + {y_a} and P3 at x by lookup (searchsorted) of v^b in S1 / S2; every lookup must hit (miss counter returned, must be 0).
Generic kernel (hopD_walker, any depth D, slow, reference and moments): BFS of unique masks T_j (<= j exchanges), dets of padded 2D x 2D minors.

Moments of psi from its own Born rows x ~ |psi|^2 (exact identity when summed over the whole sector with weights |psi|^2):
  <H^{2m}> = E[|P_m(x)|^2],  <H^{2m+1}> = E[Re conj(P_m) P_{m+1}];  depth 3 gives k <= 6, depth 4 gives k <= 7 (and 8).
"""
import functools
import os
import sys
import time
import numpy as np
import jax
import jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

SENT = np.uint64(0xFFFFFFFFFFFFFFFF)
BROKEN = (None, 'no_sign', 'no_net', 'no_dedup')   # TEST ONLY: drop (-1)^k / ignore net-set cancellation (minor from the path's bonds) / -


# ------------------------------------------------------------------------------------------ lattice, parameters
class Lat:
    """J1-J2 square lattice L x L, PBC, bonds as pp2_lemma.Lat (J1 then J2; site = x + L y)."""
    def __init__(self, L, J2=0.5):
        import pp2_lemma as PL
        lt = PL.Lat(L, 'none', J2)
        self.L = L; self.N = lt.N; self.n = lt.n; self.NB = lt.NB
        self.BI = np.asarray(lt.BI, np.int32); self.BJ = np.asarray(lt.BJ, np.int32); self.JB = np.asarray(lt.JB, np.float64); self.HW = self.JB / 2.0
        self.INC = np.asarray(lt.INC, np.int32)
        assert self.N <= 64, 'flip masks are uint64'
        self.MB = (np.uint64(1) << self.BI.astype(np.uint64)) | (np.uint64(1) << self.BJ.astype(np.uint64))


def load_pp(path):
    """pure pair product npz (pp8_pure trainer: f, proj 'none', rbm False) -> (f (N, N), L)."""
    z = np.load(path); assert str(z['proj']) == 'none' and not bool(z['rbm']), (str(z['proj']), bool(z['rbm']))
    f = np.asarray(z['f']); N = f.shape[0]; return f, int(round(np.sqrt(N)))


def round2_coeffs(a1, E1, a2, E2, E=None):
    """(1 + a2 (H - E2)) (1 + a1 (H - E1)) = p0 + c1 (H - E) + c2 (H - E)^2 with E = E1 (default) -> (p0, c1, c2, E)."""
    E = E1 if E is None else E
    # in h = H - E:  (1 + a1 (h + E - E1)) (1 + a2 (h + E - E2))
    u1 = 1.0 + a1 * (E - E1); u2 = 1.0 + a2 * (E - E2)
    return u1 * u2, a1 * u2 + a2 * u1, a1 * a2, E


# ------------------------------------------------------------------------------------------ numpy reference (direct determinants)
def eps_np(X):
    up = np.asarray(X) > 0; dn = ~up; cD = np.cumsum(dn, 1) - dn
    return 1 - 2 * (np.sum(up * cD, 1) % 2)


def psi_np(f, X):
    """direct psi(X) for rows X (K, N) +-1 -> (sign/phase (K,), ln|psi| (K,))."""
    X = np.asarray(X); n = X.shape[1] // 2
    o = np.argsort(-X, axis=1, kind='stable'); U = o[:, :n]; D = o[:, n:]
    F = f[U[:, :, None], D[:, None, :]]; s, ld = np.linalg.slogdet(F)
    return s * eps_np(X), ld


def M4_np(f, x):
    x = np.asarray(x); n = len(x) // 2; U = np.flatnonzero(x > 0); D = np.flatnonzero(x < 0)
    F = f[np.ix_(U, D)]; G = np.linalg.inv(F); fUU = f[np.ix_(U, U)]; fDD = f[np.ix_(D, D)]; fDU = f[np.ix_(D, U)]
    Xm = G @ fUU; Wm = fDD @ G; Qm = fDU - Wm @ fUU
    M4 = np.zeros((4, len(x), len(x)), np.result_type(f.dtype, np.float64))
    for k, B in enumerate((G, -Xm, Wm, Qm)): M4[k][np.ix_(D, U)] = B
    return M4


def ratio_np(M4, A, B, sign=True):
    k = len(A); assert len(B) == k
    if k == 0: return 1.0
    K = np.empty((2 * k, 2 * k), M4.dtype)
    for rb in range(2):
        for cb in range(2):
            K[rb * k:(rb + 1) * k, cb * k:(cb + 1) * k] = M4[2 * rb + cb][np.ix_(B, A)]
    return (-1) ** k * np.linalg.det(K) if sign else np.linalg.det(K)


# ------------------------------------------------------------------------------------------ JAX pieces
def _bit(s): return jnp.left_shift(jnp.uint64(1), jnp.asarray(s).astype(jnp.uint64))


def _bits(mask, nb):
    """lowest nb set bits of uint64 masks (...,) -> sites (..., nb) int32 (0 where invalid), valid (..., nb)."""
    m = mask; S = []; V = []
    for _ in range(nb):
        lsb = m & (~m + jnp.uint64(1)); v = m != 0
        s = jax.lax.population_count(lsb - jnp.uint64(1)).astype(jnp.int32)
        S.append(jnp.where(v, s, 0)); V.append(v); m = m ^ lsb
    return jnp.stack(S, -1), jnp.stack(V, -1)


def _net(mask, x, kmax):
    """net flip sets of x -> x ^ mask: A (..., kmax) up sites of x that flip, B (..., kmax) down sites, valid (..., kmax), k (...).  Compact (valid first)."""
    S, V = _bits(mask, 2 * kmax); xs = x[S]
    isu = V & (xs > 0); isd = V & (xs < 0)
    iu = jnp.cumsum(isu, -1) - 1; idd = jnp.cumsum(isd, -1) - 1
    A = []; B = []; VA = []
    for p in range(kmax):
        su = isu & (iu == p); sd = isd & (idd == p)
        A.append(jnp.sum(jnp.where(su, S, 0), -1)); B.append(jnp.sum(jnp.where(sd, S, 0), -1)); VA.append(jnp.any(su, -1))
    k = jnp.sum(isu, -1)
    return jnp.stack(A, -1), jnp.stack(B, -1), jnp.stack(VA, -1), k


def _minor(M4, A, B, V):
    """padded minor (..., 2K, 2K): rows (rb, B_q), cols (cb, A_p); identity on invalid slots (compact, so aligned)."""
    K = A.shape[-1]; rows = []
    for rb in range(2):
        for q in range(K):
            row = []
            for cb in range(2):
                for p in range(K):
                    ok = V[..., q] & V[..., p]
                    val = M4[2 * rb + cb][B[..., q], A[..., p]]
                    row.append(jnp.where(ok, val, jnp.asarray(1.0 if (rb == cb and q == p) else 0.0, M4.dtype)))
            rows.append(jnp.stack(row, -1))
    return jnp.stack(rows, -2)


def _det4(K):
    m2 = lambda r0, r1, c0, c1: K[..., r0, c0] * K[..., r1, c1] - K[..., r0, c1] * K[..., r1, c0]
    return (m2(0, 1, 0, 1) * m2(2, 3, 2, 3) - m2(0, 1, 0, 2) * m2(2, 3, 1, 3) + m2(0, 1, 0, 3) * m2(2, 3, 1, 2)
            + m2(0, 1, 1, 2) * m2(2, 3, 0, 3) - m2(0, 1, 1, 3) * m2(2, 3, 0, 2) + m2(0, 1, 2, 3) * m2(2, 3, 0, 1))


def _ratio_mask(M4, x, mask, kmax, broken=None):
    """psi(x ^ mask)/psi(x) from the net flip sets (k <= kmax)."""
    A, B, V, k = _net(mask, x, kmax); Km = _minor(M4, A, B, V)
    d = Km[..., 0, 0] * Km[..., 1, 1] - Km[..., 0, 1] * Km[..., 1, 0] if kmax == 1 else jnp.linalg.det(Km)      # LU (Laplace expansions lose ~4 digits near nodes)
    if broken == 'no_sign': return d
    return jnp.where(k % 2 == 1, -d, d)


def build_M4(f, x):
    """x (N,) real +-1 -> M4 (4, N, N), phase/sign of psi(x), ln|psi(x)|."""
    N = x.shape[0]; n = N // 2
    o = jnp.argsort(-x, stable=True); U = o[:n]; D = o[n:]
    F = f[U[:, None], D[None, :]]; G = jnp.linalg.inv(F)
    fUU = f[U[:, None], U[None, :]]; fDD = f[D[:, None], D[None, :]]; fDU = f[D[:, None], U[None, :]]
    Xm = G @ fUU; Wm = fDD @ G; Qm = fDU - Wm @ fUU
    M4 = jnp.zeros((4, N, N), f.dtype).at[:, D[:, None], U[None, :]].set(jnp.stack([G, -Xm, Wm, Qm]))
    sg, ld = jnp.linalg.slogdet(F)
    up = (x > 0).astype(jnp.int32); dn = 1 - up; cD = jnp.cumsum(dn) - dn
    eps = 1 - 2 * (jnp.sum(up * cD) % 2)
    return M4, sg * eps, ld


def _diag(lat_JB, BI, BJ, z):
    return 0.25 * jnp.sum(lat_JB * z[..., BI] * z[..., BJ], -1)


def _spins(x, mask, N):
    """configuration x ^ mask as +-1 floats (..., N)."""
    b = ((mask[..., None] >> jnp.arange(N, dtype=jnp.uint64)) & jnp.uint64(1)).astype(x.dtype)
    return x * (1.0 - 2.0 * b)


def _uniq(keys, cap):
    """sorted unique uint64 keys (SENT = empty), static size cap; returns (u (cap,), n_unique incl. overflow check)."""
    s = jnp.sort(keys.ravel())
    first = jnp.concatenate([jnp.array([True]), s[1:] != s[:-1]]) & (s != SENT)
    nu = jnp.sum(first)
    idx = jnp.nonzero(first, size=cap, fill_value=s.shape[0] - 1)[0]
    u = jnp.where(jnp.arange(cap) < nu, s[idx], SENT)
    return u, nu


def _lookup(table, q):
    i = jnp.clip(jnp.searchsorted(table, q), 0, table.shape[0] - 1); return i, table[i] == q


# ------------------------------------------------------------------------------------------ fast depth-3 kernel (one walker)
def hop3_walker(f, x, lat, dA, zchunk=2048, broken=None, cap1=None):
    """x (N,) float +-1.  Returns dict: sgn, lab (psi(x) = sgn e^lab), Aidx (dA,), Am, r1 (dA,) = psi(y_a)/psi(x), P1x, P2x, P3x, P1y, P2y (dA,), misses, n1, n2."""
    N = lat.N; NB = lat.NB; BI = jnp.asarray(lat.BI); BJ = jnp.asarray(lat.BJ); JB = jnp.asarray(lat.JB); HW = jnp.asarray(lat.HW)
    INC = jnp.asarray(lat.INC); MB = jnp.asarray(lat.MB)
    M4, sgn, lab = build_M4(f, x); cd = M4.dtype
    anti = x[BI] != x[BJ]
    Aidx = jnp.argsort(~anti, stable=True)[:dA].astype(jnp.int32); Am = anti[Aidx]
    s_ = BI[Aidx]; t_ = BJ[Aidx]
    ua = jnp.where(x[s_] > 0, s_, t_); da = jnp.where(x[s_] > 0, t_, s_)
    ma = MB[Aidx]
    r1 = -(M4[0][da, ua] * M4[3][da, ua] - M4[1][da, ua] * M4[2][da, ua])
    if broken == 'no_sign': r1 = -r1
    # ---- S1: x, y_a, one-net-exchange endpoints through a shared site
    cb = jnp.concatenate([INC[ua], INC[da]], 1)                                  # (dA, 16) bonds touching a's sites (a twice)
    ya = _spins(x, ma, N)                                                        # (dA, N)
    yi = jnp.take_along_axis(ya, BI[cb], 1); yj = jnp.take_along_axis(ya, BJ[cb], 1)
    ok = Am[:, None] & (yi != yj) & (cb != Aidx[:, None])
    m2 = jnp.where(ok, ma[:, None] ^ MB[cb], SENT)
    cap1 = cap1 or 1 + 17 * dA                                                  # exact bound 1 + 17 dA; a smaller static cap is checked by the driver (n1 <= cap1)
    S1, n1 = _uniq(jnp.concatenate([jnp.zeros(1, jnp.uint64), jnp.where(Am, ma, SENT), m2.ravel()]), cap1)
    # ---- S2: disjoint pairs
    ii = jnp.arange(dA)
    pair_ok = Am[:, None] & Am[None, :] & (ii[:, None] < ii[None, :]) & ((ma[:, None] & ma[None, :]) == 0)
    cap2 = dA * (dA - 1) // 2
    S2, n2 = _uniq(jnp.where(pair_ok, ma[:, None] | ma[None, :], SENT), cap2)

    # ---- P1 on S1 (all bonds, k' <= 2)
    def p1_s1(mz):
        v = mz != SENT; mzz = jnp.where(v, mz, jnp.uint64(0))
        z = _spins(x, mzz, N); rz = _ratio_mask(M4, x, mzz, 2, broken)
        ac = (z[:, BI] != z[:, BJ]) & v[:, None]
        mw = mzz[:, None] ^ MB[None, :]
        rw = _ratio_mask(M4, x, jnp.where(ac, mw, jnp.uint64(0)), 2, broken)
        return jnp.where(v, _diag(JB, BI, BJ, z) * rz + jnp.sum(jnp.where(ac, HW[None, :] * rw, 0.0), 1), 0.0), jnp.where(v, rz, 0.0)
    P1_S1, r_S1 = p1_s1(S1)

    # ---- P1 on S2: disjoint c (k' = 3, Laplace / Cauchy-Binet) + touching c (k' <= 2)
    Ra = M4[:, da, :]                                                            # (4, dA, N)   M4[k][d_c, :]
    Cu = M4[:, :, ua]                                                            # (4, N, dA)   M4[k][:, u_c]
    Dc = M4[:, da, ua]                                                           # (4, dA)      M4[k][d_c, u_c]

    def p1_s2(mz):
        v = mz != SENT; mzz = jnp.where(v, mz, jnp.uint64(0))
        A, B, V, k = _net(mzz, x, 2)                                             # (Z, 2) each; k = 2 for valid
        Az = _minor(M4, A, B, V)                                                 # (Z, 4, 4) rows (0,b1),(0,b2),(1,b1),(1,b2); cols (0,a1),(0,a2),(1,a1),(1,a2)
        detA = jnp.linalg.det(Az)
        colsA = jnp.stack([A[:, 0], A[:, 1]], 1)                                 # (Z, 2) up sites
        rowsB = jnp.stack([B[:, 0], B[:, 1]], 1)
        # C[z, c, i, p]: rows (i, d_c), cols p = (pblk, a): M4[2 i + pblk][d_c, a]
        Cg = jnp.moveaxis(Ra[:, :, colsA], 2, 0)                                 # (Z, 4, dA, 2)  [z, k, c, slot]
        C = jnp.stack([jnp.concatenate([Cg[:, 2 * i + 0], Cg[:, 2 * i + 1]], -1) for i in range(2)], -2)   # (Z, dA, 2, 4)
        Bg = Cu[:, rowsB, :]                                                     # (4, Z, 2, dA)  [k, z, slot, c]
        Bm = jnp.stack([jnp.concatenate([Bg[2 * 0 + j], Bg[2 * 1 + j]], 1) for j in range(2)], -1)          # (Z, 4, dA, 2) [z, q, c, j]
        Bm = jnp.moveaxis(Bm, 2, 1)                                              # (Z, dA, 4, 2)
        D = jnp.stack([jnp.stack([Dc[0], Dc[1]], -1), jnp.stack([Dc[2], Dc[3]], -1)], -2)                  # (dA, 2, 2)
        Zn = Az.shape[0]
        top = jnp.concatenate([jnp.broadcast_to(Az[:, None], (Zn, dA, 4, 4)), Bm], -1)                       # (Z, dA, 4, 6)
        bot = jnp.concatenate([C, jnp.broadcast_to(D[None], (Zn, dA, 2, 2))], -1)                           # (Z, dA, 2, 6)
        det6 = jnp.linalg.det(jnp.concatenate([top, bot], -2))                   # rows/cols (z part, c part): same permutation of rows and cols as the site order
        rw3 = -det6 if broken != 'no_sign' else det6
        okc = v[:, None] & Am[None, :] & ((ma[None, :] & mzz[:, None]) == 0)
        s3 = jnp.sum(jnp.where(okc, HW[Aidx][None, :] * rw3, 0.0), 1)
        # touching bonds: INC of the four net sites, first occurrence only
        sites = jnp.concatenate([A, B], 1)                                       # (Z, 4)
        tb = INC[sites].reshape(sites.shape[0], 32)                              # (Z, 32)
        dup = jnp.zeros(tb.shape, bool)
        for j in range(32):                                                      # a bond joining two net sites appears twice: keep the first
            dup = dup.at[:, j].set(jnp.any(tb[:, :j] == tb[:, j:j + 1], 1) if j else False)
        z = _spins(x, mzz, N)
        zi = jnp.take_along_axis(z, BI[tb], 1); zj = jnp.take_along_axis(z, BJ[tb], 1)
        okt = v[:, None] & (zi != zj) & ~dup
        mw = jnp.where(okt, mzz[:, None] ^ MB[tb], jnp.uint64(0))
        if broken == 'no_net':                                                   # BROKEN: minor over the path's bonds (sites of z's net + both ends of c), no cancellation
            rwt = _ratio_mask(M4, x, mzz[:, None] | MB[tb], 3, None)
        else:
            rwt = _ratio_mask(M4, x, mw, 2, broken)
        st = jnp.sum(jnp.where(okt, HW[tb] * rwt, 0.0), 1)
        rz = detA if broken != 'no_sign' else detA                               # k = 2: (-1)^2 = +1
        return jnp.where(v, _diag(JB, BI, BJ, z) * rz + s3 + st, 0.0), jnp.where(v, rz, 0.0)

    zc = min(zchunk, cap2); nch = -(-cap2 // zc); pad = nch * zc - cap2
    S2p = jnp.concatenate([S2, jnp.full(pad, SENT, jnp.uint64)]).reshape(nch, zc)
    P1_S2, r_S2 = jax.lax.map(p1_s2, S2p)
    P1_S2 = P1_S2.ravel()[:cap2]; r_S2 = r_S2.ravel()[:cap2]

    # ---- P2 on x and y_a, P3 at x (lookups)
    i0, f0 = _lookup(S1, jnp.zeros((), jnp.uint64)); P1x = P1_S1[i0]
    iy, fy = _lookup(S1, ma); P1y = P1_S1[iy]; ry = r_S1[iy]
    diagx = _diag(JB, BI, BJ, x); diagy = _diag(JB, BI, BJ, ya)
    P2x = diagx * P1x + jnp.sum(jnp.where(Am, HW[Aidx] * P1y, 0.0))
    ac = (ya[:, BI] != ya[:, BJ]) & Am[:, None]                                  # (dA, NB) bonds antiparallel at y_a
    mab = ma[:, None] ^ MB[None, :]
    pc = jax.lax.population_count(mab)
    j1, h1 = _lookup(S1, mab); j2, h2 = _lookup(S2, mab)
    P1z = jnp.where(pc == 4, P1_S2[j2], P1_S1[j1])
    hit = jnp.where(pc == 4, h2, h1)
    P2y = diagy * P1y + jnp.sum(jnp.where(ac, HW[None, :] * P1z, 0.0), 1)
    P3x = diagx * P2x + jnp.sum(jnp.where(Am, HW[Aidx] * P2y, 0.0))
    misses = jnp.sum(ac & ~hit) + jnp.sum(Am & ~fy) + (~f0).astype(jnp.int32)
    rerr = jnp.max(jnp.where(Am, jnp.abs(ry - r1), 0.0))                         # S1 path ratio of y_a vs direct 2x2
    return dict(sgn=sgn, lab=lab, Aidx=Aidx, Am=Am, r1=r1, P1x=P1x, P2x=P2x, P3x=P3x, P1y=jnp.where(Am, P1y, 0.0), P2y=jnp.where(Am, P2y, 0.0),
                misses=misses, n1=n1, n2=n2, rerr=rerr)


# ------------------------------------------------------------------------------------------ generic depth-D kernel (reference + moments)
def hopD_walker(f, x, lat, D, caps, zchunk=1024, broken=None):
    """BFS of unique flip masks T_j (<= j exchanges, j < D), P_m on T_{D-m}.  Returns dict P (D+1,) at x, Py (D, dA=NB) at y_b (bond-indexed, 0 if aligned),
    ry (NB,), sizes (D,), misses."""
    N = lat.N; NB = lat.NB; BI = jnp.asarray(lat.BI); BJ = jnp.asarray(lat.BJ); JB = jnp.asarray(lat.JB); HW = jnp.asarray(lat.HW); MB = jnp.asarray(lat.MB)
    M4, sgn, lab = build_M4(f, x)
    T = [jnp.zeros(1, jnp.uint64)]; sizes = [jnp.asarray(1)]
    for j in range(1, D):
        prev = T[-1]; v = prev != SENT; pz = jnp.where(v, prev, jnp.uint64(0))
        z = _spins(x, pz, N); ac = (z[:, BI] != z[:, BJ]) & v[:, None]
        cand = jnp.concatenate([prev, jnp.where(ac, pz[:, None] ^ MB[None, :], SENT).ravel()])
        u, nu = _uniq(cand, caps[j - 1]); T.append(u); sizes.append(nu)
    kD = D

    def p1(mz):
        v = mz != SENT; mzz = jnp.where(v, mz, jnp.uint64(0)); z = _spins(x, mzz, N)
        rz = _ratio_mask(M4, x, mzz, max(D - 1, 1), broken)
        ac = (z[:, BI] != z[:, BJ]) & v[:, None]
        rw = _ratio_mask(M4, x, jnp.where(ac, mzz[:, None] ^ MB[None, :], jnp.uint64(0)), kD, broken)
        return jnp.where(v, _diag(JB, BI, BJ, z) * rz + jnp.sum(jnp.where(ac, HW[None, :] * rw, 0.0), 1), 0.0), jnp.where(v, rz, 0.0)
    top = T[-1]; cap = top.shape[0]; nch = -(-cap // zchunk); pad = nch * zchunk - cap
    P1t, r_t = jax.lax.map(p1, jnp.concatenate([top, jnp.full(pad, SENT, jnp.uint64)]).reshape(nch, zchunk))
    Pcur = P1t.ravel()[:cap]; Pall = {(1, D - 1): Pcur, (0, D - 1): r_t.ravel()[:cap]}
    misses = jnp.asarray(0)
    for m in range(1, D):                                     # P_{m+1} on T_{D-1-m} from P_m on T_{D-m}
        lev = D - 1 - m; tab = T[lev + 1]; Pm = Pall[(m, lev + 1)]
        cur = T[lev]; v = cur != SENT; cz = jnp.where(v, cur, jnp.uint64(0)); z = _spins(x, cz, N)
        ac = (z[:, BI] != z[:, BJ]) & v[:, None]
        q = cz[:, None] ^ MB[None, :]; iq, hq = _lookup(tab, q)
        ic, hc = _lookup(tab, cz)
        val = _diag(JB, BI, BJ, z) * Pm[ic] + jnp.sum(jnp.where(ac, HW[None, :] * Pm[iq], 0.0), 1)
        Pall[(m + 1, lev)] = jnp.where(v, val, 0.0)
        for mm in range(0, m + 1):                            # carry lower powers down to this level too
            if (mm, lev) not in Pall: Pall[(mm, lev)] = jnp.where(v, Pall[(mm, lev + 1)][ic], 0.0)
        misses = misses + jnp.sum(ac & ~hq) + jnp.sum(v & ~hc)
    Px = jnp.stack([Pall[(m, 0)][0] if (m, 0) in Pall else jnp.asarray(1.0, M4.dtype) for m in range(D + 1)])
    # values at y_b (level 1 table), bond-indexed
    anti = x[BI] != x[BJ]; Py = []
    if D >= 2:
        iy, hy = _lookup(T[1], MB); misses = misses + jnp.sum(anti & ~hy)
        for m in range(D):
            Py.append(jnp.where(anti, Pall[(m, 1)][iy], 0.0) if (m, 1) in Pall else jnp.zeros(NB, M4.dtype))
    return dict(sgn=sgn, lab=lab, Px=Px, Py=jnp.stack(Py) if Py else None, sizes=jnp.stack(sizes), misses=misses)


# ------------------------------------------------------------------------------------------ batch drivers
def dmax_of(lat, X):
    d = int(np.max(np.sum(np.asarray(X)[:, lat.BI] != np.asarray(X)[:, lat.BJ], 1))); return int(min(lat.NB, 8 * ((d + 7) // 8)))


@functools.lru_cache(None)
def _hop3_fn(L, dA, zchunk, broken, cap1):
    lat = Lat(L)
    return jax.jit(lambda f, X: jax.lax.map(lambda x: hop3_walker(f, x, lat, dA, zchunk, broken, cap1), X))


STATS = dict(cap1_overflow_chunks=0)


def hop3(f, X, dA=None, zchunk=2048, wchunk=64, broken=None, cap1=None):
    """rows X (K, N) +-1 -> numpy dict of hop3_walker outputs (stacked).  dA = padded antiparallel-bond count (default from X).
    cap1: static size of the S1 table (default 1 + 6 dA; measured n1 ~ 2.7 dA at 8x8); a chunk with n1 > cap1 is redone with the exact bound 1 + 17 dA."""
    L = int(round(np.sqrt(X.shape[1]))); lat = Lat(L); dA = dA or dmax_of(lat, X); full1 = 1 + 17 * dA; cap1 = min(cap1 or 1 + 6 * dA, full1)
    fn = _hop3_fn(L, dA, zchunk, broken, cap1); fj = jnp.asarray(f); Xf = np.asarray(X, np.float64); out = []
    sizes = tuple(wchunk) if isinstance(wchunk, (tuple, list)) else (wchunk,)
    i = 0
    while i < len(Xf):                                                           # greedy split into the given chunk sizes (few compiled shapes), last one padded
        rem = len(Xf) - i; wc = next((c for c in sizes if c <= rem), sizes[-1])
        if len(sizes) == 1 and rem < wc and len(Xf) <= wc: wc = rem
        blk = Xf[i:i + wc]; m = len(blk)
        if m < wc: blk = np.concatenate([blk, np.repeat(blk[:1], wc - m, 0)])
        r = fn(fj, jnp.asarray(blk))
        if cap1 < full1 and int(np.max(np.asarray(r['n1']))) > cap1:
            STATS['cap1_overflow_chunks'] += 1; r = _hop3_fn(L, dA, zchunk, broken, full1)(fj, jnp.asarray(blk))
        out.append({k: np.asarray(v)[:m] for k, v in r.items()}); i += m
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


@functools.lru_cache(None)
def _hopD_fn(L, D, caps, zchunk, broken):
    lat = Lat(L)
    return jax.jit(lambda f, X: jax.lax.map(lambda x: hopD_walker(f, x, lat, D, caps, zchunk, broken), X))


def default_caps(lat, X, D):
    """static caps of the BFS tables T_1..T_{D-1}: sector size bound and a counting bound (|T_j| <= |T_{j-1}| (1 + dA + 14 j))."""
    from math import comb
    dA = dmax_of(lat, X); sector = comb(lat.N, lat.N // 2); caps = []; c = 1
    for j in range(1, D):
        c = min(sector, c * (1 + dA + 14 * j) if j > 1 else 1 + dA); caps.append(int(c))
    return tuple(caps)


def hopD(f, X, D, caps=None, zchunk=1024, wchunk=16, broken=None):
    L = int(round(np.sqrt(X.shape[1]))); lat = Lat(L); caps = tuple(caps or default_caps(lat, X, D))
    fn = _hopD_fn(L, D, caps, zchunk, broken); fj = jnp.asarray(f); Xf = np.asarray(X, np.float64); out = []
    for i in range(0, len(Xf), wchunk):
        blk = Xf[i:i + wchunk]; m = len(blk)
        if m < wchunk and len(Xf) > wchunk: blk = np.concatenate([blk, np.repeat(blk[:1], wchunk - m, 0)])
        r = fn(fj, jnp.asarray(blk)); out.append({k: np.asarray(v)[:m] for k, v in r.items() if v is not None})
    res = {k: np.concatenate([o[k] for o in out]) for k in out[0]}
    res['caps'] = caps
    return res


# ------------------------------------------------------------------------------------------ guide values and moments
def guide_q(P0, P1, P2, p0, c1, c2, E):
    """Q = p0 P0 + c1 (P1 - E P0) + c2 (P2 - 2 E P1 + E^2 P0)  (G = Re[w psi(x) Q])."""
    return p0 * P0 + c1 * (P1 - E * P0) + c2 * (P2 - 2.0 * E * P1 + E * E * P0)


def guide_from_hop3(h, p0, c1, c2, E, w):
    """per walker: Gx = Re[w sgn Q(x)] (in units of |psi(x)|), ratio (B, dA) = G(y_a)/G(x) (0 on padding)."""
    ph = w * h['sgn']
    Qx = guide_q(1.0, h['P1x'], h['P2x'], p0, c1, c2, E)
    Qy = guide_q(h['r1'], h['P1y'], h['P2y'], p0, c1, c2, E)
    gx = np.real(ph * Qx); gy = np.real(ph[:, None] * Qy)
    return gx, np.where(h['Am'], gy / gx[:, None], 0.0)


def moments(Px, weights=None):
    """<H^k> for k = 0..2 Dm + 1 from P_m(x) (m = 0..Dm+1 available, Px (K, Dm+1+...)) on rows x ~ |psi|^2 (weights: exact sums over a sector, |psi|^2)."""
    Px = np.asarray(Px); K, nm = Px.shape; w = np.ones(K) if weights is None else np.asarray(weights, np.float64); w = w / w.sum(); out = {}
    for k in range(0, 2 * (nm - 1) + 1):
        a = k // 2; b = k - a
        if b >= nm: continue
        out[k] = float(np.sum(w * np.real(np.conj(Px[:, a]) * Px[:, b])))
    return out


def lanczos_p2(mom, E0=None):
    """jointly optimised p = 2 state (c0 + c1 H + c2 H^2) psi from <H^k>, k <= 5: generalized eigenproblem in the Krylov basis {psi, H psi, H^2 psi}.
    Returns (E_var, coefficients (c0, c1, c2) normalised c0 = 1)."""
    import scipy.linalg as sl
    S = np.array([[mom[i + j] for j in range(3)] for i in range(3)]); Hm = np.array([[mom[i + j + 1] for j in range(3)] for i in range(3)])
    ev, V = sl.eigh(Hm, S); v = V[:, 0]; return float(ev[0]), v / v[0]


def lanczos_p1(mom):
    import scipy.linalg as sl
    S = np.array([[mom[i + j] for j in range(2)] for i in range(2)]); Hm = np.array([[mom[i + j + 1] for j in range(2)] for i in range(2)])
    ev, V = sl.eigh(Hm, S); v = V[:, 0]; return float(ev[0]), v / v[0]


def loop_step_energy(mom, a1, E1, a2, E2):
    """variational energy of (1 + a2 (H - E2)) (1 + a1 (H - E1)) psi from moments k <= 5 (exact polynomial algebra)."""
    p = np.polynomial.polynomial
    c = p.polymul([1 - a1 * E1, a1], [1 - a2 * E2, a2])                  # coefficients in H
    num = sum(c[i] * c[j] * mom[i + j + 1] for i in range(3) for j in range(3)); den = sum(c[i] * c[j] * mom[i + j] for i in range(3) for j in range(3))
    return num / den


def optimal_round2(mom, a1, E1, a2_grid=None):
    """the loop's round-2 optimal step on the round-1 state psi_1 = (1 + a1 (H - E1)) psi: E2 = <psi_1|H|psi_1>, a2 minimising the variational
    energy of (1 + a2 (H - E2)) psi_1 (closed form: p = 1 Lanczos on psi_1, whose moments are those of psi with the round-1 polynomial)."""
    p = np.polynomial.polynomial; c = np.array([1 - a1 * E1, a1])
    m1 = lambda k: sum(c[i] * c[j] * mom[i + j + k] for i in range(2) for j in range(2))   # <psi_1|H^k|psi_1>
    nr = m1(0); mu = [m1(k) / nr for k in range(4)]
    E2 = mu[1]; var = mu[2] - E2 ** 2; m3c = mu[3] - 3 * E2 * mu[2] + 2 * E2 ** 3          # third central moment
    # E(a) = E2 + (2 a var + a^2 m3c) / (1 + a^2 var), minimised over a on a grid
    grid = np.linspace(-2, 2, 400001) if a2_grid is None else a2_grid
    Ea = E2 + (2 * grid * var + grid ** 2 * m3c) / (1 + grid ** 2 * var); i = int(np.argmin(Ea))
    return dict(E1var=E2, var1=var, a2=float(grid[i]), E2var=float(Ea[i]))
