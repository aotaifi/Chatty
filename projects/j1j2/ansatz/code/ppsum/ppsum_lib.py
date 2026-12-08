"""ppsum_lib.py: exact 4x4 machinery for sums of symmetry-summed pair products (amp lead, PI TASK 2026-12-08 18:06 / item 44 test).

J1-J2 Heisenberg, J2/J1 = 0.5, 4x4 periodic, S^z = 0 (12,870 states).  Site i = x + L y (pp8_tinv / rbmpp_lib convention).
Pair product in the code's convention (rbmpp_lib l.7-8): psi_f(x) = eps(x) det f[U(x), D(x)], U, D = up / down sites in increasing order,
eps = (-1)^{#(down j, up i) with j < i}.
Symmetry sum: S_chi[v](x) = sum_g chi(g) v(g^{-1} x) over the 128 elements (16 translations x C4v), spin-permutation action on configurations
(no fermion signs; all fermionic signs live in psi_f).  chi = the ground state's own characters (measured, not assumed).
Fixed node: ten Haaf et al. (sign-violating off-diagonals H_xy psi_x psi_y > 0 removed and H_xy psi_y / psi_x added to the diagonal).
"""
import itertools
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl

L = 4; N = 16; NUP = 8; J2 = 0.5


def site(x, y):
    return (x % L) + L * (y % L)


def bonds():
    b1, b2 = [], []
    for y in range(L):
        for x in range(L):
            s = site(x, y)
            b1 += [(s, site(x + 1, y)), (s, site(x, y + 1))]
            b2 += [(s, site(x + 1, y + 1)), (s, site(x + 1, y - 1))]
    return b1, b2


B1, B2 = bonds()
BONDS = [(a, b, 1.0) for a, b in B1] + [(a, b, J2) for a, b in B2]

# ---------------- basis ----------------
UPS = np.array(list(itertools.combinations(range(N), NUP)), dtype=np.int64)          # (D, 8) sorted up sites
DIM = len(UPS)
MASK = (np.left_shift(1, UPS)).sum(1)
RANK = -np.ones(1 << N, dtype=np.int64); RANK[MASK] = np.arange(DIM)
_all = np.arange(N)
DNS = np.array([np.setdiff1d(_all, u) for u in UPS], dtype=np.int64)
LIN = UPS[:, :, None] * N + DNS[:, None, :]                                         # (D, 8, 8) flat index of F(x)_kl in f
EPS = np.array([(-1) ** int(sum(1 for u in up for d in dn if d < u)) for up, dn in zip(UPS, DNS)], dtype=float)


def bits(mask, i):
    return (mask >> i) & 1


def build_H():
    r, c, v = [], [], []; diag = np.zeros(DIM)
    for a, b, J in BONDS:
        sa, sb = bits(MASK, a), bits(MASK, b)
        par = sa == sb
        diag += np.where(par, J / 4, -J / 4)
        k = np.nonzero(~par)[0]; t = MASK[k] ^ (1 << a) ^ (1 << b)
        r.append(k); c.append(RANK[t]); v.append(np.full(len(k), J / 2))
    r, c, v = map(np.concatenate, (r, c, v))
    Hoff = sp.csr_matrix((v, (r, c)), shape=(DIM, DIM))
    return (Hoff + sp.diags(diag)).tocsr(), Hoff, diag


H, HOFF, HDIAG = build_H()


def ground_state():
    e, v = sl.eigsh(H, k=1, which='SA', tol=1e-14)
    v = v[:, 0]; v /= np.linalg.norm(v)
    return e[0], v


def swap_perm_conf(a, b):
    """configuration index map for the spin swap P_ab: (P v)(x) = v(P x)."""
    sa, sb = bits(MASK, a), bits(MASK, b)
    t = np.where(sa != sb, MASK ^ (1 << a) ^ (1 << b), MASK)
    return RANK[t]


# ---------------- lattice symmetry ----------------
def site_perms():
    """128 site permutations g (as arrays p with g: i -> p[i]): translations x C4v about site 0."""
    pg = []
    for k in range(4):                      # rotations by k*90 deg, then optional reflection x -> -x
        for refl in (False, True):
            p = np.empty(N, int)
            for y in range(L):
                for x in range(L):
                    X, Y = (-x, y) if refl else (x, y)
                    for _ in range(k):
                        X, Y = -Y, X
                    p[site(x, y)] = site(X, Y)
            pg.append(p)
    out = []
    for tx in range(L):
        for ty in range(L):
            t = np.array([site(i % L + tx, i // L + ty) for i in range(N)])
            for p in pg:
                out.append(t[p])          # first point-group op, then translation
    return np.array(out)


GPERM = site_perms()                         # (128, 16)
NG = len(GPERM)


def conf_perm(p):
    """index map C with (T_g v)(x) = v(C[x]) where T_g moves the spin on site i to site p[i]: (T_g v)(x) = v(g^{-1} x)."""
    pinv = np.argsort(p)
    newmask = np.zeros(DIM, dtype=np.int64)
    for i in range(N):                       # (g^{-1} x) has at site i the spin x has at p[i]
        newmask |= bits(MASK, p[i]) << i
    return RANK[newmask]


CPERM = np.array([conf_perm(p) for p in GPERM])   # (128, DIM)


def characters(v):
    """chi(g) = <v|T_g|v>/<v|v> (+-1 for a one-dimensional sector)."""
    n = v @ v
    return np.array([v @ v[C] / n for C in CPERM])


def S(v, chi):
    """S_chi[v] = sum_g chi(g) T_g v (projector up to NG)."""
    out = np.zeros_like(v)
    for c, C in zip(chi, CPERM):
        out += c * v[C]
    return out


def S_T(v, chi):
    """adjoint of S_chi: sum_g chi(g) T_g^{-1} v."""
    out = np.zeros_like(v)
    for c, C in zip(chi, CPERM):
        tmp = np.empty_like(v); tmp[C] = v; out += c * tmp
    return out


# ---------------- pair products ----------------
def psi_f(f):
    F = f[UPS[:, :, None], DNS[:, None, :]]
    return EPS * np.linalg.det(F)


def _adj_svd(F):
    U, s, Vt = np.linalg.svd(F)
    sgn = np.linalg.det(U) * np.linalg.det(Vt)
    n = s.shape[1]
    pre = np.ones_like(s); suf = np.ones_like(s)
    for i in range(1, n):
        pre[:, i] = pre[:, i - 1] * s[:, i - 1]
        suf[:, n - 1 - i] = suf[:, n - i] * s[:, n - i]
    co = pre * suf                                        # prod_{j != i} s_j without division
    detF = sgn * pre[:, -1] * s[:, -1]
    G = sgn[:, None, None] * np.einsum('xik,xk,xkj->xij', U, co, Vt)   # adj(F)^T = d det F / dF
    return detF, G


def psi_and_adj(f, hadamard_tol=1e-7):
    """psi_f and G(x) = d psi_f(x) / d F(x) = eps det F F^{-T}; LU path, SVD adjugate for rows with |det| < tol * prod(row norms)."""
    F = f[UPS[:, :, None], DNS[:, None, :]]
    detF = np.linalg.det(F)
    had = np.prod(np.linalg.norm(F, axis=2), axis=1)
    bad = np.abs(detF) <= hadamard_tol * had
    G = np.empty_like(F)
    good = ~bad
    G[good] = detF[good, None, None] * np.swapaxes(np.linalg.inv(F[good]), 1, 2)
    if bad.any():
        d2, G2 = _adj_svd(F[bad]); detF[bad] = d2; G[bad] = G2
    return EPS * detF, EPS[:, None, None] * G


def grad_f_from_w(w, G):
    """d/df of sum_x w(x) psi_f(x), given G(x) = d psi_f(x) / d F(x)."""
    return np.bincount(LIN.ravel(), weights=(w[:, None, None] * G).ravel(), minlength=N * N).reshape(N, N)


def swap_f(f, a, b, rows_only=False):
    p = np.arange(N); p[a], p[b] = b, a
    return f[p] if rows_only else f[np.ix_(p, p)]


# ---------------- energies, signs ----------------
def energy(v):
    return v @ (H @ v) / (v @ v)


def sign_error(v, gs):
    """Born weight (of the exact gs) on configurations where sign(v) != sign(gs), global sign chosen to minimise; zeros of v count as wrong."""
    w = gs ** 2 / (gs @ gs)
    s = np.sign(v); g = np.sign(gs)
    e1 = w[(s != g)].sum(); e2 = w[(-s != g)].sum()
    return min(e1, e2)


def fixed_node(v, tol=1e-12, return_vec=False, broken=False):
    """exact ten Haaf FN energy with guide v. Configurations with |v| <= tol*max|v| are excluded (infinite wall); bonds into them are dropped."""
    a = np.abs(v); keep = a > tol * a.max()
    idx = np.nonzero(keep)[0]; sub = -np.ones(DIM, int); sub[idx] = np.arange(len(idx))
    Ho = HOFF.tocoo()
    m = (Ho.row >= 0)
    ok = keep[Ho.row] & keep[Ho.col]
    r, c, h = Ho.row[ok], Ho.col[ok], Ho.data[ok]
    s = h * np.sign(v[r]) * np.sign(v[c])                      # effective off-diagonal sign
    viol = s > 0
    V = np.zeros(DIM)
    if not broken:
        np.add.at(V, r[viol], h[viol] * v[c[viol]] / v[r[viol]])
    K = sp.csr_matrix((h[~viol], (sub[r[~viol]], sub[c[~viol]])), shape=(len(idx), len(idx)))
    Hf = K + sp.diags(HDIAG[idx] + V[idx])
    e, w = sl.eigsh(Hf, k=1, which='SA', tol=1e-12)
    if return_vec:
        out = np.zeros(DIM); out[idx] = w[:, 0]; return e[0], out
    return e[0]


def opt_step(v):
    """exact signed step (1 - a (H - E)) v with the variational optimal a (2x2 Krylov), returned normalised like v/|v| + a-part."""
    v = v / np.linalg.norm(v)
    Hv = H @ v; E = v @ Hv
    r = Hv - E * v                      # orthogonal to v
    nr = np.linalg.norm(r)
    q = r / nr
    Hq = H @ q
    M = np.array([[E, q @ Hv], [q @ Hv, q @ Hq]])
    ev, U = np.linalg.eigh(M)
    c = U[:, 0]; c = c / c[0]             # v + c1 q
    a = -c[1] / nr                        # (1 - a(H-E)) v = v - a r = v - a nr q
    tgt = v + c[1] * q
    return tgt, a, ev[0]


def lanczos_energy(v, p):
    """lowest Ritz value in span{v, Hv, ..., H^p v} (all p+1 coefficients jointly optimised); returns energy and the vector."""
    Q = [v / np.linalg.norm(v)]
    for k in range(p):
        w = H @ Q[-1]
        for q in Q:
            w -= (q @ w) * q
        for q in Q:
            w -= (q @ w) * q
        Q.append(w / np.linalg.norm(w))
    Q = np.array(Q)
    M = Q @ (H @ Q.T)
    ev, U = np.linalg.eigh((M + M.T) / 2)
    return ev[0], U[:, 0] @ Q
