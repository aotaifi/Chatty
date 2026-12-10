"""ppsum8lib.py: sums of fully projected singlet pair products on the 8x8 torus (J2 = 0.5), for the 8x8 fit to K
(FN-lead item 54c, 2026-12-10; run dir runs/j1j2/ppsum_8x8_fitK). Adapted from ppsum6/ppsum6lib.py (same image sum, same parity, same kernels).

Term t: P psi_{f_t}(x) = sum_{1024 g} par(z_g) det f_t[U(z_g), D(z_g)],  g = 64 translations x 8 point ops x spin flip,
z_g[s] = FL_g sigma[IMG_g[s]] (rbmpp_lib.Lattice 'full' projection convention), U/D = up/down sites increasing,
par = (-1)^{#(down j < up i)} (rbmpp_lib eps).  Configurations are uint64 words, bit s = 1 <=> sigma_s = +1 (up)
(the rows_K_born.npz / rbmpp convention).  f real symmetric (singlet), zero diagonal; parameters x = upper triangle (2016).
Kernels (numba, parallel over configurations): values of several terms (LU); value + Jacobian of one term (Gauss-Jordan; SVD adjugate when
the smallest Gauss-Jordan pivot <= 1e-10 x max|F|); value and H psi of a linear combination (Gauss-Jordan inverse per image, every antiparallel bond by the
rank-2 update F' = F + e_k r^T + c e_l^T: det F'/det F = det(I_2 + [r, e_l]^T G [e_k, c]), psi(z')/psi(z) = -det F'/det F (rbmpp_lib
docstring), checked against direct values at the swapped configurations in test8.py).
H = sum_b J_b S_i.S_j, J1 = 1, J2 = 0.5, bonds (x+1,y), (x,y+1), (x+1,y+1), (x+1,y-1) per site (rbmpp_lib.Lattice order), no Marshall rotation:
(H psi)(x) = Hd(x) psi(x) + sum_{b antiparallel} (J_b / 2) psi(x^b), Hd = (1/4) sum_b J_b s_i s_j.
"""
import time
import numpy as np
import numba as nb

L = 8; N = 64; n = 32
IU, JU = np.triu_indices(N, 1)
NX = len(IU)                  # 2016


def _site(x, y):
    return (x % L) + L * (y % L)


def _pm(f):
    p = np.empty(N, np.int64)
    for y in range(L):
        for x in range(L):
            xx, yy = f(x, y); p[_site(x, y)] = _site(xx, yy)
    return p


def _images():
    """rbmpp_lib.Lattice.space_group (64 translations x 8 point ops, translation-major) x spin flip (+1 block, then -1 block)."""
    c4 = _pm(lambda x, y: (-y, x)); sx = _pm(lambda x, y: (-x, y)); r = np.arange(N)
    pts = []
    for k in range(4):
        for refl in (False, True):
            q = r.copy()
            for _ in range(k): q = c4[q]
            if refl: q = sx[q]
            pts.append(q)
    G = []
    for ty in range(L):
        for tx in range(L):
            t = _pm(lambda x, y: (x + tx, y + ty))
            for q in pts: G.append(t[q])
    G = np.array(G)
    IMG = np.concatenate([G, G]); FL = np.concatenate([np.ones(len(G), np.int64), -np.ones(len(G), np.int64)])
    return IMG.astype(np.int64), FL


IMG, FL = _images()
NG = len(IMG)                 # 1024
INV = np.argsort(IMG, axis=1).astype(np.int64)     # z_g[INV[g, p]] = FL_g sigma_p


def bonds():
    bl = []
    for y in range(L):
        for x in range(L):
            i = _site(x, y); bl += [(i, _site(x + 1, y)), (i, _site(x, y + 1))]
    nn = len(bl)
    for y in range(L):
        for x in range(L):
            i = _site(x, y); bl += [(i, _site(x + 1, y + 1)), (i, _site(x + 1, y - 1))]
    BI = np.array([b[0] for b in bl], np.int64); BJ = np.array([b[1] for b in bl], np.int64)
    JB = np.array([1.0] * nn + [0.5] * (len(bl) - nn))
    return BI, BJ, JB


BI, BJ, JB = bonds()


def group_closed():
    S = {tuple(p) for p in IMG[:NG // 2]}
    ok = len(S) == NG // 2
    for a in IMG[:NG // 2][::13]:
        for b in IMG[:NG // 2][::7]:
            ok &= tuple(a[b]) in S
    return bool(ok)


def x_to_f(x):
    f = np.zeros((N, N)); f[IU, JU] = x; f[JU, IU] = x
    return f


def f_to_x(f):
    return 0.5 * (f[IU, JU] + f[JU, IU])


def unpack(words):
    w = np.asarray(words, np.uint64)
    return (((w[:, None] >> np.arange(64, dtype=np.uint64)[None]) & np.uint64(1)).astype(np.float64) * 2 - 1)


def pack(X):
    b = (np.asarray(X) > 0).astype(np.uint64)
    return (b << np.arange(64, dtype=np.uint64)[None]).sum(1).astype(np.uint64)


@nb.njit(cache=True)
def _decode(code, img_g, fl, U, D):
    nu = 0; nd = 0; par = 0
    for s in range(N):
        up = (code >> np.uint64(img_g[s])) & np.uint64(1)
        if fl < 0: up = np.uint64(1) - up
        if up:
            U[nu] = s; nu += 1; par += nd
        else:
            D[nd] = s; nd += 1
    return 1.0 - 2.0 * (par & 1)


@nb.njit(cache=True)
def _lu_det(A):
    m = A.shape[0]; det = 1.0
    for k in range(m):
        p = k; mx = abs(A[k, k])
        for i in range(k + 1, m):
            if abs(A[i, k]) > mx:
                mx = abs(A[i, k]); p = i
        if mx == 0.0:
            return 0.0
        if p != k:
            for j in range(k, m):
                t = A[k, j]; A[k, j] = A[p, j]; A[p, j] = t
            det = -det
        piv = A[k, k]; det *= piv; inv = 1.0 / piv
        for i in range(k + 1, m):
            l = A[i, k] * inv
            if l != 0.0:
                for j in range(k + 1, m):
                    A[i, j] -= l * A[k, j]
    return det


@nb.njit(cache=True)
def _gj_inv(A, Ainv, mp):
    """inverse and determinant by Gauss-Jordan with partial pivoting; mp[0] = smallest |pivot| (singularity test)."""
    m = A.shape[0]; det = 1.0; mp[0] = np.inf
    for i in range(m):
        for j in range(m):
            Ainv[i, j] = 1.0 if i == j else 0.0
    for k in range(m):
        p = k; mx = abs(A[k, k])
        for i in range(k + 1, m):
            if abs(A[i, k]) > mx:
                mx = abs(A[i, k]); p = i
        if mx == 0.0:
            return 0.0
        if p != k:
            for j in range(m):
                t = A[k, j]; A[k, j] = A[p, j]; A[p, j] = t
                t = Ainv[k, j]; Ainv[k, j] = Ainv[p, j]; Ainv[p, j] = t
            det = -det
        piv = A[k, k]; det *= piv; inv = 1.0 / piv
        if abs(piv) < mp[0]: mp[0] = abs(piv)
        for j in range(m):
            A[k, j] *= inv; Ainv[k, j] *= inv
        for i in range(m):
            if i != k:
                l = A[i, k]
                if l != 0.0:
                    for j in range(m):
                        A[i, j] -= l * A[k, j]; Ainv[i, j] -= l * Ainv[k, j]
    return det


@nb.njit(parallel=True, cache=True)
def pp_values(fs, codes, img, fl):
    """out[k, t] = sum_g par det fs[t][U(z_g), D(z_g)]  (fs: (T, N, N))."""
    K = codes.size; T = fs.shape[0]; out = np.zeros((K, T)); G = img.shape[0]
    nch = 4 * nb.get_num_threads(); ch = (K + nch - 1) // nch
    for c in nb.prange(nch):
        U = np.empty(n, np.int64); D = np.empty(n, np.int64); F = np.empty((n, n))
        for k in range(c * ch, min(K, (c + 1) * ch)):
            code = codes[k]
            for g in range(G):
                e = _decode(code, img[g], fl[g], U, D)
                for t in range(T):
                    for a in range(n):
                        for b in range(n):
                            F[a, b] = fs[t, U[a], D[b]]
                    out[k, t] += e * _lu_det(F)
    return out


@nb.njit(parallel=True, cache=True)
def pp_valjac(f, codes, img, fl, iu, ju):
    """value (K,) and Jacobian (K, 2016) w.r.t. the upper-triangle parameters of the symmetric f (d/df_ij + d/df_ji)."""
    K = codes.size; G = img.shape[0]; val = np.zeros(K); jac = np.zeros((K, iu.size)); nsvd = np.zeros(K, np.int64)
    for k in nb.prange(K):
        U = np.empty(n, np.int64); D = np.empty(n, np.int64); F = np.empty((n, n)); F0 = np.empty((n, n)); Fi = np.empty((n, n))
        Gd = np.zeros((N, N)); code = codes[k]; s = 0.0; mp = np.empty(1)
        for g in range(G):
            e = _decode(code, img[g], fl[g], U, D)
            fmx = 0.0
            for a in range(n):
                for b in range(n):
                    v = f[U[a], D[b]]; F[a, b] = v; F0[a, b] = v
                    if abs(v) > fmx: fmx = abs(v)
            det = _gj_inv(F, Fi, mp)
            s += e * det
            if mp[0] > 1e-10 * fmx:
                for a in range(n):
                    for b in range(n):
                        Gd[U[a], D[b]] += e * det * Fi[b, a]
            else:
                nsvd[k] += 1
                Us, sv, Vt = np.linalg.svd(F0)
                sg = np.linalg.det(Us) * np.linalg.det(Vt)
                co = np.empty(n)
                for i in range(n):
                    pr = 1.0
                    for j in range(n):
                        if j != i: pr *= sv[j]
                    co[i] = pr
                for a in range(n):
                    for b in range(n):
                        t = 0.0
                        for i in range(n):
                            t += Us[a, i] * co[i] * Vt[i, b]
                        Gd[U[a], D[b]] += e * sg * t
        val[k] = s
        for q in range(iu.size):
            jac[k, q] = Gd[iu[q], ju[q]] + Gd[ju[q], iu[q]]
    return val, jac, nsvd.sum()


@nb.njit(parallel=True, cache=True)
def pp_hpsi(fs, cs, codes, img, fl, inv, bi, bj, jb):
    """psi(x) = sum_t cs[t] P psi_{f_t}(x) and (H psi)(x).  Per image: Gauss-Jordan inverse; per antiparallel bond the rank-2 ratio.
    A (numerically) singular image matrix (smallest pivot <= 1e-10 x max|F|) falls back to direct LU determinants at the swapped images
    (counted in nsing)."""
    K = codes.size; T = fs.shape[0]; G = img.shape[0]; NB = bi.size
    psi = np.zeros(K); hpsi = np.zeros(K); nsing = np.zeros(K, np.int64)
    for k in nb.prange(K):
        U = np.empty(n, np.int64); D = np.empty(n, np.int64); F = np.empty((n, n)); Fi = np.empty((n, n)); F2 = np.empty((n, n))
        pos = np.empty(N, np.int64); z = np.empty(N, np.int64)
        R = np.empty((N, n))
        off = np.zeros(NB); code = codes[k]; s = 0.0; mp = np.empty(1)
        sig = np.empty(N, np.int64)
        for p in range(N):
            sig[p] = 1 if ((code >> np.uint64(p)) & np.uint64(1)) else -1
        hd = 0.0
        for b in range(NB):
            hd += 0.25 * jb[b] * sig[bi[b]] * sig[bj[b]]
        for g in range(G):
            e = _decode(code, img[g], fl[g], U, D)
            for a in range(n):
                pos[U[a]] = a; z[U[a]] = 1
            for a in range(n):
                pos[D[a]] = a; z[D[a]] = -1
            for t in range(T):
                fmx = 0.0
                for a in range(n):
                    for b in range(n):
                        v = fs[t, U[a], D[b]]; F[a, b] = v
                        if abs(v) > fmx: fmx = abs(v)
                det = _gj_inv(F, Fi, mp)
                w = cs[t] * e * det
                s += w
                sing = mp[0] <= 1e-10 * fmx
                if not sing:
                    for q in range(N):
                        for j in range(n):
                            R[q, j] = 0.0
                        for i in range(n):
                            fv = fs[t, q, D[i]]
                            if fv != 0.0:
                                for j in range(n):
                                    R[q, j] += fv * Fi[i, j]
                for bnd in range(NB):
                    p = bi[bnd]; q = bj[bnd]
                    if sig[p] == sig[q]: continue
                    ap = inv[g, p]; aq = inv[g, q]
                    if z[ap] > 0:
                        ua = ap; db = aq
                    else:
                        ua = aq; db = ap
                    kk = pos[ua]; ll = pos[db]
                    if sing:
                        nsing[k] += 1
                        for a in range(n):
                            ra = db if a == kk else U[a]
                            for b in range(n):
                                cb = ua if b == ll else D[b]
                                F2[a, b] = fs[t, ra, cb]
                        off[bnd] += -cs[t] * e * _lu_det(F2)
                        continue
                    # r_j = f[db, D'_j] - f[ua, D_j] (D'_ll = ua); c_i = f[U_i, ua] - f[U_i, db] (i != kk), c_kk = 0.
                    # r^T G = R[db] - R[ua] + (f[db, ua] - f[db, db]) G[ll, :],  R = f[:, D] G (per image, below)
                    cf = fs[t, db, ua] - fs[t, db, db]
                    m11 = 1.0; m12 = 0.0; m22 = 1.0
                    for i in range(n):
                        ci = 0.0 if i == kk else fs[t, U[i], ua] - fs[t, U[i], db]
                        rg = R[db, i] - R[ua, i] + cf * Fi[ll, i]
                        m12 += rg * ci; m22 += Fi[ll, i] * ci
                        if i == kk: m11 += rg
                    m21 = Fi[ll, kk]
                    off[bnd] += -w * (m11 * m22 - m12 * m21)
        psi[k] = s
        h = hd * s
        for bnd in range(NB):
            h += 0.5 * jb[bnd] * off[bnd]
        hpsi[k] = h
    return psi, hpsi, nsing.sum()


def values(fs, codes, block=20000, log=None):
    fs = np.ascontiguousarray(np.asarray(fs, np.float64).reshape(-1, N, N)); codes = np.ascontiguousarray(codes, dtype=np.uint64)
    out = np.empty((len(codes), len(fs))); t0 = time.time()
    for i in range(0, len(codes), block):
        out[i:i + block] = pp_values(fs, codes[i:i + block], IMG, FL)
        if log and (i // block) % 5 == 0: log(f'PROGRESS values {min(i + block, len(codes))}/{len(codes)} {time.time() - t0:.0f}s')
    return out


def valjac(f, codes):
    return pp_valjac(np.ascontiguousarray(f, np.float64), np.ascontiguousarray(codes, dtype=np.uint64), IMG, FL, IU, JU)


def hpsi(fs, cs, codes, block=5000, log=None):
    fs = np.ascontiguousarray(np.asarray(fs, np.float64).reshape(-1, N, N)); cs = np.ascontiguousarray(cs, np.float64)
    codes = np.ascontiguousarray(codes, dtype=np.uint64); P = np.empty(len(codes)); H = np.empty(len(codes)); ns = 0; t0 = time.time()
    for i in range(0, len(codes), block):
        p, h, s = pp_hpsi(fs, cs, codes[i:i + block], IMG, FL, INV, BI, BJ, JB); P[i:i + block] = p; H[i:i + block] = h; ns += s
        if log: log(f'PROGRESS hpsi {min(i + block, len(codes))}/{len(codes)} {time.time() - t0:.0f}s')
    return P, H, ns


def swapped_codes(code):
    """all configurations x^b for antiparallel bonds b of one configuration (for brute-force checks): list of (bond, code')."""
    out = []
    for b in range(len(BI)):
        p, q = BI[b], BJ[b]
        bp = (int(code) >> int(p)) & 1; bq = (int(code) >> int(q)) & 1
        if bp != bq:
            out.append((b, np.uint64(int(code) ^ (1 << int(p)) ^ (1 << int(q)))))
    return out


# ------------------------------------------------------------------ Metropolis walkers on |psi|^2 (fast updates)
@nb.njit(cache=True)
def _xorshift(s):
    x = s[0]
    x ^= (x << np.uint64(13)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    x ^= x >> np.uint64(7)
    x ^= (x << np.uint64(17)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    s[0] = x
    return x


@nb.njit(cache=True)
def _unif(s):
    return (_xorshift(s) >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@nb.njit(parallel=True, cache=True)
def pp_walk(fs, cs, codes, img, fl, inv, bi, bj, npick, seeds):
    """Metropolis on |psi|^2, psi = sum_t cs[t] P psi_{f_t}; each walker makes npick bond picks (uniform over all bonds; a parallel bond is a
    rejected move, so the proposal is symmetric); move = exchange of the bond's two spins, accepted with min(1, |psi'/psi|^2).
    Per walker the inverse G of every (term, image) matrix is built once (Gauss-Jordan) and kept by rank-2 updates:
    F' = F + W V^T, W = [e_k, c], V = [r, e_l], M = I + V^T G W, ratio psi'/psi = -det M per (term, image), G' = G - G W M^-1 V^T G.
    Returns new codes, accepted moves, attempted (antiparallel) moves, and a drift check: max |psi_tracked / psi_recomputed - 1| at the end."""
    K = codes.size; T = fs.shape[0]; G = img.shape[0]; NB = bi.size
    out = codes.copy(); acc = np.zeros(K, np.int64); att = np.zeros(K, np.int64); drift = np.zeros(K)
    for k in nb.prange(K):
        st = np.empty(1, np.uint64); st[0] = seeds[k]
        Gi = np.empty((T, G, n, n)); amp = np.empty((T, G)); amp2 = np.empty((T, G))
        Uc = np.empty((G, n), np.int64); Dc = np.empty((G, n), np.int64); pos = np.empty((G, N), np.int64); zc = np.empty((G, N), np.int64)
        F = np.empty((n, n)); Fi = np.empty((n, n)); mp = np.empty(1)
        U = np.empty(n, np.int64); D = np.empty(n, np.int64)
        cv = np.empty(n); Gc = np.empty(n); rG = np.empty(n); colk = np.empty(n); rowl = np.empty(n)
        code = codes[k]
        sig = np.empty(N, np.int64)
        for p in range(N):
            sig[p] = 1 if ((code >> np.uint64(p)) & np.uint64(1)) else -1
        for g in range(G):
            e = _decode(code, img[g], fl[g], U, D)
            for a in range(n):
                Uc[g, a] = U[a]; Dc[g, a] = D[a]; pos[g, U[a]] = a; pos[g, D[a]] = a; zc[g, U[a]] = 1; zc[g, D[a]] = -1
            for t in range(T):
                for a in range(n):
                    for b in range(n):
                        F[a, b] = fs[t, U[a], D[b]]
                det = _gj_inv(F, Fi, mp)
                for a in range(n):
                    for b in range(n):
                        Gi[t, g, a, b] = Fi[a, b]
                amp[t, g] = cs[t] * e * det
        psi = 0.0
        for t in range(T):
            for g in range(G):
                psi += amp[t, g]
        for it in range(npick):
            bnd = int(_unif(st) * NB)
            if bnd >= NB: bnd = NB - 1
            p = bi[bnd]; q = bj[bnd]
            if sig[p] == sig[q]: continue
            att[k] += 1
            psn = 0.0
            for g in range(G):
                ap = inv[g, p]; aq = inv[g, q]
                if zc[g, ap] > 0:
                    ua = ap; db = aq
                else:
                    ua = aq; db = ap
                kk = pos[g, ua]; ll = pos[g, db]
                for t in range(T):
                    for i in range(n):
                        cv[i] = 0.0 if i == kk else fs[t, Uc[g, i], ua] - fs[t, Uc[g, i], db]
                    m11 = 1.0; m12 = 0.0; m22 = 1.0
                    for j in range(n):
                        dj = ua if j == ll else Dc[g, j]
                        rj = fs[t, db, dj] - fs[t, ua, Dc[g, j]]
                        if rj != 0.0:
                            m11 += rj * Gi[t, g, j, kk]
                            s2 = 0.0
                            for i in range(n):
                                s2 += Gi[t, g, j, i] * cv[i]
                            m12 += rj * s2
                    for i in range(n):
                        m22 += Gi[t, g, ll, i] * cv[i]
                    m21 = Gi[t, g, ll, kk]
                    a2 = -amp[t, g] * (m11 * m22 - m12 * m21)
                    amp2[t, g] = a2; psn += a2
            if psi == 0.0 or _unif(st) < (psn / psi) ** 2:
                acc[k] += 1
                for g in range(G):
                    ap = inv[g, p]; aq = inv[g, q]
                    if zc[g, ap] > 0:
                        ua = ap; db = aq
                    else:
                        ua = aq; db = ap
                    kk = pos[g, ua]; ll = pos[g, db]
                    for t in range(T):
                        for i in range(n):
                            cv[i] = 0.0 if i == kk else fs[t, Uc[g, i], ua] - fs[t, Uc[g, i], db]
                        for i in range(n):
                            s2 = 0.0
                            for j in range(n):
                                s2 += Gi[t, g, i, j] * cv[j]
                            Gc[i] = s2; colk[i] = Gi[t, g, i, kk]; rowl[i] = Gi[t, g, ll, i]
                        for i in range(n):
                            s2 = 0.0
                            for j in range(n):
                                dj = ua if j == ll else Dc[g, j]
                                s2 += (fs[t, db, dj] - fs[t, ua, Dc[g, j]]) * Gi[t, g, j, i]
                            rG[i] = s2
                        m11 = 1.0 + rG[kk]; m12 = 0.0; m22 = 1.0 + Gc[ll]; m21 = colk[ll]
                        for i in range(n):
                            m12 += rG[i] * cv[i]
                        dm = m11 * m22 - m12 * m21
                        i11 = m22 / dm; i12 = -m12 / dm; i21 = -m21 / dm; i22 = m11 / dm
                        for i in range(n):
                            x1 = colk[i] * i11 + Gc[i] * i21; x2 = colk[i] * i12 + Gc[i] * i22
                            for j in range(n):
                                Gi[t, g, i, j] -= x1 * rG[j] + x2 * rowl[j]
                        amp[t, g] = amp2[t, g]
                    Uc[g, kk] = db; Dc[g, ll] = ua; pos[g, db] = kk; pos[g, ua] = ll; zc[g, ua] = -1; zc[g, db] = 1
                sig[p] = -sig[p]; sig[q] = -sig[q]
                code = code ^ (np.uint64(1) << np.uint64(p)) ^ (np.uint64(1) << np.uint64(q))
                psi = psn
        out[k] = code
        # drift check: recompute psi directly
        chk = 0.0
        for g in range(G):
            e = _decode(code, img[g], fl[g], U, D)
            for t in range(T):
                for a in range(n):
                    for b in range(n):
                        F[a, b] = fs[t, U[a], D[b]]
                chk += cs[t] * e * _lu_det(F)
        drift[k] = abs(psi / chk - 1.0) if chk != 0.0 else 1.0
    return out, acc, att, drift


def walk(fs, cs, codes, npick, seeds, img=None, fl=None, inv=None):
    fs = np.ascontiguousarray(np.asarray(fs, np.float64).reshape(-1, N, N)); cs = np.ascontiguousarray(cs, np.float64)
    img = IMG if img is None else img; fl = FL if fl is None else fl; inv = INV if inv is None else inv
    return pp_walk(fs, cs, np.ascontiguousarray(codes, dtype=np.uint64), img, fl, inv, BI, BJ, int(npick), np.ascontiguousarray(seeds, dtype=np.uint64))
