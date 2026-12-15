"""ws8feat.py: environment-weighted pair-function tangent features at a stored 1024-image state.
Feature (d, mu)(x) = [ sum_g sum_{a in U_g, b in D_g, class(a,b) = d} e_g det_g (F_g^{-1})[b, a] phi_mu(z_g; a, b) ] / psi(x), with z_g the image configuration (sites of f are positions in z_g, as in
ppsum8lib.pp_valjac: Gd[U[a], D[b]] += e det Fi[b, a]); a = up site, b = down site of the image.  mu = 0: E1(a) = sum_{c nn of a} z_a z_c; 1: E1(b); 2: E1(a) E1(b); 3-5: the same with next-nearest (diagonal) neighbours.
d = DIRECTED displacement (dx, dy) = pos(b) - pos(a) mod 8 of the (up a, down b) pair, 63 classes (aggregated to 32 classes +-d, or 14 point-group classes, by the caller).  NULL features: phi_mu replaced by a random +-1 per (x, a, b, mu) (splitmix64 hash of (seed, mu, code, a, b)).
An image whose Gauss-Jordan pivot is <= 1e-10 max|F| is skipped in the features (counted in nsing; psi keeps it)."""
import numpy as np, numba as nb
import ws8lib  # sets sys.path
import ppsum8lib as S
from ppsum8lib import _decode, _gj_inv, n, N


def tables():
    """cls[i, j] = index of the DIRECTED displacement (dx, dy) = (j - i) mod 8 (1..63 -> 0..62); nn1 = nearest, nn2 = diagonal neighbours."""
    L = 8; cls = -np.ones((N, N), np.int64); keys = [(dx, dy) for dy in range(L) for dx in range(L) if (dx, dy) != (0, 0)]
    for i in range(N):
        for j in range(N):
            if i != j: cls[i, j] = keys.index(((j % L - i % L) % L, (j // L - i // L) % L))
    site = lambda x, y: (x % L) + L * (y % L)
    nn1 = np.array([[site(i % L + 1, i // L), site(i % L - 1, i // L), site(i % L, i // L + 1), site(i % L, i // L - 1)] for i in range(N)], np.int64)
    nn2 = np.array([[site(i % L + 1, i // L + 1), site(i % L - 1, i // L + 1), site(i % L + 1, i // L - 1), site(i % L - 1, i // L - 1)] for i in range(N)], np.int64)
    return cls, keys, nn1, nn2


CLS, KEYS, NN1, NN2 = tables()


@nb.njit(cache=True)
def _mix(x):
    x = (x + np.uint64(0x9E3779B97F4A7C15)); x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9); x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


@nb.njit(parallel=True, cache=True)
def pp_feat(f, codes, img, fl, cls, nn1, nn2, ncls, seed):
    K = codes.size; val = np.zeros(K); feat = np.zeros((K, ncls * 6)); nul = np.zeros((K, ncls * 6)); nsing = np.zeros(K, np.int64)
    for k in nb.prange(K):
        U = np.empty(n, np.int64); D = np.empty(n, np.int64); F = np.empty((n, n)); Fi = np.empty((n, n)); z = np.empty(N); e1 = np.empty(N); e2 = np.empty(N); mp = np.empty(1); s = 0.0; code = codes[k]
        for g in range(img.shape[0]):
            e = _decode(code, img[g], fl[g], U, D); fmx = 0.0
            for a in range(n):
                z[U[a]] = 1.0; z[D[a]] = -1.0
                for b in range(n):
                    v = f[U[a], D[b]]; F[a, b] = v
                    if abs(v) > fmx: fmx = abs(v)
            det = _gj_inv(F, Fi, mp); s += e * det
            if mp[0] <= 1e-10 * fmx:
                nsing[k] += 1; continue
            for i in range(N):
                t1 = 0.0; t2 = 0.0
                for c in range(4):
                    t1 += z[i] * z[nn1[i, c]]; t2 += z[i] * z[nn2[i, c]]
                e1[i] = t1; e2[i] = t2
            for a in range(n):
                i = U[a]
                for b in range(n):
                    j = D[b]; c = e * det * Fi[b, a]; d = cls[i, j] * 6
                    feat[k, d] += c * e1[i]; feat[k, d + 1] += c * e1[j]; feat[k, d + 2] += c * e1[i] * e1[j]
                    feat[k, d + 3] += c * e2[i]; feat[k, d + 4] += c * e2[j]; feat[k, d + 5] += c * e2[i] * e2[j]
                    for m in range(6):
                        h = _mix(np.uint64(seed) + np.uint64(m) * np.uint64(0x1000193) + _mix(code ^ (np.uint64(i) << np.uint64(8)) ^ (np.uint64(j) << np.uint64(16)) ^ (np.uint64(m) << np.uint64(24))))
                        nul[k, d + m] += c * (1.0 if (h >> np.uint64(40)) & np.uint64(1) else -1.0)
        val[k] = s
    return val, feat, nul, nsing.sum()


def feats(f, codes, seed=12345):
    codes = np.ascontiguousarray(codes, np.uint64); return pp_feat(np.ascontiguousarray(f, float), codes, S.IMG, S.FL, CLS, NN1, NN2, len(KEYS), seed)
