"""k4_ref.py: explicit references (full determinants, no tables) for the K4 known cases."""
import numpy as np
import k4lib as K
PL = K.PL


def psi_explicit(f, X, lat):
    """psi(X) (B,) = sum_g par det f[U,D], full slogdet per image (numpy).  X (B,N) +-1."""
    out = []
    n = lat.n
    for x in np.asarray(X, float):
        Z = lat.FL[:, None] * x[lat.IMG]
        tot = 0.0
        for g in range(lat.nI):
            z = Z[g]; U = np.nonzero(z > 0)[0]; D = np.nonzero(z < 0)[0]
            par = (-1) ** int(np.sum(U - np.arange(n)))
            tot += par * np.linalg.det(f[np.ix_(U, D)])
        out.append(tot)
    return np.array(out)


def psi_explicit_fast(f, X, lat):
    n = lat.n; res = []
    for x in np.asarray(X, float):
        Z = lat.FL[:, None] * x[lat.IMG]
        order = np.argsort(-Z, axis=1, kind='stable'); U = order[:, :n]; D = order[:, n:]
        M = f[U[:, :, None], D[:, None, :]]
        par = 1 - 2 * (np.sum(U - np.arange(n)[None], 1) % 2)
        res.append(np.sum(par * np.linalg.det(M)))
    return np.array(res)


def H_explicit(f, x, lat, psi=psi_explicit_fast):
    """H psi(x) = diag psi(x) + sum_{b antiparallel} (J_b/2) psi(x^b); every psi by full determinants."""
    BI, BJ, JB = lat.BI, lat.BJ, lat.JB
    x = np.asarray(x, float); px = psi(f, x[None], lat)[0]
    diag = 0.25 * np.sum(JB * x[BI] * x[BJ])
    ys = []; ks = []
    for b in range(lat.NB):
        if x[BI[b]] != x[BJ[b]]:
            y = x.copy(); y[BI[b]], y[BJ[b]] = y[BJ[b]], y[BI[b]]; ys.append(y); ks.append(0.5 * JB[b])
    py = psi(f, np.array(ys), lat)
    return px, diag * px + np.dot(ks, py), (np.array(ys), py, np.array(ks))
