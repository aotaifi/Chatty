"""pp8_tinv.py: translation-invariant singlet pairing f(i, j) = g(r_i - r_j) with mean-field boundary conditions, as a linear map f = A theta
(FN-lead 12-08: main arm of the pure pair product at 8x8).  Site i = x + L y (rbmpp_lib / pp2_lemma convention).

Convention of the code: psi(sigma) = eps(sigma) det f[U, D], i.e. the pair operator sum_ij f_ij c+_{i up} c+_{j dn}; a SINGLET pair needs f_ij = f_ji.
Boundary conditions bc = (bx, by), b = +1 periodic, -1 antiperiodic, for the fermions of the mean-field state (c_{r + L e_x} = bx c_r):
  f(i, j) = G(dx, dy) * bx^[x_i - x_j < 0] * by^[y_i - y_j < 0],   (dx, dy) = (r_i - r_j) mod L  (the displacement folded into [0, L)^2).
Then f(T i, T j) = s(i) s(j) f(i, j) for a lattice translation T, with s(i) = b for a site that wraps under T (gauge covariance, 'translation invariant
with the BC signs'); the spin state det is invariant up to prod_i s(i) = b^L = +1 (L even) times the fixed reordering sign.
Singlet: f = f^T ties G(d) to G(-d mod L) with the sign of the fold; a self-paired displacement (2d = 0 mod L) with b = -1 in a direction where d = L/2 is forced to 0.
f_ii (d = 0) never enters det f[U, D] (U, D disjoint): dropped.  Parameters theta_c = G(d_c) of one representative d_c per class {d, -d}:
  PBC-PBC 33, PBC-APBC 31, APBC-APBC 31 at L = 8 (counted by build(): 63 displacements d != 0 = 30 pairs {d, -d} + 3 self-paired
  (4,0), (0,4), (4,4); a self-paired one is forced to 0 when its fold sign is -1: (4,0) if bx = -1, (0,4) if by = -1, (4,4) if bx by = -1).
build(L, bc) -> A (N*N, P) float64 (columns with disjoint support, entries +-1/0), disp (P, 2) representative displacements.
"""
import numpy as np


def fold_sign(L, bc, i, j):
    xi, yi, xj, yj = i % L, i // L, j % L, j // L
    dx, dy = xi - xj, yi - yj; s = 1
    if dx < 0: dx += L; s *= bc[0]
    if dy < 0: dy += L; s *= bc[1]
    return dx, dy, s


def build(L=8, bc=(1, -1)):
    N = L * L; cols = {}; order = []
    E = np.zeros((L, L, N * N))                                  # E[d] = matrix with sign(i, j) at pairs (i, j) of folded displacement d
    for i in range(N):
        for j in range(N):
            dx, dy, s = fold_sign(L, bc, i, j); E[dx, dy, i * N + j] = s
    A = []; disp = []
    for dy in range(L):
        for dx in range(L):
            if dx == 0 and dy == 0: continue
            B = E[dx, dy] + E[dx, dy].reshape(N, N).T.ravel()     # singlet: f + f^T restricted to this displacement's class
            nz = np.nonzero(B)[0]
            if not len(nz): continue                              # forced zero (self-paired with an antiperiodic sign)
            key = tuple(nz)
            if key in cols: continue                              # -d of an earlier representative (same support, tied value)
            cols[key] = len(A); A.append(B / np.abs(B[nz]).max()); disp.append((dx, dy))
    A = np.stack(A, 1)
    return A, np.array(disp)


def translate_perm(L, ax, ay):
    N = L * L; T = np.empty(N, int); w = np.zeros(N, int)
    for i in range(N):
        x, y = i % L, i // L; X, Y = x + ax, y + ay
        T[i] = (X % L) + L * (Y % L); w[i] = (X >= L) * 1 + (Y >= L) * 2   # bit 0: wrapped in x, bit 1: wrapped in y
    return T, w


def covariance_error(f, L, bc):
    """max |f(T i, T j) - s(i) s(j) f(i, j)| over the two unit translations; s(i) = bx if i wraps in x, by if it wraps in y."""
    err = 0.0
    for ax, ay in ((1, 0), (0, 1)):
        T, w = translate_perm(L, ax, ay)
        s = np.where(w & 1, bc[0], 1) * np.where(w & 2, bc[1], 1)
        err = max(err, np.abs(f[np.ix_(T, T)] - s[:, None] * s[None, :] * f).max())
    return err
