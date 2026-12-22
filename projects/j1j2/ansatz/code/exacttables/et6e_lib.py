"""et6e_lib.py: double-exchange class vectors of a symmetric sector vector (translations x spin flip function space of symk6lib), exact.
Operator language (P_b = swap of the two spins of bond b, identity on parallel spins; S.S = P/2 - 1/4):  H_i = sum_{b in class i} J_b (P_b/2 - 1/4), Hhat_i = H_i + c_i, c_i = J_i n_i / 4.
Pair vector of an UNORDERED bond pair {a,b} (a != b):  w_{ab} psi = c_ab P_a P_b psi + c_ba P_b P_a psi,  c_ab = (J_a/2)(beta_{cl(b)} J_b/2)  (a = outer = applied last, b = inner = applied first);
 (P_a P_b psi)(s) = psi(P_b P_a s).  Disjoint bonds: both orders give the same operator, ONE term with c_ab + c_ba.  Bonds sharing a site: two different 3-cycles, two terms.
 Different pairs that produce the same permutation (e.g. triangles) are NOT merged: each ordered pair keeps its own term, so class sums and cross terms are exact.
Class = orbit of the unordered pair under translations x point group (symmetric, so the class sum maps symmetric vectors to symmetric vectors: it is an operator of the sector).
Kernel: out[i, c] = sum over unordered pairs in class c of the pair term at rep ids[i];  outB = the same with the sign (-1)^(number of executed swaps) (wrong-sign exchange: P' = -swap on antiparallel, +1 on parallel)."""
import numpy as np, numba as nb
from numba import njit, prange
import symk6lib as S


def bond_info(geo):
    N = geo.N; L = geo.L; nb_ = geo.NB; BI, BJ = geo.BI, geo.BJ
    pair_to_b = {}
    for b in range(nb_): pair_to_b[(min(BI[b], BJ[b]), max(BI[b], BJ[b]))] = b
    assert len(pair_to_b) == nb_
    def bond_image(g, b):
        i, j = g[BI[b]], g[BJ[b]]; return pair_to_b[(min(i, j), max(i, j))]
    def dist2(i, j):
        dx = (i % L - j % L) % L; dy = (i // L - j // L) % L
        dx = min(dx, L - dx); dy = min(dy, L - dy); return dx * dx + dy * dy
    # class of unordered pair under all 8N group elements
    cls = -np.ones((nb_, nb_), np.int64); keys = {}; info = []
    bimg = np.array([[bond_image(g, b) for b in range(nb_)] for g in geo.G])      # (8N, nb)
    for a in range(nb_):
        for b in range(a + 1, nb_):
            if cls[a, b] >= 0: continue
            orb = set()
            for g in range(len(geo.G)):
                x, y = bimg[g, a], bimg[g, b]; orb.add((min(x, y), max(x, y)))
            c = len(info)
            dm = min(dist2(i, j) for i in (BI[a], BJ[a]) for j in (BI[b], BJ[b]))
            share = len({BI[a], BJ[a]} & {BI[b], BJ[b]}) > 0
            info.append(dict(rep=(int(a), int(b)), size=len(orb), types=(int(a >= nb_ // 2), int(b >= nb_ // 2)), dmin2=int(dm), share=bool(share)))
            for (x, y) in orb: cls[x, y] = c; cls[y, x] = c
    return cls, info


def coef_table(geo, beta):
    """c[a, b] = (J_a / 2) (beta_{cl b} J_b / 2), outer a, inner b."""
    nb_ = geo.NB; J = geo.JB; cl = (np.arange(nb_) >= nb_ // 2).astype(int); c = np.zeros((nb_, nb_))
    for a in range(nb_):
        for b in range(nb_): c[a, b] = (J[a] / 2) * (beta[cl[b]] * J[b] / 2)
    return c


@njit(inline='always')
def _psi_at(R, psi, tabT, FULL, code):
    cv = S.canon(tabT, FULL, code); j = S.bsearch(R, cv)
    return psi[j]


@njit(parallel=True)
def class_vectors(R, psi, ids, lo, hi, BI, BJ, cls, coef, ncls, tabT, FULL, out, outB):
    nb_ = BI.shape[0]
    MK = np.empty(nb_, np.uint64)
    for b in range(nb_): MK[b] = (np.uint64(1) << np.uint64(BI[b])) | (np.uint64(1) << np.uint64(BJ[b]))
    for i in prange(lo, hi):
        ii = ids[i]; s = R[ii]; p0 = psi[ii]
        ap = np.empty(nb_, np.bool_); v1 = np.empty(nb_); s1c = np.empty(nb_, np.uint64)
        for b in range(nb_):
            ap[b] = ((s >> np.uint64(BI[b])) & np.uint64(1)) != ((s >> np.uint64(BJ[b])) & np.uint64(1))
            if ap[b]:
                s1c[b] = s ^ MK[b]; v1[b] = _psi_at(R, psi, tabT, FULL, s1c[b])
            else:
                s1c[b] = s; v1[b] = p0
        for a in range(nb_):
            for b in range(a + 1, nb_):
                shared = (BI[a] == BI[b]) or (BI[a] == BJ[b]) or (BJ[a] == BI[b]) or (BJ[a] == BJ[b]); c = cls[a, b]
                if not shared:
                    # disjoint: one term, coefficient c_ab + c_ba, both orders the same configuration
                    if ap[a] and ap[b]:
                        v = _psi_at(R, psi, tabT, FULL, s ^ MK[a] ^ MK[b]); sg = 1.0
                    elif ap[a]: v = v1[a]; sg = -1.0
                    elif ap[b]: v = v1[b]; sg = -1.0
                    else: v = p0; sg = 1.0
                    cf = coef[a, b] + coef[b, a]
                    out[i - lo, c] += cf * v; outB[i - lo, c] += cf * sg * v
                else:
                    for o in range(2):
                        if o == 0: x = a; y = b
                        else: x = b; y = a
                        # outer x applied last: psi(P_y P_x s): first x on s, then y
                        sx = s1c[x]; sw = 1 if ap[x] else 0
                        if ((sx >> np.uint64(BI[y])) & np.uint64(1)) != ((sx >> np.uint64(BJ[y])) & np.uint64(1)):
                            s2 = sx ^ MK[y]; sw += 1
                            if s2 == s: v = p0
                            else: v = _psi_at(R, psi, tabT, FULL, s2)
                        else: v = v1[x]
                        sg = 1.0 if (sw % 2 == 0) else -1.0
                        out[i - lo, c] += coef[x, y] * v; outB[i - lo, c] += coef[x, y] * sg * v
