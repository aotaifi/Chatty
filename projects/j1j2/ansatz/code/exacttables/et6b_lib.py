"""et6b_lib.py: class-A backflow dictionary at exact 6x6, REWRITTEN kernel (same columns as ws8bf_lib.pp_dict, definition in its docstring) plus the Jacobian from the same inversion.
Column (translation-tied key) = sum_g e_g sum_{a up, b down} (e det Fi[b,a] folded in) phi_m(z_g) with phi_m = z[r+o1] z[r+o2] or z[r+o1], r = U[a], displacement class ds = CLSD[U[a], D[b]].
Rewrite: per image one table Qr[r, :] = [z[r+o1] z[r+o2] (all o1,o2), z[r+o] (singles)], then for every (a,b) a contiguous gather acc[ds, m] += c * Qr[r, PIX[ds, m]] (no scatter, no itemcol/o1/o2 lookups
in the hot loop); acc is folded into the tied columns once per row.  Features: ALL sites (range unrestricted); the metadata RANGE2[col] = max over feature sites of min(d2(o), d2(o - Delta)) gives
the subsets 'distance <= 1' (RANGE2 <= 1), '<= 2' (<= 4, the 8x8 dictionary) and 'unrestricted'."""
import os, sys
import numpy as np, numba as nb
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'anatomy'))
from anat_lib import _decode, _gj_inv


def build(shimdir, rad2=100):
    sys.path.insert(0, shimdir); import ws8bf_lib as B
    tab = B.build_tables(rad2=rad2, singles=True); N = 36; L = 6
    nit = tab['nit']; maxi = int(nit.max()); PIX = np.zeros((N, maxi), np.int64); SH = tab['SH']
    for ds in range(1, N):
        for m in range(nit[ds]):
            o1 = tab['o1'][ds, m]; o2 = tab['o2'][ds, m]; PIX[ds, m] = o1 * N + o2 if o2 >= 0 else N * N + o1
    def red(c): return c if c <= L // 2 else c - L
    def d2(o): return red(o % L) ** 2 + red(o // L) ** 2
    rng2 = np.zeros(tab['nT'], np.int64)
    for kT, c in ((k, c) for c, k in enumerate(tab['info'])):
        pass
    for c, (D, F) in enumerate(tab['info']):
        Dd = D[0] + L * D[1]; vals = []
        for o in F:
            oo = o[0] + L * o[1]; od = ((o[0] - D[0]) % L) + L * ((o[1] - D[1]) % L); vals.append(min(d2(oo), d2(od)))
        rng2[c] = max(vals)
    return dict(tab=tab, PIX=PIX, O1=tab['o1'], O2=tab['o2'], maxi=maxi, nit=nit, itemcol=tab['itemcol'], CLSD=tab['CLSD'], SH=SH, nT=tab['nT'], RANGE2=rng2, info=tab['info'])


def image_structure(lat, SH):
    """each image g: img_g(r + o) = img_g(r) + p_g(o) (affine, point part p_g, one of 8).  Returns pid (nimg,), PO (8, 36) offset-site table of p(o)."""
    L = 6; N = 36; nimg = len(lat.IMG); pos = lambda s: (s % L, s // L); site = lambda x, y: (x % L) + L * (y % L); keys = {}; PO = []; pid = np.zeros(nimg, np.int64)
    for g in range(nimg):
        im = lat.IMG[g]; x0, y0 = pos(im[0]); po = tuple(site(pos(im[o])[0] - x0, pos(im[o])[1] - y0) for o in range(N))
        for r in range(N):
            for o in range(N): assert im[SH[r, o]] == SH[im[r], po[o]], 'image is not affine'
        if po not in keys: keys[po] = len(PO); PO.append(po)
        pid[g] = keys[po]
    assert len(PO) == 8; return pid, np.array(PO, np.int64)


@nb.njit(parallel=True, cache=True)
def dict2(f, codes, img, fl, pid, PO, O1, O2, nit, itemcol, SH, CLSD, nT):
    """returns val (K,), out (K, nT) = sum_g e_g sum_(a,b) c_ab phi_m (NOT divided by val), Jac (K, N*N), nsing.
    Per row: 8 base tables Zo_p[r', q] (z_g[r + o] = s_g x[img_g(r) + p_g o]: the table of an image is a row of the base table of its point part, so tables are built once per row, not per image) and the
    coefficients Cc[p, ds, r'] = sum c over (g, a, b); then acc[ds, :] = sum_(p, r') Cc[p, ds, r'] Zo_p[r', :] (one dense product, 35 x 288 x 666)."""
    K = codes.size; N = f.shape[0]; n = N // 2; NP = N * (N - 1) // 2; NQ = NP + N
    PQ = np.zeros((N, N), np.int64); q = 0
    for o1 in range(N):
        for o2 in range(o1 + 1, N):
            PQ[o1, o2] = q; q += 1
    val = np.zeros(K); out = np.zeros((K, nT)); Jac = np.zeros((K, N * N)); nsing = np.zeros(K, np.int64)
    for k in nb.prange(K):
        U = np.empty(n, np.int64); D = np.empty(n, np.int64); F = np.empty((n, n)); Fi = np.empty((n, n)); mp = np.empty(1)
        x1 = np.empty(N); Zo = np.empty((8, N, NQ)); Cc = np.zeros((8, N, N)); Cs = np.zeros((8, N, N)); acc = np.zeros((N, NQ)); code = codes[k]; s = 0.0; zr = np.empty(N)
        for t in range(N): x1[t] = 1.0 if ((code >> np.uint64(t)) & np.uint64(1)) else -1.0
        for p in range(8):
            for r in range(N):
                for o in range(N): zr[o] = x1[SH[r, PO[p, o]]]
                qq = 0
                for o1 in range(N):
                    z1 = zr[o1]
                    for o2 in range(o1 + 1, N):
                        Zo[p, r, qq] = z1 * zr[o2]; qq += 1
                for o in range(N): Zo[p, r, NP + o] = zr[o]
        for g in range(img.shape[0]):
            e = _decode(code, img[g], fl[g], U, D); fmx = 0.0
            for a in range(n):
                for b in range(n):
                    v = f[U[a], D[b]]; F[a, b] = v
                    if abs(v) > fmx: fmx = abs(v)
            det = _gj_inv(F, Fi, mp); s += e * det
            if mp[0] <= 1e-10 * fmx:
                nsing[k] += 1; continue
            ed = e * det; p = pid[g]; sg = 1.0 if x1[img[g][U[0]]] > 0 else -1.0
            for a in range(n):
                ia = U[a]; rr_ = img[g][ia]
                for b in range(n):
                    c = ed * Fi[b, a]; ib = D[b]; Jac[k, ia * N + ib] += c; ds = CLSD[ia, ib]; Cc[p, ds, rr_] += c; Cs[p, ds, rr_] += c * sg
        val[k] = s
        for ds in range(1, N):
            for p in range(8):
                for r in range(N):
                    cf = Cc[p, ds, r]; cs = Cs[p, ds, r]
                    zp = Zo[p, r]
                    for qx in range(NP): acc[ds, qx] += cf * zp[qx]
                    for qx in range(NP, NQ): acc[ds, qx] += cs * zp[qx]
        for ds in range(1, N):
            for m in range(nit[ds]):
                q2 = O2[ds, m]
                if q2 >= 0: out[k, itemcol[ds, m]] += acc[ds, PQ[O1[ds, m], q2]]
                else: out[k, itemcol[ds, m]] += acc[ds, NP + O1[ds, m]]
    return val, out, Jac, nsing.sum()
