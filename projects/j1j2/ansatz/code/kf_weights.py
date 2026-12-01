#!/usr/bin/env python3
"""kf_weights.py SIGN.npy [SIGN2 ...] -> per sign: E, E_L moments of chi_0 (eb_tables.CHI0, amplitude exp(chi - max), unfloored, as grade_gpu.Grader.moments), u = 1 + ASTAR (E_L - E),
flip-set weights  w_u = sum_{u<0} n a^2 |u| / sum n a^2 |u|,  w_0 = sum_{u<0} n a^2 / sum n a^2, row share. CPU, threaded numpy; E_L = D0 + sum_viol HW a_y/a_x - sum_kept HW a_y/a_x (kept: s_x s_y < 0)  [= Hmag of grade_gpu]."""
import os, sys, json
sys.dont_write_bytecode = True
import numpy as np
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eb_tables as EB
import bond_split as BS
def el(a, s, RS=32768):
    D = len(a); t1 = np.load(f'{BS.TAB}/nb_J1.npy', mmap_mode='r'); t2 = np.load(f'{BS.TAB}/nb_J2.npy', mmap_mode='r'); out = np.empty(D)
    def chunk(i0):
        i1 = min(D, i0 + RS); t = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); va = t >= 0; tt = np.where(va, t, 0)
        kept = va & (s[i0:i1, None] * s[tt] < 0); viol = va & ~kept; r = a[tt] / a[i0:i1, None]
        out[i0:i1] = 27.0 - 0.5 * (va * BS.JW[None, :]).sum(1) + (viol * BS.HW * r).sum(1) - (kept * BS.HW * r).sum(1)
    with ThreadPoolExecutor(10) as ex: list(ex.map(chunk, range(0, D, RS)))
    return out
def weights(sp, chi, n, tag=None):
    s = np.load(sp).astype(np.float64); assert set(np.unique(s)) <= {-1.0, 1.0}
    a = np.exp(chi - chi.max()); E_L = el(a, s); w = n * a * a; E = float((w * E_L).sum() / w.sum()); u = 1 + EB.ASTAR * (E_L - E); neg = u < 0; wu = w * np.abs(u)
    return dict(sign=sp, E=E, share_rows=float(neg.mean()), w_born=float(w[neg].sum() / w.sum()), w_u=float(wu[neg].sum() / wu.sum()), n_neg=int(neg.sum()), min_absu=float(np.abs(u).min()), E_L=E_L, u=u)
if __name__ == '__main__':
    chi = np.load(EB.CHI0).astype(np.float64); n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); R = []
    for sp in sys.argv[1:]:
        r = weights(sp, chi, n); EL = r.pop('E_L'); r.pop('u'); R.append(r); print(json.dumps(r), flush=True)
