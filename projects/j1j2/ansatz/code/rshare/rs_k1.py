"""rs_k1.py: known case K1, exact 6x6 projected pair product (items 107 / 109).  Rows are iid draws of orbit representatives with probability W psi^2 (W = n * orbit size, as in exacttables/et6_pass.py),
exactly the Born distribution of the symmetric state.  State a (k1a): psi(f), f = fnslope_pp_data/f_base.npy, parameters = the 36x36 entries f[u,d] (1296), O = Jac/val (et6_lib.fused: Jac = d val/d f[u,d]),
E_L = (H psi)/psi from the stored exact tables (hv.npz).  prep:  python3 rs_k1.py prep  writes /scratch/a/A.Otaifi/reachable_share/k1/reps.npz.   exact: python3 rs_k1.py exact  -> exact g, S, sigma2, R, R_lambda from the stored Gram."""
import os, sys, time, json
import numpy as np
C = '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/'
for d in ('exacttables', 'anatomy', 'fngrad'): sys.path.insert(0, C + d)
SYM = '/scratch/a/A.Otaifi/symK_6x6_data'; FS = '/scratch/a/A.Otaifi/fnslope_pp_data'; AD = '/scratch/a/A.Otaifi/exact_tables_6x6'; OUT = '/scratch/a/A.Otaifi/reachable_share/k1'
REPS = OUT + '/reps.npz'


def prep():
    os.makedirs(OUT, exist_ok=True)
    R = np.load(f'{SYM}/R.npy', mmap_mode='r'); n = np.load(f'{SYM}/n.npy'); z = np.load(f'{AD}/ids.npz'); ids, osz = z['ids'], z['osz']
    W = n[ids].astype(np.float64) * osz; psi = np.load(f'{FS}/base.npz')['psi']; hv = np.load(f'{FS}/hv.npz'); Hp = hv['gm0']; Eb = float(hv['Ebar'])
    psi_i = psi[ids]; Hp_i = Hp[ids]; p = W * psi_i ** 2; p /= p.sum(); cdf = np.cumsum(p)
    el = Hp_i / psi_i; E = float(np.sum(p * el)); var = float(np.sum(p * (el - E) ** 2))
    np.savez(REPS, codes=np.ascontiguousarray(R[ids]).astype(np.uint64), psi=psi_i, Hp=Hp_i, cdf=cdf, Eb=Eb)
    print('prep: reps', len(ids), 'E_born', E, 'Ebar', Eb, 'var(E_L)', var)


class K1Source:
    def __init__(self, state, seed, chunk=1024, role='C', j=0, n=0, out=None):
        self.state = state; self.rng = np.random.default_rng(seed); self.chunk = chunk
        if state == 'k1b':   # disjoint slices of the iid pool written by rs_k1b_prep.py (C_j: [j*15000, ..), then A_j, B_j)
            pool = np.load(f'{out}/pool.npz', mmap_mode='r'); self.pO = np.load(f'{out}/O.npy', mmap_mode='r') if os.path.exists(f'{out}/O.npy') else pool['O']   # O.npy = pool['O'] extracted (npz cannot be memory-mapped); self.pE = pool['El']; self.P = self.pO.shape[1]; npair, nC, nAB = [int(v) for v in pool['layout']]
            self.lo = {'C': j * nC, 'A': npair * nC + j * nAB, 'B': npair * nC + npair * nAB + j * nAB}[role]; self.pos = 0; self.n = n
            assert self.lo + n <= len(self.pO), 'pool too small'; return
        import anat_lib as A, et6_lib as E
        self.E = E
        z = np.load(REPS); self.codes = z['codes']; self.psi = z['psi']; self.Hp = z['Hp']; self.cdf = z['cdf']; self.cdf[-1] = 1.0
        self.f = np.load(f'{FS}/f_base.npy'); self.lat = A.Lat(6); self.N = 36; self.P = 36 * 36
        self.MSb, self.PSb, self.MMb = E.bond_tables(self.lat); self.z4 = (np.zeros((0, 2, 4), np.int64), np.zeros((0, 2, 4), np.int64), np.zeros((0, 2), np.int64), np.zeros(0, np.int64))

    def jac(self, codes):
        v, J, S, Dbl, ns = self.E.fused(self.f, codes, self.lat.IMG, self.lat.FL, self.MSb, self.PSb, self.MMb, *self.z4, 0); return v, J

    def rows(self):
        if self.state == 'k1b':
            a = self.lo + self.pos; b = min(a + self.chunk, self.lo + self.n); self.pos += b - a
            return [(np.asarray(self.pO[a:b], dtype=np.float64), np.asarray(self.pE[a:b], dtype=np.float64))]
        idx = np.searchsorted(self.cdf, self.rng.random(self.chunk)); codes = np.ascontiguousarray(self.codes[idx])
        v, J = self.jac(codes); return [(J / v[:, None], self.Hp[idx] / self.psi[idx])]


def exact():
    """exact g, S, sigma2, R from the stored Gram of et6_pass (columns val, Jac(1296), S_b, Dbl, r, null); R(lambda) for the iso grid and rel grid, pinv value."""
    import json
    z = np.load(f'{AD}/G.npz', allow_pickle=True); G = z['G']; lay = json.loads(str(z['layout'])); a, b = lay['jac']; ir = lay['r']
    gvv = G[0, 0]; mO = G[a:b, 0] / gvv; mE = G[0, ir] / gvv; g = G[a:b, ir] / gvv - mO * mE; S = G[a:b, a:b] / gvv - np.outer(mO, mO); var = G[ir, ir] / gvv - mE ** 2
    return g, S, var, mE


if __name__ == '__main__':
    if sys.argv[1] == 'prep': prep()
    if sys.argv[1] == 'exact':
        g, S, var, mE = exact(); ev, U = np.linalg.eigh(S); x = U.T @ g
        for rc in (1e-8, 1e-10, 1e-12, 1e-13): k = ev > rc * ev.max(); print('pinv R', rc, float(np.sum(x[k] ** 2 / ev[k]) / var), 'dropped', int((~k).sum()))
        print('mean eps', mE, 'var', var, 'trS/P', np.trace(S) / len(S))
