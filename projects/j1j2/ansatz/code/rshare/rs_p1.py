"""rs_p1.py: rows for P1 = the attached-step state chi(f, b1, b2) = [1 + b1 (H1 - E1) + b2 (H2 - E2)] D_f at 8x8 (K4: f_3, b1 = b2 = alpha_4; K5: f/b1/b2 of k5/fit/fit_T.npz), reusing k5lib (t-mode guide for chi(x), chi(y_a), E_L;
chi_rows_grad for d chi/d(f upper triangle 2016, b1, b2)).  Rows are Born(|D_f|^2) configurations (rs_p1_sample.py) reweighted by w = (chi/D_f)^2: averages over |chi|^2.  O = d chi / chi,
E_L = d(x) + sum_a K_a chi(y_a)/chi(x).  E1, E2 fixed constants as in the K5 fit (k5/prep/choice_k5.json)."""
import os, sys, json
import numpy as np
K5DIR = os.environ.get('RS_CODE', '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code') + '/k5'; sys.path.insert(0, K5DIR)
os.environ.setdefault('GFMC_M1_CODE', '/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/code_snap/m1'); sys.path.insert(1, os.environ['GFMC_M1_CODE'])
import k5lib as K5, jax
R0 = os.environ.get('RS_R0', '/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/')
CH = json.load(open(R0 + 'k5/prep/choice_k5.json'))


def state_params(state):
    E1, E2 = CH['E1'], CH['E2']
    if state == 'p1k4': f = np.array(np.load(R0 + 'k4/inputs/psi3_params.npz')['f'], float); b1 = b2 = CH['alpha']
    else: z = np.load(R0 + 'k5/fit/fit_T.npz'); f = np.array(z['f'], float); b1, b2 = float(z['b1']), float(z['b2'])
    return 0.5 * (f + f.T) * (1 - np.eye(64)), b1, b2, E1, E2


class P1Source:
    def __init__(self, state, seed, nchain=64, burn=0, space=0, out=None, role=None, j=None, chunk=16):
        self.f, self.b1, self.b2, self.E1, self.E2 = state_params(state); self.P = 2016 + 2; self.chunk = chunk; self.acc = float('nan')
        self.g = K5.K5Guide(self.f, 8, 'full', self.b1, self.b2, self.E1, self.E2, mode='t', wchunk=chunk, gc=8); self.lat = self.g.lat
        z = np.load(f'{out}/codes/{role}_{j}.npz'); self.codes = z['codes']; self.pos = 0; self.K = 0.5 * self.g.JB

    def rows(self):
        cs = self.codes[self.pos:self.pos + 256]; self.pos += len(cs)
        if len(cs) == 0: raise RuntimeError('codes exhausted')
        X = (((cs[:, None] >> np.arange(64, dtype=np.uint64)[None]) & np.uint64(1)).astype(np.float64)) * 2 - 1
        out = []
        for i in range(0, len(X), self.chunk):
            x = X[i:i + self.chunk]; P = self.g.parts(x); cx, cy = self.g.chi(P); El = (P['d1x'] + P['d2x']) + np.sum(self.K[None] * cy, 1) / cx
            val = None; Os = []
            for st, v, J in K5.chi_rows_grad(self.lat, self.f, x, P['m'], self.b1, self.b2, self.E1, self.E2, chunk=len(x)): val = np.asarray(v); Os.append(np.asarray(J))
            Jm = np.concatenate(Os, 0); assert np.allclose(val, cx, rtol=1e-8), 'chi_rows_grad value != guide chi'
            out.append((Jm / cx[:, None], El, (cx / P['psi']) ** 2))
        return out
