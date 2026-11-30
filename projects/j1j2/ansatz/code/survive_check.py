"""survive_check.py: survival of a stored round through the final Lanczos step, exact 6x6 (STORAGE_PROBLEM 'SURVIVAL OF A STORED ROUND ...').
usage: python3 -I survive_check.py RUNDIR            (full job)
       python3 -I survive_check.py --time CHUNKS     (time CHUNKS row-chunks of one matvec, no output)
       python3 -I survive_check.py --gate RUNDIR     (gate on RUNDIR/result.json)
H: Heisenberg J1=1, J2=0.5 on the 6x6 torus, symmetric k=0 sector, rep basis v_r = sqrt(n_r) psi_r (n = orbit norms, csr/norb.npy):
 (H v)_r = D0_r v_r + sum_b HW_b sqrt(n_r/n_r') v_r'  over the valid (antiparallel) bonds of tables nb_J1/nb_J2 (as bond_split.build, all entries kept, S^z basis, signs inside psi).
All inner products are plain sums over v (= sum_r n_r psi_r^2 ...).  Matvec streams the tables in row chunks (no matrix held).
"""
import os, sys, json, time, hashlib
import numpy as np

TAB = '/scratch/a/A.Otaifi/ansatz_runs/c2_t0b_6x6/tables'
CSRD = '/project/theorie/a/A.Otaifi/Chatty/runs/stall6/csr'
PSI0 = '/project/theorie/a/A.Otaifi/Chatty/runs/stall6/data/psi0_6x6_table.npz'
AR = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6'
SR1 = f'{AR}/cycle5_r1/S_R1.npy'
CHI0 = f'{AR}/ref2hop/NNx/x1/x1fit/tables/t_R.npy'
CHI1 = f'{AR}/cycle6f_store/fit0/fit/tables/t_R.npy'     # arm C chi_1 (c6_ex1 task c1_C_1 'chi')
E0 = -18.137147540071613
NS = 36
HW = np.concatenate([np.full(72, 0.5), np.full(72, 0.25)])
JW = np.concatenate([np.ones(72), np.full(72, 0.5)])
R = 131072
T0 = time.time()


def log(m): print(f'[{time.time() - T0:7.0f}s] {m}', flush=True)


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()


class Ham:
    def __init__(self, n):
        self.D = n.shape[0]; self.sn = np.sqrt(n.astype(np.float64)); self.isn = 1.0 / self.sn
        self.t1 = np.load(f'{TAB}/nb_J1.npy', mmap_mode='r'); self.t2 = np.load(f'{TAB}/nb_J2.npy', mmap_mode='r')
        assert self.t1.shape == (self.D, 72) and self.t2.shape == (self.D, 72)

    def mvs(self, vs, shift=0.0, chunks=None):
        """list of vectors -> list of (H - shift) v, one pass over the tables."""
        ys = [np.empty_like(v) for v in vs]
        for c, i0 in enumerate(range(0, self.D, R)):
            if chunks is not None and c >= chunks: break
            i1 = min(self.D, i0 + R)
            t = np.concatenate([self.t1[i0:i1], self.t2[i0:i1]], 1); valid = t >= 0; tt = np.where(valid, t, 0)
            d0 = 27.0 - 0.5 * (valid * JW[None, :]).sum(1); wgt = HW[None, :] * valid * self.isn[tt]; sn = self.sn[i0:i1]
            for v, y in zip(vs, ys):
                y[i0:i1] = (d0 - shift) * v[i0:i1] + (wgt * v[tt]).sum(1) * sn
            if c % 20 == 0: log(f'mvs chunk {c}')
        return ys

    def mv(self, v, shift=0.0, chunks=None): return self.mvs([v], shift, chunks)[0]


def moments(v, hv, w2, label):
    """v normalised; hv = raw H v; w2 = (H-E0)^2 v.  m1..m4 of (H-E0), E_var from raw H v, exact 2x2 generalised optimum in span{v, H v}."""
    w1 = hv - E0 * v
    m1 = float(v @ w1); m2 = float(w1 @ w1); m3 = float(w1 @ w2); m4 = float(w2 @ w2)
    evar = float(v @ hv)
    A = np.array([[m1, m2], [m2, m3]]); G = np.array([[1.0, m1], [m1, m2]])
    ev = np.linalg.eigvals(np.linalg.solve(G, A)).real; Lp = float(ev.min())
    log(f'{label}: m1..m4 {m1:.10g} {m2:.10g} {m3:.10g} {m4:.10g} evar-E0 {evar - E0:.10g} L-E0 {Lp:.10g}')
    return dict(m1=m1, m2=m2, m3=m3, m4=m4, evar_minus_E0=evar - E0, L_minus_E0=Lp, evar=evar, L=Lp + E0,
                gain=(evar - E0) - Lp, gain_lead=m2 * m2 / m3, gain_ratio=((evar - E0) - Lp) / (m2 * m2 / m3),
                s_pred=m2 * m4 / m3 ** 2 - 1.0, s_broken=m2 * (1.3 * m3 ** 2 / m2) / m3 ** 2 - 1.0)


def state(la, S, n):
    a = np.exp(la - la.max()); psi = S.astype(np.float64) * a
    v = psi * np.sqrt(n.astype(np.float64)); return v / np.linalg.norm(v)


def gate(rd):
    r = json.load(open(f'{rd}/result.json')); ok = True
    a = abs(r['psi0']['m1'] - r['psi0']['evar_minus_E0']) / abs(r['psi0']['m1']); print('known1: m_1 vs E_var - E0 rel', a, 'PASS' if a <= 1e-10 else 'FAIL'); ok &= a <= 1e-10
    b = r['exact']['resid_ratio']; print('known2: |(H-E0)psi0_exact|/|psi0_exact|', b, 'PASS' if b <= 1e-10 else 'FAIL'); ok &= b <= 1e-10
    c = abs(r['psi0']['s_broken'] - r['psi0']['s_pred']); print('broken: s with m4 -> 1.3 m3^2/m2 =', r['psi0']['s_broken'], 'vs s_pred', r['psi0']['s_pred'], 'differs by', c, 'PASS' if c > 1e-3 else 'FAIL'); ok &= c > 1e-3
    d = r['psi0']['gain_ratio']; print('known3 (reported, no cut): gain / (m2^2/m3) =', d)
    print('GATE', 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)


def main():
    if sys.argv[1] == '--gate': gate(sys.argv[2])
    n = np.load(f'{CSRD}/norb.npy'); H = Ham(n)
    if sys.argv[1] == '--time':
        v = np.random.default_rng(0).standard_normal(H.D); t = time.time(); H.mv(v, chunks=int(sys.argv[2])); print('sec for chunks', time.time() - t); return
    rd = sys.argv[1]; S = np.load(SR1); out = dict(sign=SR1, sign_md5=md5(SR1), chi0=CHI0, chi1=CHI1, E0=E0)
    z = np.load(PSI0); amp = z['amp']; ve = amp * np.sqrt(n.astype(np.float64)); nv = np.linalg.norm(ve); ve = ve / nv
    la0 = np.load(CHI0); la1 = np.load(CHI1); v0 = state(la0, S, n); v1 = state(la1, S, n)
    he, h0, h1 = H.mvs([ve, v0, v1]); log('pass 1 done')
    w0 = h0 - E0 * v0; w1 = h1 - E0 * v1
    x0, x1 = H.mvs([w0, w1], shift=E0); log('pass 2 done')
    out['exact'] = dict(resid_ratio=float(np.linalg.norm(he - E0 * ve)), evar=float(ve @ he), E0_table=float(z['E0']), norm_psi_n=float(nv),
                        sign_wrong_orbit_frac_vs_S_R1=float(((amp * S) < 0).mean()), sign_wrong_weight_vs_S_R1=float(((amp * S) ** 2 * n)[(amp * S) < 0].sum() / (amp ** 2 * n).sum()))
    log(f"exact psi0: resid ratio {out['exact']['resid_ratio']:.3e}  E_var {out['exact']['evar']:.12f}  (E0 {E0})")
    out['psi0'] = moments(v0, h0, x0, 'psi_0 = S_R1 chi_0')
    out['psi1'] = moments(v1, h1, x1, 'psi_1 = S_R1 chi_1')
    p0, p1 = out['psi0'], out['psi1']
    out['s_var'] = (p0['L'] - p1['L']) / (p0['evar'] - p1['evar'])
    out['per_site'] = {k: dict(evar_minus_E0=out[k]['evar_minus_E0'] / NS, L_minus_E0=out[k]['L_minus_E0'] / NS) for k in ('psi0', 'psi1')}
    # s_FN from c6_ex1/result.json
    rj = json.load(open('/project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6/c6_ex1/result.json'))
    tk = rj['tasks']
    N = dict(chi0_bare=tk['known0']['N_start'], chi0_step=tk['c1_base']['N'], chi1_bare=tk['c1_C_1']['N_alpha0'], chi1_step=tk['c1_C_1']['N'])
    out['FN'] = dict(N=N, keys=dict(chi0_bare='tasks/known0/N_start (= tasks/c1_base/N_alpha0 %r)' % tk['c1_base']['N_alpha0'], chi0_step='tasks/c1_base/N', chi1_bare='tasks/c1_C_1/N_alpha0', chi1_step='tasks/c1_C_1/N'),
                     gain_bare=N['chi0_bare'] - N['chi1_bare'], gain_step=N['chi0_step'] - N['chi1_step'], s_FN=(N['chi0_step'] - N['chi1_step']) / (N['chi0_bare'] - N['chi1_bare']))
    out['verdict_s'] = dict(s_pred=p0['s_pred'], s_var=out['s_var'], s_FN=out['FN']['s_FN'], pred_minus_var=p0['s_pred'] - out['s_var'], var_minus_FN=out['s_var'] - out['FN']['s_FN'])
    json.dump(out, open(f'{rd}/result.json', 'w'), indent=1); log('wrote result.json'); print('VERDICT_SURVIVE DONE', json.dumps(out['verdict_s']), flush=True)


if __name__ == '__main__': main()
