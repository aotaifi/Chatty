#!/usr/bin/env python3
"""pp_hop3_lanczos.py PX.npz CONSTS.json [--K -0.4989409 --N 64 --nboot 2000 --a1 -0.2719568920508996 --E2 -31.90115207231904 --a2 -0.2] : moments <H^k> (k <= 6) of psi from its Born rows
(P_m(x), pp_hop3_born_px.py), cluster bootstrap over chains, and from them
  Lanczos p = 1 and p = 2 states in the basis {(H-E)^j psi}, E = consts E:  guide coefficients (p0 = 1, c1, c2) of Re[w psi (p0 + c1 (H-E) + c2 (H-E)^2) psi];  p = 1: alpha = c1 (check vs consts alpha),
  variational energies of p0, p1 (Lanczos), p2 (Lanczos) and of the loop state (1 + a2 (H - E2)) (1 + a1 (H - E1)) psi, per site and relative to K ((E/N - K)/|K|).
All algebra in the centred basis h = H - E (binomial from raw moments), scaled by the std of h for conditioning.  Prints LANCZOS_RESULT json to OUT."""
import argparse, json, sys, os
import numpy as np, scipy.linalg as sl
from math import comb
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument('px'); ap.add_argument('consts'); ap.add_argument('--out', default=None); ap.add_argument('--K', type=float, default=-0.4989409)
ap.add_argument('--N', type=int, default=64); ap.add_argument('--nboot', type=int, default=2000); ap.add_argument('--a1', type=float, default=-0.2719568920508996)
ap.add_argument('--E2', type=float, default=-31.90115207231904); ap.add_argument('--a2', type=float, default=-0.2); ap.add_argument('--seed', type=int, default=7)
ap.add_argument('--loop_coef', default='0.9763563762483948,-0.46552684561859226,0.05439137841017993')   # probe's (p0, c1, c2) in (H-E), E = consts E
a = ap.parse_args(); zs = [np.load(q) for q in a.px.split(',')]; Pm = np.concatenate([z['P'] for z in zs]); chain = np.concatenate([z['chain'] for z in zs]); z = dict(misses=sum(int(q['misses']) for q in zs)); c = json.load(open(a.consts)); E = float(c['E']); N = a.N
assert int(z['misses']) == 0, 'lookup misses'


# rows centred one by one (no cancellation between large raw moments): Pc_m = ((H-E)^m psi)/psi = sum_j C(m,j) (-E)^(m-j) P_j
Pc = np.stack([sum(comb(mm, j) * (-E) ** (mm - j) * Pm[:, j] for j in range(mm + 1)) for mm in range(4)], 1)
PAIR = [(k // 2, k - k // 2) for k in range(7)]


def raw_moments(Pc):      # <(H-E)^k>, k = 0..6 (Born rows: <h^2m> = <Pc_m^2>, <h^(2m+1)> = <Pc_m Pc_(m+1)>)
    return np.array([np.mean(Pc[:, i] * Pc[:, j]) for i, j in PAIR])


def central(m, E):        # already centred at E
    return m


def analyse(m):
    cm = central(m, E); s = np.sqrt(cm[2] - cm[1] ** 2) if cm[2] > cm[1] ** 2 else 1.0; cs = np.array([cm[k] / s ** k for k in range(7)])   # moments of h/s
    S = lambda n: np.array([[cs[i + j] for j in range(n)] for i in range(n)]); Hm = lambda n: np.array([[cs[i + j + 1] for j in range(n)] for i in range(n)])
    out = {}
    for n, name in ((1, 'p0'), (2, 'p1'), (3, 'p2')):
        ev, V = sl.eigh(Hm(n), S(n)); v = V[:, 0] / V[0, 0]; coef = np.array([v[j] / s ** j for j in range(n)])     # coefficients of (H-E)^j
        out[name] = dict(E=E + s * ev[0], coef=coef.tolist())
    # loop state in h-basis: (1 + a2 (h + E - E2)) (1 + a1 (h + E - E1)) with E1 = E (consts)
    p = np.polynomial.polynomial; q = p.polymul([1 + a.a2 * (E - a.E2), a.a2], [1.0, a.a1]); q = np.array(a.loop_coef_v) if a.loop_coef_v is not None else q; qs = np.array([q[j] * s ** j for j in range(3)])
    num = sum(qs[i] * qs[j] * cs[i + j + 1] for i in range(3) for j in range(3)); den = sum(qs[i] * qs[j] * cs[i + j] for i in range(3) for j in range(3))
    out['loop'] = dict(E=E + s * num / den, coef=q.tolist()); out['E0'] = E + cm[1]; out['var'] = cm[2] - cm[1] ** 2; out['alpha_check'] = out['p1']['coef'][1]
    return out


m = raw_moments(Pc); a.loop_coef_v = [float(t) for t in a.loop_coef.split(',')]; res = analyse(m)
a.loop_coef_v = None; res['loop_exactE2'] = analyse(m)['loop']; a.loop_coef_v = [float(t) for t in a.loop_coef.split(',')]
rng = np.random.default_rng(a.seed); ch = np.unique(chain); idx = {k: np.nonzero(chain == k)[0] for k in ch}; boots = []
# per-chain sums for a fast cluster bootstrap
cs_ = np.array([[np.sum(Pc[idx[k], PAIR[kk][0]] * Pc[idx[k], PAIR[kk][1]]) for kk in range(7)] for k in ch]); nn = np.array([len(idx[k]) for k in ch], float)
for b in range(a.nboot):
    pick = rng.integers(0, len(ch), len(ch)); mb = cs_[pick].sum(0) / nn[pick].sum(); boots.append(analyse(mb))
def stat(f): v = np.array([f(r) for r in boots]); return float(np.mean(v)), float(np.std(v, ddof=1))
rel = lambda e: (e / N - a.K) / abs(a.K)
R = dict(rows=int(len(Pm)), chains=int(len(ch)), E=E, N=N, K=a.K, moments_centred_at_E=m.tolist(), E0_site=res['E0'] / N, E0_site_err=stat(lambda r: r['E0'] / N)[1], var=res['var'], alpha_consts=float(c['alpha']),
         alpha_p1=res['p1']['coef'][1], alpha_p1_err=stat(lambda r: r['p1']['coef'][1])[1])
for k in ('p0', 'p1', 'p2', 'loop'):
    e = res[k]['E'] if k != 'p0' else res['E0']
    R[k] = dict(E_site=(e if k != 'p0' else e) / N, E_site_err=stat(lambda r: (r[k]['E'] if k != 'p0' else r['E0']) / N)[1], rel_to_K=rel(e), rel_to_K_err=stat(lambda r: rel(r[k]['E'] if k != 'p0' else r['E0']))[1])
for j in range(3): R['p2'][f'c{j}'] = res['p2']['coef'][j]; R['p2'][f'c{j}_err'] = stat(lambda r: r['p2']['coef'][j])[1]
R['loop']['E2_exact_state_E_site'] = res['loop_exactE2']['E'] / N; R['loop']['coef'] = res['loop']['coef']; R['loop']['a2'] = a.a2; R['loop']['E2'] = a.E2
R['p1']['c1'] = res['p1']['coef'][1]
al = R['alpha_p1'] - R['alpha_consts']; sg = (R['alpha_p1_err'] ** 2 + 0.00366182631188035 ** 2) ** 0.5     # consts alpha: VMC, err 0.00366 (vmc_pooled.json)
print(f'ALPHA_GATE {"PASS" if abs(al) < 3 * sg else "FAIL"}: Lanczos p=1 alpha from Born rows {R["alpha_p1"]:.5f} +- {R["alpha_p1_err"]:.5f} vs consts {R["alpha_consts"]:.5f} +- 0.00366: diff {al:.5f} = {al / sg:.2f} sigma')
dz = (R['E0_site'] - (-0.49660909189440583)) / (R['E0_site_err'] ** 2 + 2.0636533327512833e-05 ** 2) ** 0.5     # VMC consts run, vmc_pooled.json per_site E
print(f'MOM_E0_GATE {"PASS" if abs(dz) < 4 else "FAIL"}: <H>/N on the Born rows {R["E0_site"]:.7f} +- {R["E0_site_err"]:.1e} vs consts VMC -0.4966091 +- 2.1e-5: {dz:.2f} sigma')
print('LANCZOS_RESULT ' + json.dumps(R, indent=1))
if a.out: json.dump(R, open(a.out, 'w'), indent=1)
