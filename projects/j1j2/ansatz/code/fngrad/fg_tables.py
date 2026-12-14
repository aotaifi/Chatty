"""fg_tables.py STATE DAT OUT RUNDIR [NS]: exact-table side of the FN-gradient-in-class step (STATE A or PA).
 psi, phi (FN), E_FN, true gradient G = g/psi, Jacobi factor (fj_fix b1, E' = E_FN), Lanczos beta, joint (beta, c), the four forcing functions w, the model gradients
 G_model(rho) for (4), function-space cosines (Born metric), known cases; then the Born/G^2 defensive importance sample (idx, weights, F at the sample) for the O accumulation.
"""
import os, sys, json, time
import numpy as np
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fgtab as T, symk6lib as S, amplib as AL
STATE, DAT, OUT, RUNDIR = sys.argv[1:5]; NS = int(sys.argv[5]) if len(sys.argv) > 5 else 3_000_000
NT = int(os.environ.get('NUMBA_NUM_THREADS', '1')); T0 = time.time()
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:7.0f}s PROGRESS tab', STATE, *a, flush=True)
REC = {'A': 6.074628265641103e-05, 'PA': 3.52494376767925e-05}[STATE]
meta = json.load(open(f'{DAT}/meta.json')); geo = S.Geo(meta['L'], 0.5)
n = np.load(f'{DAT}/n.npy'); R = np.load(f'{DAT}/R.npy', mmap_mode='r'); idx = np.load(f'{DAT}/idx.npy', mmap_mode='r')
sec = S.Sector(geo, R, n, np.load(f'{DAT}/indptr.npy'), idx, np.load(f'{DAT}/d0.npy'), meta['E0']); N = geo.N; E0 = sec.E0; site = lambda E: (E - E0) / N
amp = AL.Amp(sec, tol=1e-5, log=log)
TESTG = os.environ.get('TEST_GUIDE')   # 4x4 coverage only
if TESTG: psi = np.load(TESTG)
else:
    l = np.load(f'{DAT}/logpsi_A.npy'); psi = np.exp(l - l.real.max()).real.copy(); del l
if STATE == 'PA' and not TESTG:
    pidx = np.load(f'{DAT}/pidx.npy', mmap_mode='r'); psi = S.project(np.asarray(pidx), S.CHARS['A1'], psi); del pidx
psi = amp.normed(psi); np.save(f'{OUT}/psi_{STATE}.npy', psi)
res = dict(state=STATE, threads=NT)
Ef, phi, info = amp.solve(psi, tol=1e-7); res['E_FN_site'] = site(Ef); res['E_FN_diff_to_record'] = site(Ef) - REC; res['solve'] = info
assert TESTG or abs(site(Ef) - REC) < 2e-8; log('FN start', site(Ef), info); np.save(f'{OUT}/phi_{STATE}.npy', phi)
p = sec.n * psi * psi; p /= p.sum()
Hp = sec.Hv(psi); Ev = float(np.sum(sec.n * psi * Hp)); EL = np.divide(Hp, psi, out=np.zeros_like(Hp), where=psi != 0); res['E_var_site'] = site(Ev)
g = amp.g_true(psi, phi); G = np.divide(g, psi, out=np.zeros_like(g), where=psi != 0); del g
res['g_dot_psi'] = float(np.sum(sec.n * G * psi * psi)); G2 = float(np.sum(p * G * G)); res['G2_born'] = G2; res['G_mean'] = float(np.sum(p * G))
# ---- known case: exact rho reproduces g; rho = const gives 0; solver precision from a second solve at tighter tolerance
a = np.maximum(np.abs(psi), 1e-15); Gm_exact = T.g_model(amp, psi, phi / a) / psi; Gm_const = T.g_model(amp, psi, np.ones_like(psi)) / psi
res['known_exact_rho_vs_G_maxabs_rel'] = float(np.abs(Gm_exact - G).max() / np.abs(G).max()); res['known_const_rho_maxabs'] = float(np.abs(Gm_const).max())
_, phi2, _ = amp.solve(psi, x0phi=phi, tol=1e-9); G_tight = T.g_model(amp, psi, phi2 / a) / psi
res['solver_precision_G_rel_tol1e-7_vs_1e-9'] = float(np.sqrt(np.sum(p * (G_tight - G) ** 2) / G2)); del phi2, G_tight, Gm_exact, Gm_const
log('known cases', {k: res[k] for k in res if k.startswith(('known', 'solver'))})
# ---- Jacobi factor
Dg = np.empty(sec.D); s = amp.signs(psi); S._diag_fn(amp.indptr, amp.idx, sec.J1h, sec.J2h, s, a / np.sqrt(np.sum(sec.n * a * a)), sec.d0, Dg)
fcap, jinfo = T.jacobi_b1(amp, psi, Ef, EL, Dg); res['jacobi'] = jinfo; log('jacobi', jinfo); del Dg
# ---- Lanczos factor and joint (beta, c)
bL, ELanc = T.lanczos_beta(amp, psi, Hp); res['lanczos'] = dict(beta=bL, E_var_site=site(ELanc), alpha_equiv=-bL / (1 + bL * Ev))
def evar(v): hv = sec.Hv(v); return float(np.sum(sec.n * v * hv) / np.sum(sec.n * v * v))
wL = (1 + bL * EL) / (1 + bL * Ev); res['lanczos']['E_var_check_site'] = site(evar(psi * wL)); res['lanczos']['frac_neg_w_born'] = float(p[wL < 0].sum())
Ej = {}
for c in (1.0, 1.3): Ej[c] = site(evar(psi * np.exp(c * fcap))); log('E_var of Jacobi target c', c, Ej[c])
res['jacobi_E_var_site'] = {str(c): Ej[c] for c in Ej}
fun = lambda x: evar(psi * (1 + x[0] * EL) / (1 + x[0] * Ev) * np.exp(x[1] * fcap))
nm = minimize(fun, [bL, 1.0], method='Nelder-Mead', options=dict(xatol=1e-4 * abs(bL), fatol=1e-9, maxfev=45, initial_simplex=[[bL, 0.0], [bL * 1.3, 0.6], [bL * 0.8, 1.2]]))
bP, cP = float(nm.x[0]), float(nm.x[1]); wP = (1 + bP * EL) / (1 + bP * Ev) * np.exp(cP * fcap)
res['joint'] = dict(E_var_lanczos_alone_site=res['lanczos']['E_var_check_site'], beta=bP, c=cP, E_var_site=site(nm.fun), nfev=int(nm.nfev), frac_neg_w_born=float(p[wP < 0].sum())); log('joint', res['joint'])
W = {'L': wL, 'J1': np.exp(1.0 * fcap), 'J13': np.exp(1.3 * fcap), 'P': wP}
res['w_born_mean'] = {k: float(np.sum(p * v)) for k, v in W.items()}; res['w_born_std'] = {k: float(np.sqrt(np.sum(p * (v - np.sum(p * v)) ** 2))) for k, v in W.items()}
# ---- model gradients for (4)
rho_models = {'a_lanczos': wL, 'b_c0.5': np.exp(0.5 * fcap), 'b_c1': np.exp(1.0 * fcap), 'b_c1.3': np.exp(1.3 * fcap)}
GM = {}; res['cos_function_space'] = {}
for k, rho in rho_models.items():
    GM[k] = T.g_model(amp, psi, rho) / psi
    res['cos_function_space'][k] = dict(cos_born=float(np.sum(p * GM[k] * G) / np.sqrt(np.sum(p * GM[k] ** 2) * G2)), norm_ratio=float(np.sqrt(np.sum(p * GM[k] ** 2) / G2)),
                                       cos_unweighted=float(GM[k] @ G / np.sqrt((GM[k] @ GM[k]) * (G @ G))))
    log('cos', k, res['cos_function_space'][k])
# pair-form identity check  sum_x p_x rho_x^2 sum_sf H psi_y/psi_x [h_y - h_x] = sum_z p_z h_z Gmodel_z   (h = E_L)
rho = rho_models['b_c1']; out = np.empty(sec.D); T._pairsum(amp.indptr, amp.idx, sec.J1h, sec.J2h, s, a / np.sqrt(np.sum(sec.n * a * a)), rho * rho, EL, out)
lhs = float(np.sum(sec.n * psi * psi * out)); rhs = float(np.sum(sec.n * psi * psi * EL * GM['b_c1']))
res['pair_form_identity'] = dict(lhs=lhs, rhs=rhs, rel=abs(lhs - rhs) / abs(rhs)); log('identity', res['pair_form_identity']); del out
# ---- importance sample: q = 0.5 p + 0.5 p G^2 / <G^2>
q = 0.5 * p + 0.5 * p * G * G / G2; q /= q.sum(); rng = np.random.default_rng(20261214 + (STATE == 'PA'))
ids = np.sort(rng.choice(sec.D, size=NS, p=q)); r = p[ids] / q[ids]
names = ['G', 'wL', 'wJ1', 'wJ13', 'wP'] + ['GM_' + k for k in rho_models]
Fm = np.stack([G[ids], wL[ids], W['J1'][ids], W['J13'][ids], wP[ids]] + [GM[k][ids] for k in rho_models], 1)
Fbar = np.array([0.0, res['w_born_mean']['L'], res['w_born_mean']['J1'], res['w_born_mean']['J13'], res['w_born_mean']['P']] + [float(np.sum(p * GM[k])) for k in rho_models])
np.savez(f'{OUT}/samples_{STATE}.npz', ids=ids, r=r, codes=np.asarray(R[ids]), F=Fm, Fbar=Fbar, names=np.array(names), n=n[ids])
res['sample'] = dict(N=NS, ess=float(r.sum() ** 2 / (r ** 2).sum()), r_max=float(r.max()), r_sum_over_N=float(r.sum() / NS), n_unique=int(len(np.unique(ids))))
res['core_h'] = (time.time() - T0) / 3600 * NT; json.dump(res, open(f'{RUNDIR}/tables_{STATE}.json', 'w'), indent=1, default=float); log('DONE', res['sample'])
