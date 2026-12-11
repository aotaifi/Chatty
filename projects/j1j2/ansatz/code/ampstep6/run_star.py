"""run_star.py STATE DAT RUNDIR  (STATE A or PA): item 61 numbers for the guide's sign s.
 (1) E*(s) = min_{b>=0} <sb|H|sb>/<b|b> by the active set (amplib.Amp.star), vs (ii) the fixed-node iteration psi <- s|phi| (arm1 of amp_STATE.json, plus Aitken)
 (2) eps, h_W and the bound E*(s) - E0 <= eps (h_W - E0)/(1 - eps)     (3) number / exact weight of configurations where b* < 1e-8 max
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'symK6'))
import symk6lib as S, amplib as AL
STATE, DAT, RUNDIR = sys.argv[1:4]; NT = int(os.environ.get('NUMBA_NUM_THREADS', '1')); T0 = time.time()
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:7.0f}s PROGRESS star', STATE, *a, flush=True)
meta = json.load(open(f'{DAT}/meta.json')); geo = S.Geo(meta['L'], 0.5)
n = np.load(f'{DAT}/n.npy'); R = np.load(f'{DAT}/R.npy', mmap_mode='r'); gs = np.load(f'{DAT}/gs.npy')
indptr = np.load(f'{DAT}/indptr.npy'); d0 = np.load(f'{DAT}/d0.npy'); idx = np.load(f'{DAT}/idx.npy', mmap_mode='r')
sec = S.Sector(geo, R, n, indptr, idx, d0, meta['E0']); N = geo.N; E0 = sec.E0; site = lambda E: (E - E0) / N
amp = AL.Amp(sec, tol=1e-5, log=log)
l = np.load(f'{DAT}/logpsi_A.npy'); psi = np.exp(l - l.real.max()).real.copy(); del l
if STATE == 'PA':
    pidx = np.load(f'{DAT}/pidx.npy', mmap_mode='r'); psi = S.project(np.asarray(pidx), S.CHARS['A1'], psi); del pidx
psi = amp.normed(psi); s = amp.signs(psi)
prev = json.load(open(f'{RUNDIR}/amp_{STATE}.json')); E_FN0 = prev['start']['E_FN_site']
out, bstar = amp.star(s, gs, maxouter=15, tol=1e-6, gtol=1e-9, verbose=log)
E1 = out['E_star_site']
out.update(state=STATE, E_FN_guide_site=E_FN0, E_star_site_above_exact=E1, E_star_share_of_E_FN_guide=E1 / E_FN0, amplitude_part_share=1 - E1 / E_FN0,
           eps_h_W_bound_site=out['bound_site'], bound_ratio_Estar_over_bound=(E1 * N) / out['bound_total'] if out['bound_total'] else None, threads=NT, core_h=(time.time() - T0) / 3600 * NT)
# (ii) arm1 end point and Aitken on its last three solves
pe = [p['E_FN_site'] for p in prev['arms']['arm1_fixed_node_iteration']['path']]
a, b, c = pe[-3:]; ait = c - (c - b) ** 2 / (c - 2 * b + a) if (c - 2 * b + a) != 0 else float('nan')
out['arm1_end_site'] = pe[-1]; out['arm1_steps'] = len(pe) - 1; out['arm1_aitken_site'] = ait; out['arm1_last_ratio'] = (c - b) / (b - a)
out['arm1_end_minus_Estar_site'] = pe[-1] - E1
log('RESULT', {k: v for k, v in out.items() if k != 'history'})
if not out['bound_holds']: log('!!!!!! BOUND VIOLATED: E*(s) - E0 > eps (h_W - E0)/(1 - eps): code or item 61d is wrong')
json.dump(out, open(f'{RUNDIR}/star_{STATE}.json', 'w'), indent=1, default=float); log('DONE')
