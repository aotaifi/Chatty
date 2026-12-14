"""fg_eval.py DAT OUT RUNDIR: exact evaluation of E_FN (and E_var) at theta + t u for the in-class directions of fg_solve.py, for A and PA, on the full 6x6 table.
Each point: psi(theta') on all 126M representatives (S.log_psi, simple projection; P psi by the 8-op projection for PA), FN solve (tol 1e-6, warm start from the base phi), E_var.
Order (priority): line1 of A and PA, joint design P, J1.3, J1 of A and PA, second line points, then L.  Budget guard BUDGET_CH core-hours.
Results appended to RUNDIR/eval_results.json after every point."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fgtab as T, symk6lib as S, amplib as AL
DAT, OUT, RUNDIR = sys.argv[1:4]; NT = int(os.environ.get('NUMBA_NUM_THREADS', '1')); BUDGET = float(os.environ.get('BUDGET_CH', '330')); T0 = time.time()
TD = float(os.environ.get('T_DESIGN', '0.004'))
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:7.0f}s PROGRESS eval', *a, flush=True)
def ch(): return (time.time() - T0) / 3600 * NT
meta = json.load(open(f'{DAT}/meta.json')); geo = S.Geo(meta['L'], 0.5)
n = np.load(f'{DAT}/n.npy'); R = np.load(f'{DAT}/R.npy', mmap_mode='r'); idx = np.load(f'{DAT}/idx.npy', mmap_mode='r'); gs = np.load(f'{DAT}/gs.npy')
sec = S.Sector(geo, R, n, np.load(f'{DAT}/indptr.npy'), idx, np.load(f'{DAT}/d0.npy'), meta['E0']); N = geo.N; E0 = sec.E0; site = lambda E: (E - E0) / N
amp = AL.Amp(sec, tol=1e-6, log=log); pidx = np.load(f'{DAT}/pidx.npy', mmap_mode='r')
z = np.load('/project/theorie/a/A.Otaifi/Chatty/runs/rbmpp6/runs/rpT4_sr2_17164867/params_final.npz'); P0 = {k: z[k].copy() for k in ('f', 'bre', 'bim', 'Wre', 'Wim')}
def shifted(u, t):
    P = {k: v.copy() for k, v in P0.items()}
    P['f'] += t * u[:1296].reshape(36, 36); P['Wre'] += t * u[1296:1872].reshape(36, 16); P['Wim'] += t * u[1872:2448].reshape(36, 16); P['bre'] += t * u[2448:2464]; P['bim'] += t * u[2464:2480]
    return P
def table(P, state):
    l = np.empty(sec.D, np.complex128)
    CH = 1 << 22
    for lo in range(0, sec.D, CH):
        hi = min(sec.D, lo + CH); l[lo:hi] = S.log_psi(geo, np.asarray(R[lo:hi]), P, 'simple')
        if (lo // CH) % 8 == 0: log(f'  table {hi}/{sec.D}')
    psi = np.exp(l - l.real.max()).real.copy(); del l
    if state == 'PA': psi = S.project(np.asarray(pidx), S.CHARS['A1'], psi)
    return amp.normed(psi)
state_data = {}
for st in ('A', 'PA'):
    sj = json.load(open(f'{RUNDIR}/solve_{st}.json')); tj = json.load(open(f'{RUNDIR}/tables_{st}.json'))
    state_data[st] = dict(solve=sj, tab=tj, dirs=np.load(f'{OUT}/dirs_{st}.npz'), psi0=np.load(f'{OUT}/psi_{st}.npy'), phi0=np.load(f'{OUT}/phi_{st}.npy'))
res = dict(points=[], done=False, threads=NT, t_design=TD); rp = f'{RUNDIR}/eval_results.json'
def dump(): res['core_h_used'] = ch(); json.dump(res, open(rp, 'w'), indent=1, default=float)
base = {}
def eval_point(st, label, dname, t):
    d = state_data[st]; u = d['dirs'][dname]; t1 = time.time()
    psi = table(shifted(u, t), st) if t != 0 else d['psi0']
    s0 = amp.signs(d['psi0']); sflip = float(np.sum(sec.n * d['psi0'] ** 2 * (amp.signs(psi) != s0)) / np.sum(sec.n * d['psi0'] ** 2)); nflip = int(np.sum(amp.signs(psi) != s0))
    E, phi, info = amp.solve(psi, x0phi=d['phi0']); Ev, _ = amp.evar_EL(psi)
    ov = float(np.sum(sec.n * psi * d['psi0']) / np.sqrt(np.sum(sec.n * psi ** 2) * np.sum(sec.n * d['psi0'] ** 2)))
    return dict(state=st, label=label, dir=dname, t=t, E_FN_site=site(E), E_var_site=site(Ev), sign_flip_born_weight=sflip, n_sign_flips=nflip, overlap=ov, matvecs=info['matvecs'], sec=time.time() - t1, core_h=ch(), phi=phi)
for st in ('A', 'PA'):                 # base values at the same solver tolerance
    d = state_data[st]; E, phi, info = amp.solve(d['psi0'], x0phi=d['phi0']); Ev, _ = amp.evar_EL(d['psi0']); base[st] = dict(E_FN_site=site(E), E_var_site=site(Ev), start_record_E_FN_site=d['tab']['E_FN_site'], tol_diff=site(E) - d['tab']['E_FN_site'])
    log('base', st, base[st]); res['base_' + st] = base[st]
dump()
TLINE = {st: float(min(0.03, 0.5 * (state_data[st]['tab']['E_FN_site'] * N) / abs(state_data[st]['solve']['dir_slopes_per_unit_Snorm']['nat']))) for st in ('A', 'PA')}   # first-order drop = 50% of the FN error
res['t_line_first'] = TLINE; log('t_line', TLINE)
plan = [('A', 'line1', 'nat', TLINE['A']), ('PA', 'line1', 'nat', TLINE['PA']), ('A', 'design_P', 'P', TD), ('PA', 'design_P', 'P', TD), ('A', 'design_J13', 'J13', TD), ('PA', 'design_J13', 'J13', TD),
        ('A', 'line2', 'nat', None), ('PA', 'line2', 'nat', None), ('A', 'design_J1', 'J1', TD), ('PA', 'design_J1', 'J1', TD), ('A', 'design_L', 'L', TD), ('PA', 'design_L', 'L', TD)]
est = None; done = {}
for st, label, dname, t in plan:
    if est is not None and ch() + est > BUDGET: res.setdefault('skipped', []).append(f'{st}/{label}'); log('budget: skip', st, label); continue
    if label == 'line2':
        l1 = done.get((st, 'line1'))
        if l1 is None: continue
        s = state_data[st]['solve']['dir_slopes_per_unit_Snorm']['nat']; E0b = base[st]['E_FN_site'] * N + E0; E1 = l1['E_FN_site'] * N + E0
        c = 2 * (E1 - E0b - s * l1['t']) / l1['t'] ** 2
        if c <= 0: t = 3 * l1['t']
        else: t = float(min(max(-s / c, 0.25 * l1['t']), 6 * l1['t']))
        if abs(t - l1['t']) < 0.15 * l1['t']: log('line2 skipped: optimum within 15% of line1'); continue
        res.setdefault('line_model', {})[st] = dict(slope=s, curvature=c, t_pred=t)
    t0c = ch(); pt = eval_point(st, label, dname, t); phi = pt.pop('phi'); done[(st, label)] = pt
    est = max(est or 0, ch() - t0c); log('POINT', {k: v for k, v in pt.items()}); res['points'].append(pt); dump(); del phi
res['done'] = True; dump(); log('DONE')
