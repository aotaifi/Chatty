"""fs_neteval.py STATE OUTNET RUNDIR RIDGE MAXEV [known]: exact E_FN along the residual direction r (netdir rhat_<RIDGE>, unit S-norm, t in S-norm units) of the stored network A / P A
(fg_eval.py conventions: rpT4_sr2_17164867 parameters, 'simple' table, P A by the 8-op projection, FN solve tol 1e-6 warm-started from phi_STATE, E_var).
known: one point along the unprojected d_F (nat_rebuilt) at the previous best t (A 0.009109870903172113, P A 0.007488372416035086) to be compared with eval_results.json.
Line: t1 (first-order drop = half the FN error, capped 0.03), t2 (quadratic model), then bracket / parabola as fs_line.py, at most MAXEV points; results in RUNDIR/net_<STATE>_<RIDGE>[_known].json after every point."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'symK6')); sys.path.insert(0, os.path.join(HERE, '..', 'ampstep6'))
import symk6lib as S, amplib as AL
STATE, OUTNET, RUNDIR, RIDGE, MAXEV = sys.argv[1:6]; MAXEV = int(MAXEV); KNOWN = len(sys.argv) > 6 and sys.argv[6] == 'known'
NT = int(os.environ.get('NUMBA_NUM_THREADS', '1')); T0 = time.time(); DAT = '/scratch/a/A.Otaifi/symK_6x6_data'; OUT = '/scratch/a/A.Otaifi/fngrad_data'; FG = '/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/fngrad'
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:7.0f}s PROGRESS net', STATE, RIDGE, *a, flush=True)
meta = json.load(open(f'{DAT}/meta.json')); geo = S.Geo(meta['L'], 0.5); N = geo.N
n = np.load(f'{DAT}/n.npy'); R = np.load(f'{DAT}/R.npy', mmap_mode='r'); idx = np.load(f'{DAT}/idx.npy', mmap_mode='r')
sec = S.Sector(geo, R, n, np.load(f'{DAT}/indptr.npy'), idx, np.load(f'{DAT}/d0.npy'), meta['E0']); E0 = sec.E0; site = lambda E: (E - E0) / N
amp = AL.Amp(sec, tol=1e-6, log=log); pidx = np.load(f'{DAT}/pidx.npy', mmap_mode='r')
z = np.load('/project/theorie/a/A.Otaifi/Chatty/runs/rbmpp6/runs/rpT4_sr2_17164867/params_final.npz'); P0 = {k: z[k].copy() for k in ('f', 'bre', 'bim', 'Wre', 'Wim')}
psi0 = np.load(f'{OUT}/psi_{STATE}.npy'); phi0 = np.load(f'{OUT}/phi_{STATE}.npy'); er = json.load(open(f'{FG}/eval_results.json')); e0 = er[f'base_{STATE}']['E_FN_site']; ev0 = er[f'base_{STATE}']['E_var_site']
nd = np.load(f'{OUTNET}/netdir_{STATE}.npz'); u = nd[f'nat_rebuilt_{RIDGE}'] if KNOWN else nd[f'rhat_{RIDGE}']; nr = json.load(open(f'{RUNDIR}/netr_{STATE}.json'))[RIDGE]
slope0 = nr['slope_dF_per_unit_S_norm'] if KNOWN else nr['slope_r_per_unit_S_norm']
if slope0 > 0: u = -u; slope0 = -slope0   # descent along the residual direction (ridge in the S-metric projection can flip it)
def shifted(t):
    P = {k: v.copy() for k, v in P0.items()}
    P['f'] += t * u[:1296].reshape(36, 36); P['Wre'] += t * u[1296:1872].reshape(36, 16); P['Wim'] += t * u[1872:2448].reshape(36, 16); P['bre'] += t * u[2448:2464]; P['bim'] += t * u[2464:2480]
    return P
def table(P):
    l = np.empty(sec.D, np.complex128); CH = 1 << 22
    for lo in range(0, sec.D, CH):
        hi = min(sec.D, lo + CH); l[lo:hi] = S.log_psi(geo, np.asarray(R[lo:hi]), P, 'simple')
        if (lo // CH) % 8 == 0: log(f'  table {hi}/{sec.D}')
    psi = np.exp(l - l.real.max()).real.copy(); del l
    if STATE == 'PA': psi = S.project(np.asarray(pidx), S.CHARS['A1'], psi)
    return amp.normed(psi)
if os.environ.get('FS_DRY'):
    l0 = S.log_psi(geo, np.asarray(R[:20000]), shifted(0.0), 'simple'); l1 = S.log_psi(geo, np.asarray(R[:20000]), shifted(0.001), 'simple'); psi_r = np.exp(l0 - l0.real.max()).real
    print('DRY: |u|_inf', np.abs(u).max(), 'slope0', slope0, 'e0', e0, 'ev0', ev0, 'max |dlnpsi|', np.abs(l1 - l0).max(), 'table0 vs stored psi0 ratio sd', float(np.std(psi_r[:2000] / psi0[:2000] if STATE == 'A' else 0)), flush=True); sys.exit(0)
s0 = amp.signs(psi0); pw = sec.n * psi0 ** 2
tag = '_known' if KNOWN else ''; rp = f'{RUNDIR}/net_{STATE}_{RIDGE}{tag}.json'
res = json.load(open(rp)) if os.path.exists(rp) else dict(state=STATE, ridge=RIDGE, e0_site=e0, E_var0_site=ev0, slope_first_order_per_unit_S_norm=slope0, points=[]); pts = {round(p['t'], 15): p for p in res['points']}
def ev(t):
    k = round(t, 15)
    if k in pts: return pts[k]['E_FN_site']
    t1 = time.time(); psi = table(shifted(t)); E, phi, info = amp.solve(psi, x0phi=phi0); Ev, _ = amp.evar_EL(psi)
    p = dict(t=t, E_FN_site=site(E), E_var_site=site(Ev), sign_flip_born_weight=float(np.sum(pw * (amp.signs(psi) != s0)) / pw.sum()), overlap=float(np.sum(sec.n * psi * psi0)), matvecs=info['matvecs'], sec=time.time() - t1, core_h=(time.time() - T0) / 3600 * NT)
    pts[k] = p; res['points'].append(p); res['core_h_used'] = p['core_h']; json.dump(res, open(rp, 'w'), indent=1, default=float); log('POINT', p); return p['E_FN_site']
def parab(tt, ee):
    c = np.polyfit(tt, ee, 2); return (-c[1] / (2 * c[0]), float(np.polyval(c, -c[1] / (2 * c[0])))) if c[0] > 0 else (None, None)
if KNOWN:
    tk = {'A': 0.009109870903172113, 'PA': 0.007488372416035086}[STATE]; lab = {'A': 'line2', 'PA': 'line1'}[STATE]
    old = [p for p in er['points'] if p['state'] == STATE and p['label'] == lab][0]; Eo = ev(tk)
    res['known_case'] = dict(t=tk, E_FN_new=Eo, E_FN_previous=old['E_FN_site'], diff_site=Eo - old['E_FN_site'], E_var_new=pts[round(tk, 15)]['E_var_site'], E_var_previous=old['E_var_site'], gain_fraction=(e0 - Eo) / e0,
                            sign_flip_new=pts[round(tk, 15)]['sign_flip_born_weight'], sign_flip_previous=old['sign_flip_born_weight'])
    json.dump(res, open(rp, 'w'), indent=1, default=float); log('KNOWN CASE', res['known_case']); sys.exit(0)
BUDGET = float(os.environ.get('BUDGET_CH', '1e9')); CURV = {'A': 5.989, 'PA': 5.827}[STATE]   # curvature of E_FN along the unit d_F direction (fg_eval line_model)
t1 = min(0.03, abs(slope0) / CURV)
if not pts: ev(t1)
for it in range(MAXEV + 3):
    if len(pts) >= 1 and res.get('core_h_used', 0) + max(q['sec'] for q in pts.values()) * NT / 3600 > BUDGET: log('budget stop'); break
    T = sorted(pts); E = {t: pts[t]['E_FN_site'] for t in T}; tb = min(T, key=lambda t: E[t])
    if len(T) >= MAXEV: break
    if len(T) == 1:
        c = 2 * (E[T[0]] - e0 - slope0 * T[0]) / T[0] ** 2; t = (-slope0 / c) if c > 0 else 3 * T[0]; t = min(max(t, 0.25 * T[0]), 6 * T[0])
        if abs(t - T[0]) < 0.15 * T[0]: t = 0.6 * T[0]
        ev(t); continue
    lo = [t for t in T if t < tb]; hi = [t for t in T if t > tb]
    if E[tb] >= e0: ev(0.5 * min(T)); continue
    if not hi: ev(1.6 * tb); continue
    if not lo or lo[-1] < 0.4 * tb: ev(0.6 * tb); continue
    if hi[0] > 2.5 * tb: ev(1.6 * tb); continue
    tf, ef = parab([lo[-1], tb, hi[0]], [E[lo[-1]], E[tb], E[hi[0]]])
    if tf is None or not (lo[-1] < tf < hi[0]): tf = 0.5 * (tb + (hi[0] if E[hi[0]] < E[lo[-1]] else lo[-1]))
    if min(abs(tf - t) / t for t in T) < 0.03: break
    ev(tf); break
T = sorted(pts); E = {t: pts[t]['E_FN_site'] for t in T}; tb = min(T, key=lambda t: E[t]); lo = [t for t in T if t < tb]; hi = [t for t in T if t > tb]
summ = dict(t_best=tb, E_FN_best_site=E[tb], gain_site=e0 - E[tb], gain_fraction_of_FN_error=(e0 - E[tb]) / e0, E_var_at_best_site=pts[tb]['E_var_site'], E_var_start_site=ev0, sign_flip_born_weight_at_best=pts[tb]['sign_flip_born_weight'], n_points=len(T), bracketed=bool(lo and hi and E[tb] < e0))
if lo and hi:
    tf, ef = parab([lo[-1], tb, hi[0]], [E[lo[-1]], E[tb], E[hi[0]]]); summ.update(t_parabola=tf, E_parabola_site=ef, gain_fraction_parabola=None if ef is None else (e0 - ef) / e0)
res['summary'] = summ; res['done'] = True; json.dump(res, open(rp, 'w'), indent=1, default=float); log('SUMMARY', summ)
