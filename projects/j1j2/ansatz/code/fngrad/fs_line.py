"""fs_line.py DAT OUT RUNDIR RIDGE MAXEV: exact line search of E_FN along d = -(S + RIDGE mu)^-1 g from the base point (theta + t d, t = 1 the full natural step).
Points: t1 (first-order drop = half the FN error), t2 (quadratic model), bracket points (x0.6 / x1.6 of the best), then the parabola minimum through the bracket as a confirming evaluation.
Every point: psi table (translation-projected, point-group sum via pidx), FN solve warm-started from the base phi (tol 1e-7), E_var, sign-flip Born weight vs the base, overlap.
Results appended to RUNDIR/line_<RIDGE>.json after every point; a rerun resumes (skips finished t)."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fs_lib as F, symk6lib as S
DAT, OUT, RUNDIR, RIDGE, MAXEV = sys.argv[1:6]; MAXEV = int(MAXEV); NT = int(os.environ.get('NUMBA_NUM_THREADS', '1')); T0 = time.time(); SIGN = float(os.environ.get('FS_SIGN', '1'))
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:7.0f}s PROGRESS line', RIDGE, *a, flush=True)
meta = json.load(open(f'{DAT}/meta.json')); geo = S.Geo(meta['L'], 0.5); N = geo.N
n = np.load(f'{DAT}/n.npy'); R = np.load(f'{DAT}/R.npy', mmap_mode='r'); idx = np.load(f'{DAT}/idx.npy', mmap_mode='r'); pidx = np.load(f'{DAT}/pidx.npy')
sec = S.Sector(geo, R, n, np.load(f'{DAT}/indptr.npy'), idx, np.load(f'{DAT}/d0.npy'), meta['E0'])
b = json.load(open(f'{RUNDIR}/base.json')); sj = json.load(open(os.environ.get('FS_SOLVE', f'{RUNDIR}/solve.json'))); z = np.load(f'{OUT}/base.npz'); f0 = np.load(f'{OUT}/f_base.npy')
TAG = os.environ.get('FS_TAG', '')
d = SIGN * np.load(os.environ.get('FS_DIRS', f'{OUT}/dirs.npz'))['d_' + RIDGE].reshape(N, N); Gam = sj['ridge'][RIDGE]['Gamma']
ctx = F.Ctx(geo, sec, pidx, tol=1e-7, log=log, scale=b['scale']); psi0 = z['psi']; s0sign = np.where(psi0 >= 0, 1, -1); pw = sec.n * psi0 ** 2
e0 = b['E_FN_site']; slope0 = -Gam / N; rp = f'{RUNDIR}/line_{RIDGE}{os.environ.get("FS_TAG", "")}.json'; EXTRA = [float(x) for x in os.environ.get('FS_EXTRA', '').split(',') if x]
res = json.load(open(rp)) if os.path.exists(rp) else dict(ridge=RIDGE, Gamma=Gam, slope_per_site_at_0=slope0, e0_site=e0, points=[])
pts = {round(p['t'], 15): p for p in res['points']}
def ev(t):
    k = round(t, 15)
    if k in pts: return pts[k]['E_FN_site']
    t1 = time.time(); raw = ctx.psi_raw(f0 + t * d); st = ctx.state(f0 + t * d, x0phi=z['phi'], psi_raw=raw); psi = st['psi']
    flip = float(np.sum(pw * (np.where(psi >= 0, 1, -1) != s0sign)) / pw.sum()); ov = float(np.sum(sec.n * psi * psi0))
    p = dict(t=t, E_FN_site=ctx.site(st['E_FN']), E_var_site=ctx.site(st['E_var']), sign_flip_born_weight=flip, overlap=ov, matvecs=st['info']['matvecs'], res=st['info']['res'], sec=time.time() - t1, core_h=(time.time() - T0) / 3600 * NT)
    pts[k] = p; res['points'].append(p); res['core_h_used'] = p['core_h']; json.dump(res, open(rp, 'w'), indent=1, default=float); log('POINT', p); return p['E_FN_site']
def parab(tt, ee):
    c = np.polyfit(tt, ee, 2); return (-c[1] / (2 * c[0]), float(np.polyval(c, -c[1] / (2 * c[0])))) if c[0] > 0 else (None, None)
KN = os.environ.get('FS_KNOWN')
if KN:
    kj = json.load(open(KN)); tk = kj['summary']['t_best']; Ek = kj['summary']['E_FN_best_site']; Ev = kj['summary']['E_var_at_best_site']; Eo = ev(tk)
    res['known_case'] = dict(t=tk, E_FN_new=Eo, E_FN_previous=Ek, diff_site=Eo - Ek, E_var_new=pts[round(tk, 15)]['E_var_site'], E_var_previous=Ev, gain_fraction=(e0 - Eo) / e0)
    json.dump(res, open(rp, 'w'), indent=1, default=float); log('KNOWN CASE', res['known_case']); sys.exit(0)
t1 = float(os.environ['FS_T1']) if os.environ.get('FS_T1') else 0.5 * e0 / (-slope0)   # r-line: same S-metric curvature as d_F, so t* ~ the previous best t
if not pts: ev(t1)
for te in EXTRA: ev(te)
BUDGET = float(os.environ.get('BUDGET_CH', '1e9'))
for it in range(MAXEV + 4):
    if len(pts) >= 1 and res.get('core_h_used', 0) + max(q['sec'] for q in pts.values()) * NT / 3600 > BUDGET: log('budget stop'); break
    T = sorted(pts); E = {t: pts[t]['E_FN_site'] for t in T}; tb = min(T, key=lambda t: E[t])
    if len(T) >= MAXEV: break
    if len(T) == 1:
        c = 2 * (E[T[0]] - e0 - slope0 * T[0]) / T[0] ** 2; t = (-slope0 / c) if c > 0 else 3 * T[0]; t = min(max(t, 0.25 * T[0]), 6 * T[0])
        if abs(t - T[0]) < 0.15 * T[0]: t = 0.6 * T[0]
        ev(t); continue
    lo = [t for t in T if t < tb]; hi = [t for t in T if t > tb]
    if not hi: ev(1.6 * tb); continue
    if (not lo or lo[-1] < 0.4 * tb) and E[tb] < e0: ev(0.6 * tb) if tb * 0.6 not in pts else None; continue
    if E[tb] >= e0: ev(0.5 * tb); continue
    if hi[0] > 2.5 * tb: ev(1.6 * tb); continue
    tf, ef = parab([lo[-1], tb, hi[0]], [E[lo[-1]], E[tb], E[hi[0]]])
    if tf is None or not (lo[-1] < tf < hi[0]): tf = 0.5 * (tb + (hi[0] if E[hi[0]] < E[lo[-1]] else lo[-1]))
    if min(abs(tf - t) / t for t in T) < 0.03: break
    ev(tf); break
T = sorted(pts); E = {t: pts[t]['E_FN_site'] for t in T}; tb = min(T, key=lambda t: E[t]); lo = [t for t in T if t < tb]; hi = [t for t in T if t > tb]
summ = dict(t_best=tb, E_FN_best_site=E[tb], gain_site=e0 - E[tb], gain_fraction_of_FN_error=(e0 - E[tb]) / e0, E_var_at_best_site=pts[tb]['E_var_site'], sign_flip_born_weight_at_best=pts[tb]['sign_flip_born_weight'],
            overlap_at_best=pts[tb]['overlap'], n_points=len(T), first_order_prediction_per_t=slope0, bracketed=bool(lo and hi and E[tb] < e0))
if lo and hi:
    tf, ef = parab([lo[-1], tb, hi[0]], [E[lo[-1]], E[tb], E[hi[0]]]); summ.update(t_parabola=tf, E_parabola_site=ef, gain_fraction_parabola=None if ef is None else (e0 - ef) / e0)
res['summary'] = summ; res['done'] = True; json.dump(res, open(rp, 'w'), indent=1, default=float); log('SUMMARY', summ)
