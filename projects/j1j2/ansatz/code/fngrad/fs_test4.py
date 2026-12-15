"""fs_test4.py: 4x4 controls for the FN-slope-in-form code (same library as 6x6).  The 4x4 sector table is built in /dev/shm (L=4 test table, 12870 reps).
 T0: kernel vs finite differences of the table;  T1: g (moment pass) vs brute-force A_k average <A_k>_{phi^2} (the brief's definition);
 K1: known case (deform the in-form FN optimum by t*u, line step must point back; broken sign must fail);  K2: at the FN line minimum of a one-parameter family g.u vanishes."""
import os, sys, json, time, tempfile
import numpy as np
from scipy.optimize import minimize_scalar
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fs_lib as F, symk6lib as S, run6
out = {}; T0 = time.time(); log = lambda *a: None
d = tempfile.mkdtemp(dir='/dev/shm'); run6.build(4, d + '/dat'); geo, sec, pidx, gs = run6.load(4, d + '/dat'); N = 16
ctx = F.Ctx(geo, sec, pidx, tol=1e-11, log=log); rng = np.random.default_rng(7)
f0 = 0.35 * rng.standard_normal((N, N)); u = rng.standard_normal(N * N); u /= np.linalg.norm(u)
st0 = ctx.state(f0); print('E_FN-E0 site', ctx.site(st0['E_FN']), 'E_var', ctx.site(st0['E_var']))
# T0 kernel vs finite differences (directional)
e = 1e-6; pp = ctx.psi_raw(f0 + e * u.reshape(N, N)); pm = ctx.psi_raw(f0 - e * u.reshape(N, N)); fd = (pp - pm) / (2 * e)
_, Dp = F.dpsi_chunk(geo, np.ascontiguousarray(sec.R), f0, ctx.scale); an = Dp @ u
out['T0_kernel_vs_FD_maxrel'] = float(np.abs(fd - an).max() / np.abs(an).max()); print('T0', out['T0_kernel_vs_FD_maxrel'])
# T1 g(moments) vs brute-force <A_k>_{phi^2}
m0 = ctx.moments(f0, st0); psi = st0['psi']; amp = ctx.amp
_, Dp = F.dpsi_chunk(geo, np.ascontiguousarray(sec.R), f0, ctx.scale); O = Dp / st0['sqrt_nrm'] / psi[:, None]
Ak = np.empty((sec.D, N * N)); s = amp.signs(psi); a = np.maximum(np.abs(psi), 1e-15)
F._Ak_brute(amp.indptr, amp.idx, sec.J1h, sec.J2h, s, a, np.ascontiguousarray(O), Ak)
gA = (sec.n * st0['phi'] ** 2) @ Ak
gm = m0.g
out['T1_g_moments_vs_brute_A_k'] = float(np.linalg.norm(gA - gm) / np.linalg.norm(gm)); out['T1_broken_flip_bracket'] = float(np.linalg.norm(-gA - gm) / np.linalg.norm(gm))
out['T1_psi2_mean_of_A'] = float(np.abs((sec.n * psi ** 2) @ Ak).max() / np.abs(gm).max())
print('T1', out['T1_g_moments_vs_brute_A_k'], 'broken', out['T1_broken_flip_bracket'], 'psi2 mean', out['T1_psi2_mean_of_A'])
# T2 orbit-representative pass equals the all-reps pass
ids, osz = F.orbit_info(pidx); ctx.rate_guard = None; mo = F.moments_orb(ctx, f0, st0, ctx.gtrue(st0), ids, osz)
out['T2_orbit_reps'] = len(ids); out['T2_orbit_vs_all_reps_max_rel'] = max(float(np.max(np.abs(np.atleast_1d(getattr(mo, k) - getattr(m0, k)))) / (np.max(np.abs(np.atleast_1d(getattr(m0, k)))) + 1e-300)) for k in ('OO', 'O', 'g', 'G2', 'nrm', 'OJs', 'OJp', 'Js', 'Jp', 'JsJs', 'JpJp', 'JsJp', 'GJs', 'GJp'))
out['T2_wtot'] = mo.wtot; print('T2', out['T2_orbit_reps'], out['T2_orbit_vs_all_reps_max_rel'], mo.wtot)
# helpers
def Efn(f, x0=None): return ctx.state(f, x0phi=x0)
def direction(f, st, eps, sign=1.0):
    m = ctx.moments(f, st, sign=sign); nr = m.nrm; O_, S_ = F.centred(m); gg = m.g / nr
    dd, mu, ev = F.ridge_solve(S_, gg, eps); return -dd, gg, S_
def line_min(f, dvec, st, tmax_scale=None):
    E0 = st['E_FN']; fun = lambda t: Efn(f + t * dvec.reshape(N, N), st['phi'])['E_FN']
    # bracket along t>0 only
    ts = [1e-3 * 2 ** k for k in range(0, 26)]; Es = [E0]; tb = [0.0]
    for t in ts:
        Et = fun(t); tb.append(t); Es.append(Et)
        if len(Es) > 3 and Es[-1] > Es[-2] and Es[-2] <= Es[-3]: break
    i = int(np.argmin(Es))
    if i == 0: return 0.0, E0
    lo = tb[i - 1]; hi = tb[min(i + 1, len(tb) - 1)]
    r = minimize_scalar(fun, bounds=(lo, hi), method='bounded', options=dict(xatol=1e-12 * max(hi, 1e-9)))
    return (float(r.x), float(r.fun)) if r.fun < E0 else (0.0, E0)
# optimise f to the in-form FN optimum (exact natural-gradient line steps)
f = f0.copy(); st = st0; hist = []
for it in range(400):
    dvec, gg, S_ = direction(f, st, 1e-6)
    t, E = line_min(f, dvec, st)
    gam = float(gg @ (-dvec)); hist.append((it, ctx.site(st['E_FN']), gam))
    if t == 0.0 or st['E_FN'] - E < 1e-14: break
    f = f + t * dvec.reshape(N, N); st = Efn(f, st['phi'])
print('optimised in', it, 'its, E_FN site', ctx.site(st['E_FN']), 'Gamma', gam); out['opt'] = dict(iters=it, E_FN_site=ctx.site(st['E_FN']), start_site=ctx.site(st0['E_FN']), Gamma_last=gam)
fstar = f.copy(); Estar = st['E_FN']
# K1
mS = ctx.moments(fstar, st); _, S_star = F.centred(mS); evs, Vs = np.linalg.eigh(S_star); kk = evs > 1e-3 * evs[-1]
uu = Vs[:, kk] @ rng.standard_normal(int(kk.sum())); uu /= np.linalg.norm(uu); out['K1_u_n_directions_in_range'] = int(kk.sum())
gstar = mS.g / mS.nrm; out['K1_Gamma_at_fstar'] = float(gstar @ F.ridge_solve(S_star, gstar, 1e-5)[0])
fun = lambda t: Efn(fstar + t * uu.reshape(N, N), st['phi'])['E_FN'] - Estar - 1.6e-5
from scipy.optimize import brentq
tk = brentq(fun, 0.0, 5.0) if fun(5.0) > 0 else float('nan')
fd_ = fstar + tk * uu.reshape(N, N); std = Efn(fd_, st['phi']); out['K1'] = dict(t=float(tk), dE_FN_site=(std['E_FN'] - Estar) / N)
for lab, eps in (('ridge1e-5', 1e-5), ('ridge1e-8', 1e-8)):
    dvec, gg, S_ = direction(fd_, std, eps); cosE = float(-dvec @ uu / np.linalg.norm(dvec)) if False else float(dvec @ (-uu) / np.linalg.norm(dvec))
    cosS = float((dvec @ S_ @ (-uu)) / np.sqrt((dvec @ S_ @ dvec) * (uu @ S_ @ uu)))
    t, E = line_min(fd_, dvec, std); rec = (std['E_FN'] - E) / (std['E_FN'] - Estar)
    # broken: sign of the A_k bracket flipped
    dvb, _, _ = direction(fd_, std, eps, sign=-1.0); tb_, Eb = line_min(fd_, dvb, std); recb = (std['E_FN'] - Eb) / (std['E_FN'] - Estar)
    cosb = float(dvb @ (-uu) / np.linalg.norm(dvb))
    out['K1'][lab] = dict(cos_euclid_d_minus_u=cosE, cos_S_d_minus_u=cosS, t_line=t, recovered_fraction=float(rec), broken=dict(cos_euclid=cosb, t_line=tb_, recovered_fraction=float(recb)))
    print('K1', lab, out['K1'][lab])
# K2: random families from the random start f0 (non-stationary); the FN energy has sign-change kinks (item 76a): record per seed whether the line minimum is smooth
res = []
for seed in range(40):
    r_ = np.random.default_rng(100 + seed); uk = r_.standard_normal(N * N); uk /= np.linalg.norm(uk)
    fam = lambda t, uk=uk: f0 + t * uk.reshape(N, N); Ef = lambda t, fam=fam: Efn(fam(t))['E_FN']
    def gu(t, fam=fam, uk=uk):
        s_ = Efn(fam(t)); m = ctx.moments(fam(t), s_); return float(m.g @ uk) / 1.0
    rr = minimize_scalar(Ef, bounds=(0.0, 1.0), method='bounded', options=dict(xatol=1e-13)); ts = float(rr.x)
    g0 = gu(0.0)
    if g0 >= 0 or ts < 1e-3 or ts > 0.999: continue
    gl = gu(ts - 1e-4 * max(ts, 1e-2)); gr = gu(ts + 1e-4 * max(ts, 1e-2)); gst = gu(ts)
    res.append(dict(seed=seed, t_star=ts, g_dot_u_at_0=g0, g_dot_u_at_tstar=gst, ratio=abs(gst) / abs(g0), slope_left=gl, slope_right=gr, kink_jump=abs(gr - gl) / abs(g0)))
out['K2_all'] = res; sm = [x for x in res if x['kink_jump'] < 1e-3]
out['K2_smooth_cases'] = sm; out['K2_n_cases'] = len(res); out['K2_n_smooth'] = len(sm)
print('K2', len(res), 'cases', len(sm), 'smooth'); [print(x) for x in res]
json.dump(out, open(os.environ.get('OUT4', HERE + '/fs_test4_result.json'), 'w'), indent=1); print(json.dumps(out, indent=1)); print('time', time.time() - T0)
