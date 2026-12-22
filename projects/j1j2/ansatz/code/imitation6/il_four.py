"""il_four.py RUNDIR: the FULL imitation-loop design at exact 4x4 on a fully point-group-projected pair product (16x16 f, 256 params; the 4x4 translations x flip sector, 441 reps, 107 point-group orbits).
Starts: s1 = variational optimum (exact natural-gradient descent on E_var with exact line search), s2 = a partially trained iterate of the same descent from the random start (seed 7, 0.35 N(0,1)) when its E_var gap first falls below GAPFAC x the gap of s1.
Known cases: KNOWN1 perfect storing 5 rounds, KNOWN2 finite difference of the refit overlap vs c = Cov(O, phi/psi), BROKEN = ARM F round 1 with phi/psi permuted among reps of one |psi|^2 decile.
Arms H (target sqrt(psi phi)), F (target phi): refit by maximum overlap to convergence (Gauss-Newton with ridge schedule and backtracking) each round, 40 rounds recorded, rest = first round with |dE_FN| < 0.1% of the start's FN error.
ARM G: iterated exact line steps of E_FN along -(S+1e-5 mu)^-1 g (g = Hellmann-Feynman true gradient) from s1, until a step gains < 0.1% of the start's FN error (and continued to 200 steps, recorded separately)."""
import os, sys, json, time, tempfile
import numpy as np
from scipy.optimize import minimize_scalar
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ilib as I, fs_lib as F, symk6lib as S, run6
RUN = sys.argv[1]; TASK = os.environ.get('TASK', 'starts'); os.makedirs(RUN, exist_ok=True); T0 = time.time(); GAPFAC = float(os.environ.get('GAPFAC', '1.6')); NR = int(os.environ.get('NROUNDS', '40')); RIDGE_G = 1e-5
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:7.0f}s PROGRESS four', *a, flush=True)
d = tempfile.mkdtemp(dir='/dev/shm'); run6.build(4, d + '/dat'); geo, sec, pidx, gs = run6.load(4, d + '/dat'); N = 16
ctx = F.Ctx(geo, sec, pidx, tol=1e-11, log=lambda *a: None); site = ctx.site; amp = ctx.amp; ids, osz = F.orbit_info(pidx); n = sec.n
FORM = os.environ.get('FORM', 'ti')
def make_M(form):
    """linear map theta -> f (N*N).  full: identity (256 params, represents the 4x4 ground state to 5e-14/site: useless as a test); ti: f[i,j] = g(r_j - r_i) (16); tid4: g(D4 class of r_j - r_i) (6)."""
    L = 4; cls = {}; col = np.zeros(N * N, int)
    def canon(dx, dy):
        dx %= L; dy %= L; best = None
        for (a, b) in ((dx, dy), (-dx, dy), (dx, -dy), (-dx, -dy)):
            a %= L; b %= L
            for (c, d_) in ((a, b), (b, a)):
                if best is None or (c, d_) < best: best = (c, d_)
        return best
    if form == 'full': return np.eye(N * N)
    for i in range(N):
        for j in range(N):
            dx, dy = (j % L) - (i % L), (j // L) - (i // L); key = (dx % L, dy % L) if form == 'ti' else canon(dx, dy); col[i * N + j] = cls.setdefault(key, len(cls))
    M = np.zeros((N * N, len(cls))); M[np.arange(N * N), col] = 1.0; return M
rng = np.random.default_rng(7)
if FORM.startswith('rank'):
    RK = int(FORM[4:]); NP = 2 * N * RK; th_init = (0.35 ** 2 / RK) ** 0.25 * rng.standard_normal(NP)        # f = U V^T, rank RK: f entries ~0.35 like the full form's start
    def fof(th): return th[:N * RK].reshape(N, RK) @ th[N * RK:].reshape(N, RK).T
    def jac(th):
        U = th[:N * RK].reshape(N, RK); V = th[N * RK:].reshape(N, RK); J = np.zeros((N * N, NP)); ii, jj, aa = np.meshgrid(np.arange(N), np.arange(N), np.arange(RK), indexing='ij')
        J[(ii * N + jj).ravel(), (ii * RK + aa).ravel()] = V[jj, aa].ravel(); J[(ii * N + jj).ravel(), (N * RK + jj * RK + aa).ravel()] = U[ii, aa].ravel(); return J
else:
    M = make_M(FORM); NP = M.shape[1]; th_init = 0.35 * rng.standard_normal(NP)
    def fof(th): return (M @ th).reshape(N, N)
    def jac(th): return M
ctx.psi_raw(fof(th_init))        # fixes ctx.scale
res = dict(form=FORM, n_params=NP, L=4, n_reps=int(sec.D), n_orbits=int(len(ids)), E0_total=sec.E0, init_seed=7)
def save(): json.dump(res, open(RUN + f'/results_{TASK}.json', 'w'), indent=1, default=float)

def raw_of(th): return ctx.psi_raw(fof(th))
def evar_of(raw):
    psi = raw / np.sqrt(np.sum(n * raw * raw)); return float(np.sum(n * psi * sec.Hv(psi)))
def lite(f, raw=None):
    raw = raw_of(f) if raw is None else raw; sq = float(np.sqrt(np.sum(n * raw * raw))); return dict(psi=raw / sq, sqrt_nrm=sq, raw=raw)
def moments(th, stt, tcols):
    P = I.pass_orb(geo, sec.R, n, ids, osz, fof(th), ctx.scale, stt['sqrt_nrm'], stt['psi'][ids], np.stack([t[ids] for t in tcols], 1)); S_, c, Ov, nr = I.analyse(P)
    J = jac(th); return J.T @ S_ @ J, c @ J, Ov, nr          # derivatives w.r.t. theta: chain rule through the linear map
def Sinv_norm(S_, c, eps=1e-8): return float(np.sqrt(max(c @ F.ridge_solve(S_, c, eps)[0], 0.0)))

# ----------------------------------------------------------------------- variational descent (s1, s2)
def vdescent(f, maxit=4000, tol_c=1e-11):
    traj = []; E = None
    for it in range(maxit):
        stt = lite(f); Hp = sec.Hv(stt['psi']); E = float(np.sum(n * stt['psi'] * Hp)); S_, c, Ov, _ = moments(f, stt, [Hp]); c = c[0]       # c = Cov(O, E_L), grad E_var = 2c
        traj.append((it, site(E), float(np.linalg.norm(c)), f.copy()))
        if it % 25 == 0: log('vdescent', it, site(E), float(np.linalg.norm(c)))
        if np.linalg.norm(c) < tol_c: break
        x, mu, _ = F.ridge_solve(S_, c, float(os.environ.get('VRIDGE', '1e-9'))); dd = -x
        fun = lambda t: evar_of(raw_of(f + t * dd))
        ts = [0.0]; Es = [E]; t = float(os.environ.get('VT0', '1e-3'))
        for k in range(60):
            ts.append(t); Es.append(fun(t))
            if len(Es) > 2 and Es[-1] > Es[-2]: break
            t *= 2
        i = int(np.argmin(Es))
        if i == 0: break
        lo = ts[i - 1]; hi = ts[min(i + 1, len(ts) - 1)]
        r = minimize_scalar(fun, bounds=(lo, hi), method='bounded', options=dict(xatol=1e-12)); tb = r.x if r.fun < Es[i] else ts[i]
        fnew = f + tb * dd
        if E - evar_of(raw_of(fnew)) < 1e-15 * abs(E): f = fnew; break
        f = fnew
    return f, traj
SP = RUN + '/starts.npz'
if os.path.exists(SP):
    z_ = np.load(SP); f_opt = z_['s1']; f_s2 = z_['s2']; res['s1'] = json.loads(str(z_['s1_info'])); res['s2'] = json.loads(str(z_['s2_info']))
else:
    f_opt, traj = vdescent(th_init)
    stt = lite(f_opt); S_, c, _, _ = moments(f_opt, stt, [sec.Hv(stt['psi'])]); c = c[0]
    Evar_opt = site(float(np.sum(n * stt['psi'] * sec.Hv(stt['psi'])))); gap1 = Evar_opt
    res['s1'] = dict(E_var_site=Evar_opt, iterations=len(traj), grad_c_norm2=float(np.linalg.norm(c)), grad_c_S_norm=Sinv_norm(S_, c), grad_E_var_2c_max=float(2 * np.abs(c).max()), last_dE_site=traj[-1][1] - traj[-2][1] if len(traj) > 1 else None)
    log('s1', res['s1'])
    GAPABS = float(os.environ.get('GAPABS', '6.3e-5'))      # s2 = first iterate with E_var gap below the 6x6 stored state's (6.30e-5 per site)
    k2 = next(i for i, tr in enumerate(traj) if tr[1] < max(GAPABS, GAPFAC * gap1)); f_s2 = traj[k2][3]
    res['s2'] = dict(choice=f'iterate {k2} of the natural-gradient descent from the random start (no stored 4x4 pair-product state on disk: runs/j1j2/exact_tables/four* hold network curves, not f)', E_var_site=traj[k2][1], gap_over_s1=traj[k2][1] / gap1, grad_c_norm2=traj[k2][2])
    log('s2', res['s2'])
    np.savez(SP, s1=f_opt, s2=f_s2, s1_info=json.dumps(res['s1'], default=float), s2_info=json.dumps(res['s2'], default=float))
starts = dict(s1=f_opt, s2=f_s2)
if TASK == 'starts': save(); sys.exit(0)

def full_state(f, x0=None):
    return ctx.state(fof(f), x0phi=x0)
def efn_above(stt_): return site(stt_['E_FN'])

# ----------------------------------------------------------------------- refit to convergence
def refit(f, t, maxit=int(os.environ.get('REFIT_MAXIT', '60')), tol_c=3e-8):
    """maximum-overlap refit to the target t: Levenberg-Marquardt on the Gauss-Newton step (ridge eps*mu, eps adapted x0.3 on success, x10 on failure), stops when |c| < tol_c or the overlap deficit
    1-Ov stops moving (relative change < 1e-3 over 5 iterations) or maxit.  (A plain Gauss-Newton with fixed ridge and halving creeps in the last 1e-9 of overlap: measured on this form.)"""
    raw = raw_of(f); eps = 1e-6; its = 0; hist = []
    for it in range(maxit):
        stt = lite(f, raw); S_, c, Ov, _ = moments(f, stt, [t]); c = c[0]; ov = float(Ov[0]); cn = float(np.linalg.norm(c)); hist.append(1 - ov)
        if cn < tol_c: break
        if len(hist) > 5 and abs(hist[-6] - hist[-1]) < 1e-3 * hist[-1]: break
        ok = False
        for k in range(10):
            dd, mu, _ = I.gn_dir(S_, c, ov, eps); fn_ = f + dd; rawn = raw_of(fn_); ovn = I.overlap(sec, t, rawn)
            if ovn > ov: ok = True; break
            eps *= 10
        if not ok: break
        f, raw = fn_, rawn; eps = max(eps * 0.3, 1e-12); its += 1
    stt = lite(f, raw); S_, c, Ov, _ = moments(f, stt, [t]); c = c[0]
    return f, dict(overlap=float(Ov[0]), c_norm2=float(np.linalg.norm(c)), c_S_norm=Sinv_norm(S_, c), iters=its, ridge_end=eps)

def fn_state_loop_known1(f, tag):
    st_ = full_state(f); s0 = np.where(st_['psi'] >= 0, 1.0, -1.0); rows = [dict(k=0, E_var_site=site(st_['E_var']), E_FN_site=site(st_['E_FN']))]; phi = st_['phi']
    for k in range(1, 6):
        psi = s0 * phi; psi /= np.sqrt(np.sum(n * psi * psi)); Ev = amp.evar_EL(psi)[0]; E, phi, info = amp.solve(psi, x0phi=phi, tol=1e-12); rows.append(dict(k=k, E_var_site=site(Ev), E_FN_site=site(E)))
    sl = [dict(k=k, Evar_next_minus_EFN=rows[k + 1]['E_var_site'] - rows[k]['E_FN_site'], EFN_minus_Evar=rows[k]['E_FN_site'] - rows[k]['E_var_site']) for k in range(5)]
    viol = [s['k'] for s in sl if s['Evar_next_minus_EFN'] > 1e-12 or s['EFN_minus_Evar'] > 1e-12]
    return dict(rows=rows, slack=sl, violations=viol, passed=not viol)

# ----------------------------------------------------------------------- known cases
res['known'] = {}
for tag, f in (starts.items() if TASK == 'known' else []):
    st_ = full_state(f); tF = I.target_F(sec, st_); stt = lite(f); S_, c, Ov, _ = moments(f, stt, [tF]); c = c[0]; u1 = c / np.linalg.norm(c); u2 = np.random.default_rng(11).standard_normal(NP); u2 /= np.linalg.norm(u2); fd = []
    for lab, u in (('along_c', u1), ('random', u2)):
        for e in (1e-3, 1e-4):
            ov = [I.overlap(sec, tF, raw_of(f + s * e * u)) for s in (1, -1)]; v = (ov[0] - ov[1]) / (2 * e); an = float(c @ u); fd.append(dict(dir=lab, eps=e, fd=v, c_dot_u=an, rel_err=abs(v - an) / abs(an)))
    # the gradient of |t - psi_hat|^2 = 2(1-Ov) is -2c: check on a direction by the distance itself
    k1 = fn_state_loop_known1(f, tag); res['known'][tag] = dict(known1=k1, known2=fd, ov_start=float(Ov[0]), c_norm2=float(np.linalg.norm(c)))
    log('known', tag, 'k1 passed', k1['passed'], 'k2 relerr', [x['rel_err'] for x in fd]); save()

# ----------------------------------------------------------------------- arms
def target_of(arm, st_): return I.target_F(sec, st_) if arm == 'F' else I.target_H(sec, st_)
def run_arm(arm, f, nrounds=NR):
    st_ = full_state(f); fn0 = max(efn_above(st_), 1e-9); rows = []; rest = None
    for k in range(nrounds + 1):
        tF = I.target_F(sec, st_); t = target_of(arm, st_); stt = lite(f); S_, cc, Ov, _ = moments(f, stt, [tF, t]); cF, ct = cc[0], cc[1]
        row = dict(round=k, E_var_site=site(st_['E_var']), E_FN_site=efn_above(st_), E_FN_over_start=efn_above(st_) / fn0, cov_phi_norm2=float(np.linalg.norm(cF)), cov_phi_S_norm=Sinv_norm(S_, cF), ov_state_with_phi=float(Ov[0]), ov_state_with_target=float(Ov[1]))
        if rows: row['dE_FN_over_start'] = (row['E_FN_site'] - rows[-1]['E_FN_site']) / fn0
        if k > 0 and rest is None and abs(row['dE_FN_over_start']) < 1e-3: rest = k
        if k == nrounds or (rest is not None and k >= rest + 3 and os.environ.get('STOP_AT_REST', '1') == '1'): rows.append(row); break
        fnew, info = refit(f, t); row.update(refit_overlap=info['overlap'], refit_c_norm2=info['c_norm2'], refit_iters=info['iters'], refit_ridge_end=info['ridge_end']); rows.append(row)
        f = fnew; st_ = full_state(f, st_['phi'])
    return dict(rows=rows, rest_round=rest, fn_start=fn0)
res['arms'] = {}
for tag in ('s1', 's2'):
    for arm in ('F',):
        if TASK != f'{arm}_{tag}': continue
        r = run_arm(arm, starts[tag]); res['arms'][f'{arm}_{tag}'] = r; last = r['rows'][-1]
        log('arm', arm, tag, 'rest', r['rest_round'], 'E_var', last['E_var_site'], 'E_FN', last['E_FN_site'], 'start', r['fn_start']); save()

# ----------------------------------------------------------------------- ARM G
def efn_of(f, x0): return full_state(f, x0)
def run_G(f, maxsteps=80):
    st_ = full_state(f); fn0 = max(efn_above(st_), 1e-9); hist = [dict(step=0, E_FN_site=efn_above(st_), E_var_site=site(st_['E_var']))]; best = (efn_above(st_), f.copy()); stop_rule = None
    for k in range(1, maxsteps + 1):
        stt = lite(f); g = amp.g_true(st_['psi'], st_['phi']); S_, cc, Ov, _ = moments(f, stt, [g]); c = cc[0]
        dd, mu, _ = F.ridge_solve(S_, c, RIDGE_G); dd = -dd; E0t = st_['E_FN']
        fun = lambda t: full_state(f + t * dd, st_['phi'])['E_FN']
        ts = [0.0]; Es = [E0t]; t = 1e-3
        for j in range(30):
            ts.append(t); Es.append(fun(t))
            if len(Es) > 3 and Es[-1] > Es[-2] and Es[-2] <= Es[-3]: break
            t *= 2
        i = int(np.argmin(Es))
        if i == 0: hist.append(dict(step=k, note='no descent along the direction')); break
        lo = ts[i - 1]; hi = ts[min(i + 1, len(ts) - 1)]; r = minimize_scalar(fun, bounds=(lo, hi), method='bounded', options=dict(xatol=1e-12 * max(hi, 1e-9))); tb, Eb = (r.x, r.fun) if r.fun < Es[i] else (ts[i], Es[i])
        f = f + tb * dd; st_ = full_state(f, st_['phi']); gain = (E0t - Eb) / N / fn0
        hist.append(dict(step=k, t=tb, E_FN_site=efn_above(st_), E_var_site=site(st_['E_var']), gain_over_start=gain))
        if efn_above(st_) < best[0]: best = (efn_above(st_), f.copy())
        if gain < 1e-3 and stop_rule is None: stop_rule = k
        if stop_rule is not None and k > stop_rule + 15: break
    return dict(hist=hist, stop_step_gain_below_0p1pct=stop_rule, lowest_E_FN_site=best[0], lowest_E_FN_over_start=best[0] / fn0, E_FN_at_stop_rule=(hist[stop_rule]['E_FN_site'] if stop_rule else None), fn_start=fn0)
res['arm_G'] = {}
for tag in (('s2', 's1') if TASK == 'G' else ()):
    res['arm_G'][tag] = run_G(starts[tag]); log('G', tag, res['arm_G'][tag]['lowest_E_FN_site'], res['arm_G'][tag]['stop_step_gain_below_0p1pct']); save()
save()
# ----------------------------------------------------------------------- broken: ARM F round 1 with permuted phi/psi
res['broken'] = {}
for tag, f in (starts.items() if TASK == 'broken' else []):
    st_ = full_state(f); fn0 = max(efn_above(st_), 1e-9); out = []
    tF = I.target_F(sec, st_); fT, infoT = refit(f, tF); trueF = (efn_above(full_state(fT, st_['phi'])) - fn0) / fn0
    for seed in range(10):
        tp = I.target_perm(sec, st_, ids, None, pidx, seed=seed); fb, info = refit(f, tp); sb = full_state(fb, st_['phi']); out.append(dict(seed=seed, dE_FN_over_start=(efn_above(sb) - fn0) / fn0, overlap=info['overlap'], ov_phi_perm_vs_true=float(np.sum(n * tp * tF))))
    res['broken'][tag] = dict(true_F_round1_dE_FN_over_start=trueF, perm=out, min_dE=min(o['dE_FN_over_start'] for o in out), passes=bool(min(o['dE_FN_over_start'] for o in out) > -2e-3))
    log('broken', tag, res['broken'][tag]['true_F_round1_dE_FN_over_start'], res['broken'][tag]['min_dE']); save()

for tag in ('s1', 's2'):
    for arm in ('H',):
        if TASK != f'{arm}_{tag}': continue
        r = run_arm(arm, starts[tag]); res['arms'][f'{arm}_{tag}'] = r; last = r['rows'][-1]
        log('arm', arm, tag, 'rest', r['rest_round'], 'E_var', last['E_var_site'], 'E_FN', last['E_FN_site'], 'start', r['fn_start']); save()

res['time_s'] = time.time() - T0; save()
log('FOUR DONE')
